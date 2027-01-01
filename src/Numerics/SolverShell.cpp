/**
 * @file SolverShell.cpp
 * @brief AmrMultifluidSolver, part: the solver on a spherical shell, and the coupling of the shell to the Cartesian hierarchy.
 *
 * The shell is an AmrMultifluidSolver of its own on the cubed-sphere grid of ShellGrid.H. It runs the same code as the Cartesian
 * solver: every kernel takes the geometry of its cells from CellMetric.H. This file holds what only the shell needs (ghost cells,
 * joints of the panels, ambipolar induction, output) and the exchange with the Cartesian hierarchy (ShellCoupling.H).
 *
 * One coarse step from t to t + dt (coupleShell, then the step of the Cartesian hierarchy):
 *   1. the Cartesian solution at t is interpolated to the ghost cells of the shell beyond r_max; within the step these are
 *      extrapolated linearly in time from the last two exchanges;
 *   2. the differences between what left the shell and what entered the Cartesian grid through the interface in the previous step (mass
 *      of every species, total momentum, total energy) are added to the first two layers of Cartesian cells above the interface;
 *   3. the shell advances to t + dt with its own time steps;
 *   4. the Cartesian cells below the interface take the shell solution, interpolated linearly in time between t and t + dt.
 */
#include "src/Numerics/SolverDetail.H"
#include <map>
#include <AMReX_VisMF.H>
#include <cstring>
#include <iostream>
#include <sstream>

namespace Tulip {

CellMetric AmrMultifluidSolver::cellMetric(int lev) const {
  CellMetric m;
  m.lo = geom[lev].ProbLoArray();
  m.dx = geom[lev].CellSizeArray();
  m.r_cover = m_coupling.r_interface;
#if (AMREX_SPACEDIM == 3)
  if (m_is_shell) {
    m.on = true;
    m.g = m_shell_grid->data();
  }
#endif
  return m;
}

ShellRadialEdges AmrMultifluidSolver::shellRadialEdges() const {
  ShellRadialEdges e;
#if (AMREX_SPACEDIM == 3)
  if (!m_is_shell) return e;
  e.nr = m_shell_grid->data().nr;
  for (int s = 0; s < 2; ++s) {
    e.wall[s] = (m_bc_type[0][s] == BoundaryType::Reflective);
    e.slope[s] = g_boundary_slopes && (e.wall[s] || m_bc_type[0][s] == BoundaryType::ZeroGradient);
  }
#endif
  return e;
}

#if (AMREX_SPACEDIM != 3)
// 1D and 2D: no shell
void AmrMultifluidSolver::computeRadialAcceleration(int, Real, amrex::MultiFab &) const {}
void AmrMultifluidSolver::fillShellGhosts(Real) {}
void AmrMultifluidSolver::fillShellPanels(amrex::MultiFab &, int, int, const std::vector<int> &) const {}
void AmrMultifluidSolver::matchShellFluxes(FaceFluxData &) const {}
void AmrMultifluidSolver::ambipolarRateShell(Real, const amrex::MultiFab &, amrex::MultiFab &) const {}
void AmrMultifluidSolver::createShell() {
  amrex::ParmParse pp_shell("shell");
  if (pp_shell.contains("r_interface") || pp_shell.contains("alone")) amrex::Abort("Tulip: the spherical shell ([shell]) needs a 3D build (DIM = 3)");
}
void AmrMultifluidSolver::shellBoundaryHooks(bool &, bool &) {}
void AmrMultifluidSolver::initShell(const std::string &) {}
void AmrMultifluidSolver::evolveShellAlone(Real, int) {}
void AmrMultifluidSolver::coupleShell(Real, Real) {}
void AmrMultifluidSolver::closeInterfaceStep() {}
void AmrMultifluidSolver::addInterfaceRegion(Real) {}
std::vector<Real> AmrMultifluidSolver::gapContent(int) { return {}; }
int AmrMultifluidSolver::advanceShellTo(Real) { return 0; }
void AmrMultifluidSolver::applyShellState(int, Real) {}
void AmrMultifluidSolver::accumulateInterfaceFlux(int, Real, const FaceFluxData &) {}
void AmrMultifluidSolver::writeShellState(const std::string &) const {}
void AmrMultifluidSolver::readShellState(const std::string &) {}
#else

using Shell::kNGrow;
using Shell::kPanels;

// =====================================================================================================================
// The shell solver
// =====================================================================================================================

AmrMultifluidSolver::AmrMultifluidSolver(std::unique_ptr<Shell::Grid> grid, const amrex::AmrInfo &info, const AmrMultifluidSolver &parent)
    : amrex::AmrCore(grid->indexGeometry(), info), m_is_shell(true), m_shell_grid(std::move(grid)) {
  m_warn_stream = parent.m_warn_stream;
  setup();
  m_subcycling = false;   // one level: advanceStep
  m_plot_file_prefix += "_shell_";
}

namespace {
constexpr Real kLnVacuum = -690.0;   // ln(rho) of an empty cell (1e-300)

/// Primitive variables as they are interpolated: ln(rho), u, p / rho per species; B1, psi; T_e
struct SampleState {
  int ns{0};
  bool electrons{false};
  Real gamma_e{5.0 / 3.0}, dsel{-1.0};
  amrex::GpuArray<Real, kMaxSpecies> gam{}, qm{};

  template <class C>
  void load(const C &cons, const amrex::Array4<const Real> &mag, const amrex::Array4<const Real> &ee, int i, int j, int k, Real *W) const {
    for (int s = 0; s < ns; ++s) {
      Real *w = W + 5 * s;
      const SpeciesConservedState u = consAt(cons[s], i, j, k, dsel);
      if (!(u.rho > 0.0)) {
        w[0] = kLnVacuum;
        for (int c = 1; c < 5; ++c) w[c] = 0.0;
        continue;
      }
      const SpeciesPrimitiveState q = MultifluidState::conservedToPrimitive(u, IdealGasEOS(gam[s]));
      w[0] = amrex::max(std::log(q.rho), kLnVacuum);
      w[1] = q.vx; w[2] = q.vy; w[3] = q.vz;
      w[4] = q.pressure / q.rho;
    }
    for (int c = 0; c < NUM_MAG_VARS; ++c) W[5 * ns + c] = mag(i, j, k, c);
    if (electrons) {
      const Real n_e = electronDensityAt(cons, ns, qm, i, j, k);
      W[5 * ns + NUM_MAG_VARS] = (n_e > 0.0) ? electronPressureFromEntropy(ee(i, j, k, 0), n_e, gamma_e) / n_e : Real(0.0);
    }
  }
  /// Weighted mean of 8 states W[q] at the squared radii r2[q] (weights w8), at the squared radius r2x
  void mean(int nc, const Real *W, const Real *w8, const Real *r2, Real r2x, Real *out) const {
    for (int c = 0; c < nc; ++c) {
      Real a = 0.0;
      for (int q = 0; q < 8; ++q) a += w8[q] * W[q * nc + c];
      out[c] = a;
    }
    for (int s = 0; s < ns; ++s) {
      Real *o = out + 5 * s;
      if (!(o[0] > kLnVacuum)) { o[0] = kLnVacuum; for (int c = 1; c < 5; ++c) o[c] = 0.0; continue; }
      // velocity from rho u r^2, kept within the range of the 8 cells (a trace whose density changes by orders of magnitude)
      for (int c = 1; c < 4; ++c) {
        Real m = 0.0, lo = 1.0e300, hi = -1.0e300;
        for (int q = 0; q < 8; ++q) {
          if (w8[q] == 0.0) continue;
          const Real u = W[q * nc + 5 * s + c];
          m += w8[q] * std::exp(W[q * nc + 5 * s] - o[0]) * u * r2[q];
          lo = amrex::min(lo, u); hi = amrex::max(hi, u);
        }
        o[c] = amrex::max(lo, amrex::min(hi, m / r2x));
      }
    }
  }
  /// Writes the state W to cell (i, j, k)
  template <class C>
  void store(const Real *W, const C &cons, const amrex::Array4<Real> &mag, const amrex::Array4<Real> &ee, int i, int j, int k) const {
    Real n_e = 0.0;
    for (int s = 0; s < ns; ++s) {
      const Real *w = W + 5 * s;
      if (!(w[0] > kLnVacuum)) {
        for (int c = 0; c < NUM_FLUID_VARS; ++c) cons[s](i, j, k, c) = 0.0;
        continue;
      }
      SpeciesPrimitiveState q;
      q.rho = std::exp(w[0]);
      q.vx = w[1]; q.vy = w[2]; q.vz = w[3];
      q.pressure = q.rho * w[4];
      const SpeciesConservedState u = MultifluidState::primitiveToConserved(q, IdealGasEOS(gam[s]));
      cons[s](i, j, k, D_INDEX) = u.rho;
      cons[s](i, j, k, MX_INDEX) = u.mx;
      cons[s](i, j, k, MY_INDEX) = u.my;
      cons[s](i, j, k, MZ_INDEX) = u.mz;
      cons[s](i, j, k, ENG_INDEX) = u.energy;
      cons[s](i, j, k, DUAL_INDEX) = u.eint;
      if (qm[s] > 0.0) n_e += qm[s] * q.rho;
    }
    for (int c = 0; c < NUM_MAG_VARS; ++c) mag(i, j, k, c) = W[5 * ns + c];
    if (electrons) ee(i, j, k, 0) = electronEntropyFromPressure(n_e * W[5 * ns + NUM_MAG_VARS], n_e, gamma_e);
  }
};

/// Diode: the radial momentum mr of a ghost state that flows into the shell is removed with its kinetic energy (diodeVelocity)
void stopInflow(const amrex::Array4<Real> &u, int i, int j, int k, const Real er[3], Real mr) {
  if (!(u(i, j, k, D_INDEX) > 0.0)) return;
  u(i, j, k, ENG_INDEX) -= 0.5 * mr * mr / u(i, j, k, D_INDEX);
  for (int c = 0; c < 3; ++c) u(i, j, k, MX_INDEX + c) -= mr * er[c];
}

SampleState sampleState(const SpeciesRegistry &reg, bool electrons, Real gamma_e, Real dsel) {
  SampleState S;
  S.ns = reg.numSpecies();
  S.electrons = electrons;
  S.gamma_e = gamma_e;
  S.dsel = dsel;
  for (int s = 0; s < S.ns; ++s) {
    const auto &sp = reg.getSpecies(s);
    S.gam[s] = sp.eos->gamma();
    S.qm[s] = sp.is_charged ? sp.q_over_m : Real(0.0);
  }
  return S;
}
} // namespace

// The sources are virtual host objects (as in assembleRHS): host loop
void AmrMultifluidSolver::computeRadialAcceleration(int lev, Real time, amrex::MultiFab &g) const {
  const int num_sp = m_state.registry().numSpecies();
  const CellMetric mt = cellMetric(lev);
  const auto &mag_mf = m_state.magneticField(lev);
  g.define(mag_mf.boxArray(), mag_mf.DistributionMap(), num_sp, amrex::IntVect(1, 0, 0));
  g.setVal(0.0);
  if (!m_source_manager.hasSpeciesForces()) return;
  amrex::Gpu::streamSynchronize();
  const Real dsel = dualSelect();
  std::vector<Real> rho(num_sp), pres(num_sp);
  std::vector<Vector3> vel(num_sp);   // at rest
  MultifluidSource src(num_sp);
  for (amrex::MFIter mfi(g); mfi.isValid(); ++mfi) {
    auto a = g.array(mfi);
    SpeciesConsArrays cons{};
    for (int s = 0; s < num_sp; ++s) cons[s] = m_state.speciesConserved(lev, s).const_array(mfi);
    auto mag = mag_mf.const_array(mfi);
    amrex::LoopOnCpu(mfi.fabbox(), [&](int i, int j, int k) {
      Real x, y, z;
      mt.center(i, j, k, x, y, z);
      for (int s = 0; s < num_sp; ++s) {
        const SpeciesPrimitiveState q = MultifluidState::conservedToPrimitive(consAt(cons[s], i, j, k, dsel), *m_state.registry().getSpecies(s).eos);
        rho[s] = q.rho;
        pres[s] = q.pressure;
      }
      m_source_manager.computeSourcesSpatial(m_state.registry(), rho.data(), vel.data(), pres.data(), loadMagneticState(mag, i, j, k), src, x, y, z,
                                             time, 0.0, /*forces_only=*/true);
      const Real r = std::sqrt(x * x + y * y + z * z);
      for (int s = 0; s < num_sp; ++s) {
        const Vector3 &m = src.species[s].momentum;
        a(i, j, k, s) = (rho[s] > 0.0) ? (m.x * x + m.y * y + m.z * z) / (r * rho[s]) : Real(0.0);
      }
    });
  }
}

/**
 * @brief Ghost cells of the shell. The radial ones first, by the boundary conditions shell.inner_bc and shell.outer_bc, on the
 * columns of the box and on its ghost columns inside the panel; then those across the joints of the panels (Shell::Grid::
 * fillPanelGhosts), interpolated in the primitive variables, the radial ghost cells of the joints included.
 */
void AmrMultifluidSolver::fillShellGhosts(Real time) {
  BL_PROFILE("fillShellGhosts");
  const int ns = m_state.registry().numSpecies();
  auto &mag_mf = m_state.magneticField(0);
  for (int s = 0; s < ns; ++s) m_state.speciesConserved(0, s).FillBoundary();
  mag_mf.FillBoundary();
  if (m_electrons_evolved) m_state.electronEntropy(0).FillBoundary();

  const CellMetric mt = cellMetric(0);
  const Shell::GridData gd = m_shell_grid->data();
  const ProblemParams prob = m_prob_params;
  const SampleState S = sampleState(m_state.registry(), m_electrons_evolved, m_gamma_e, dualSelect());
  const int nc = shellSampleComps();
  amrex::GpuArray<Real, kMaxSpecies> gam{}, qm{}, mass{};
  for (int s = 0; s < ns; ++s) {
    const auto &sp = m_state.registry().getSpecies(s);
    gam[s] = sp.eos->gamma(); qm[s] = sp.q_over_m; mass[s] = sp.mass;
  }
  const bool ee_on = m_electrons_evolved;
  const Real gamma_e = m_gamma_e;
  amrex::Gpu::streamSynchronize();
  for (amrex::MFIter mfi(mag_mf); mfi.isValid(); ++mfi) {
    const amrex::Box vb = mfi.validbox();
    const amrex::Box panel = m_shell_grid->panelBox(gd.panel(vb.smallEnd(1)));
    SpeciesRhsArrays u{};
    SpeciesConsArrays uc{};
    for (int s = 0; s < ns; ++s) { u[s] = m_state.speciesConserved(0, s).array(mfi); uc[s] = m_state.speciesConserved(0, s).const_array(mfi); }
    auto b = mag_mf.array(mfi);
    auto bc_ = mag_mf.const_array(mfi);
    auto ee = ee_on ? m_state.electronEntropy(0).array(mfi) : amrex::Array4<Real>{};
    for (int side = 0; side < 2; ++side) {
      const BoundaryType bc = m_bc_type[0][side];
      amrex::Box gb = amrex::grow(vb, amrex::IntVect(0, kNGrow, kNGrow)) & panel;   // full radial columns (one box per column)
      gb.setRange(0, side ? gd.nr : -kNGrow, kNGrow);
      const int edge = side ? gd.nr - 1 : 0;
      auto o0 = (bc == BoundaryType::External) ? m_shell_outer[0].const_array(mfi) : amrex::Array4<const Real>{};
      auto o1 = (bc == BoundaryType::External) ? m_shell_outer[1].const_array(mfi) : amrex::Array4<const Real>{};
      Real wt = 0.0;   // extrapolation in time: o1 + wt (o1 - o0), at most one interval ahead
      if (m_shell_outer_t[1] > m_shell_outer_t[0])
        wt = amrex::max(Real(-1.0), amrex::min(Real(1.0), (time - m_shell_outer_t[1]) / (m_shell_outer_t[1] - m_shell_outer_t[0])));
      amrex::LoopOnCpu(gb, [&](int i, int j, int k) {
        if (bc == BoundaryType::External) {
          Real W[5 * kMaxSpecies + NUM_MAG_VARS + 1];
          for (int c = 0; c < nc; ++c) {
            Real d = wt * (o1(i, j, k, c) - o0(i, j, k, c));
            const bool lnr = (c < 5 * ns) && (c % 5 == 0), temp = ((c < 5 * ns) && (c % 5 == 4)) || c == 5 * ns + NUM_MAG_VARS;
            if (lnr) d = amrex::max(Real(-0.7), amrex::min(Real(0.7), d));                                      // at most a factor 2
            if (temp) d = amrex::max(Real(-0.5) * o1(i, j, k, c), amrex::min(o1(i, j, k, c), d));
            W[c] = o1(i, j, k, c) + d;
          }
          S.store(W, u, b, ee, i, j, k);
          return;
        }
        Real x, y, z;
        mt.center(i, j, k, x, y, z);
        const Real r = std::sqrt(x * x + y * y + z * z);
        const Real er[3] = {x / r, y / r, z / r};
        const int mir = side ? 2 * gd.nr - 1 - i : -1 - i;
        const int src = (bc == BoundaryType::Reflective) ? mir : edge;
        const Real inward = side ? -1.0 : 1.0;
        Real T_e = -1.0;
        bool set_e = false, flows_in = false;
        for (int s = 0; s < ns; ++s) {
          for (int c = 0; c < NUM_FLUID_VARS; ++c) u[s](i, j, k, c) = u[s](src, j, k, c);
          Real mr = 0.0;
          for (int c = 0; c < 3; ++c) mr += u[s](i, j, k, MX_INDEX + c) * er[c];
          SpeciesPrimitiveState q;
          MagneticState m;
          bool set = false;
          if (bc == BoundaryType::Body || bc == BoundaryType::BodyFlow) {
            ObstacleState obs;
            ProblemObstacle(x, y, z, time, s, obs, prob);
            q = obs.prim;
            set = true;
            if (bc == BoundaryType::BodyFlow && u[s](edge, j, k, D_INDEX) > 0.0) {
              // rho u r^2 of the first cell
              const Real f = (q.rho > 0.0) ? gd.rc[edge] * gd.rc[edge] / (gd.rc[i] * gd.rc[i]) / q.rho : Real(0.0);
              q.vx = f * u[s](edge, j, k, MX_INDEX); q.vy = f * u[s](edge, j, k, MY_INDEX); q.vz = f * u[s](edge, j, k, MZ_INDEX);
            }
            if (obs.has_T_e) T_e = obs.T_e;
            set_e = true;
            if (s == 0) { b(i, j, k, BX_INDEX) = obs.mag.Bx; b(i, j, k, BY_INDEX) = obs.mag.By; b(i, j, k, BZ_INDEX) = obs.mag.Bz; b(i, j, k, PSI_INDEX) = obs.mag.psi; }
          } else if (bc == BoundaryType::UserDef || (bc == BoundaryType::OpenInflow && mr * inward > 0.0)) {
            ProblemUserBoundary(0, side, x, y, z, time, s, q, m, prob);
            set = q.rho > 0.0 && q.pressure > 0.0;
            if (!set && bc == BoundaryType::OpenInflow) stopInflow(u[s], i, j, k, er, mr);
          } else if (bc == BoundaryType::Reflective) {
            for (int c = 0; c < 3; ++c) u[s](i, j, k, MX_INDEX + c) -= 2.0 * mr * er[c];
          } else if (bc == BoundaryType::Diode && mr * inward > 0.0) {
            stopInflow(u[s], i, j, k, er, mr);
          }
          if (set) {
            const SpeciesConservedState c = MultifluidState::primitiveToConserved(q, IdealGasEOS(gam[s]));
            u[s](i, j, k, D_INDEX) = c.rho; u[s](i, j, k, MX_INDEX) = c.mx; u[s](i, j, k, MY_INDEX) = c.my; u[s](i, j, k, MZ_INDEX) = c.mz;
            u[s](i, j, k, ENG_INDEX) = c.energy; u[s](i, j, k, DUAL_INDEX) = c.eint;
          }
        }
        if (bc == BoundaryType::Body || bc == BoundaryType::BodyFlow) {
          // field set above
        } else {
          // plasmaFlowsIn along the radius
          Real flux = 0.0;
          for (int s = 0; s < ns; ++s) {
            if (!(qm[s] > 0.0) || !(u[s](i, j, k, D_INDEX) > 0.0)) continue;
            for (int c = 0; c < 3; ++c) flux += qm[s] * u[s](i, j, k, MX_INDEX + c) * er[c];
          }
          flows_in = flux * inward > 0.0;
          if (bc == BoundaryType::UserDef || (bc == BoundaryType::OpenInflow && flows_in)) {
            SpeciesPrimitiveState q;
            MagneticState m;
            ProblemUserBoundary(0, side, x, y, z, time, 0, q, m, prob);
            b(i, j, k, BX_INDEX) = m.Bx; b(i, j, k, BY_INDEX) = m.By; b(i, j, k, BZ_INDEX) = m.Bz; b(i, j, k, PSI_INDEX) = m.psi;
            set_e = true;
          } else {
            Real Br = 0.0;
            for (int c = 0; c < 3; ++c) { b(i, j, k, BX_INDEX + c) = b(src, j, k, BX_INDEX + c); Br += b(src, j, k, BX_INDEX + c) * er[c]; }
            if (bc == BoundaryType::Reflective) for (int c = 0; c < 3; ++c) b(i, j, k, BX_INDEX + c) -= 2.0 * Br * er[c];
            b(i, j, k, PSI_INDEX) = 0.0;
          }
        }
        if (ee_on) {
          if (set_e) {
            Real n_e = 0.0;
            const Real T_ion = chargedTemperatureAt(uc, bc_, ns, gam, qm, mass, i, j, k, n_e);
            Real T = (T_e >= 0.0) ? T_e : T_ion;
            if (bc == BoundaryType::UserDef || bc == BoundaryType::OpenInflow)
              T = ProblemUserBoundaryElectronTemperature(0, side, x, y, z, time, T_ion, prob);
            ee(i, j, k, 0) = electronEntropyFromPressure(n_e * T, n_e, gamma_e);
          } else {
            ee(i, j, k, 0) = ee(src, j, k, 0);
          }
        }
      });
    }
  }

  // joints of the panels: rho, u, p and the advanced internal energy per species; B1, psi; T_e
  const int ncp = 6 * ns + NUM_MAG_VARS + (ee_on ? 1 : 0);
  std::vector<int> pos(ncp, 0);
  for (int s = 0; s < ns; ++s) { pos[6 * s] = 1; pos[6 * s + 4] = 1; pos[6 * s + 5] = 1; }
  if (ee_on) pos[ncp - 1] = 1;
  amrex::MultiFab w(m_shell_grid->extendedBoxArray(), m_shell_grid->distributionMap(), ncp, amrex::IntVect(0, kNGrow, kNGrow));
  const Real dsel = dualSelect();
  for (amrex::MFIter mfi(w); mfi.isValid(); ++mfi) {
    auto a = w.array(mfi);
    SpeciesConsArrays u{};
    for (int s = 0; s < ns; ++s) u[s] = m_state.speciesConserved(0, s).const_array(mfi.index());
    auto b = mag_mf.const_array(mfi.index());
    auto ee = ee_on ? m_state.electronEntropy(0).const_array(mfi.index()) : amrex::Array4<const Real>{};
    amrex::ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) {
      for (int s = 0; s < ns; ++s) {
        const SpeciesConservedState c = consAt(u[s], i, j, k, dsel);
        SpeciesPrimitiveState q{};
        Real e = 0.0;
        if (c.rho > 0.0) { q = MultifluidState::conservedToPrimitive(c, IdealGasEOS(gam[s])); e = u[s](i, j, k, DUAL_INDEX); }
        else { q.rho = 0.0; q.vx = 0.0; q.vy = 0.0; q.vz = 0.0; q.pressure = 0.0; }
        a(i, j, k, 6 * s) = q.rho; a(i, j, k, 6 * s + 1) = q.vx; a(i, j, k, 6 * s + 2) = q.vy; a(i, j, k, 6 * s + 3) = q.vz;
        a(i, j, k, 6 * s + 4) = q.pressure; a(i, j, k, 6 * s + 5) = e;
      }
      for (int c = 0; c < NUM_MAG_VARS; ++c) a(i, j, k, 6 * ns + c) = b(i, j, k, c);
      if (ee_on) {
        const Real n_e = electronDensityAt(u, ns, qm, i, j, k);
        a(i, j, k, 6 * ns + NUM_MAG_VARS) = (n_e > 0.0) ? electronPressureFromEntropy(ee(i, j, k, 0), n_e, gamma_e) / n_e : Real(0.0);
      }
    });
  }
  m_shell_grid->fillPanelGhosts(w, pos);
  for (amrex::MFIter mfi(w); mfi.isValid(); ++mfi) {
    const amrex::Box panel = amrex::grow(m_shell_grid->panelBox(gd.panel(mfi.validbox().smallEnd(1))), 0, kNGrow);
    auto a = w.const_array(mfi);
    SpeciesRhsArrays u{};
    for (int s = 0; s < ns; ++s) u[s] = m_state.speciesConserved(0, s).array(mfi.index());
    auto b = mag_mf.array(mfi.index());
    auto ee = ee_on ? m_state.electronEntropy(0).array(mfi.index()) : amrex::Array4<Real>{};
    amrex::ParallelFor(mfi.fabbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) {
      if (panel.contains(i, j, k)) return;
      Real n_e = 0.0;
      for (int s = 0; s < ns; ++s) {
        const Real rho = a(i, j, k, 6 * s);
        if (!(rho > 0.0)) { for (int c = 0; c < NUM_FLUID_VARS; ++c) u[s](i, j, k, c) = 0.0; continue; }
        SpeciesPrimitiveState q;
        q.rho = rho; q.vx = a(i, j, k, 6 * s + 1); q.vy = a(i, j, k, 6 * s + 2); q.vz = a(i, j, k, 6 * s + 3); q.pressure = a(i, j, k, 6 * s + 4);
        const SpeciesConservedState c = MultifluidState::primitiveToConserved(q, IdealGasEOS(gam[s]));
        u[s](i, j, k, D_INDEX) = c.rho; u[s](i, j, k, MX_INDEX) = c.mx; u[s](i, j, k, MY_INDEX) = c.my; u[s](i, j, k, MZ_INDEX) = c.mz;
        u[s](i, j, k, ENG_INDEX) = c.energy;
        u[s](i, j, k, DUAL_INDEX) = (dsel >= 0.0) ? a(i, j, k, 6 * s + 5) : c.eint;
        if (qm[s] > 0.0) n_e += qm[s] * rho;
      }
      for (int c = 0; c < NUM_MAG_VARS; ++c) b(i, j, k, c) = a(i, j, k, 6 * ns + c);
      if (ee_on) ee(i, j, k, 0) = electronEntropyFromPressure(n_e * a(i, j, k, 6 * ns + NUM_MAG_VARS), n_e, gamma_e);
    });
  }
  // the positivity repair of the ghost cells, as on the Cartesian grid (fillGhostCells)
  std::vector<amrex::MultiFab *> cptr(ns);
  for (int s = 0; s < ns; ++s) cptr[s] = &m_state.speciesConserved(0, s);
  enforceSpeciesFloors(cptr, 0, time, kNGrow, false, true);
}

void AmrMultifluidSolver::fillShellPanels(amrex::MultiFab &mf, int comp, int nc, const std::vector<int> &positive) const {
  if (!m_is_shell) return;
  const int ng = mf.nGrow();
  amrex::MultiFab w(m_shell_grid->extendedBoxArray(), m_shell_grid->distributionMap(), nc, amrex::IntVect(0, kNGrow, kNGrow));
  const Shell::GridData gd = m_shell_grid->data();
  for (amrex::MFIter mfi(w); mfi.isValid(); ++mfi) {
    auto a = w.array(mfi);
    auto b = mf.const_array(mfi.index());
    const amrex::Box have = amrex::grow(mf.box(mfi.index()), 0, ng);
    amrex::ParallelFor(mfi.validbox(), nc, [=] AMREX_GPU_DEVICE(int i, int j, int k, int c) {
      a(i, j, k, c) = b(amrex::max(have.smallEnd(0), amrex::min(have.bigEnd(0), i)), j, k, comp + c);
    });
  }
  m_shell_grid->fillPanelGhosts(w, positive);
  for (amrex::MFIter mfi(w); mfi.isValid(); ++mfi) {
    const amrex::Box panel = amrex::grow(m_shell_grid->panelBox(gd.panel(mfi.validbox().smallEnd(1))), 0, kNGrow);
    auto a = w.const_array(mfi);
    auto b = mf.array(mfi.index());
    amrex::ParallelFor(amrex::grow(mf.box(mfi.index()), ng), nc, [=] AMREX_GPU_DEVICE(int i, int j, int k, int c) {
      if (!panel.contains(i, j, k)) b(i, j, k, comp + c) = a(i, j, k, c);
    });
  }
}

void AmrMultifluidSolver::matchShellFluxes(FaceFluxData &ff) const {
  if (m_is_shell) m_shell_grid->matchEdgeFluxes(ff.flux[1], ff.flux[2]);
}

/**
 * @brief ambipolarRate on the shell: w = a J x B on the faces with B and a the means of the two cells; the gradient of B1 on the face
 * from three differences (across the face, and the means of the central differences of the two cells along the face) and the same
 * differences of the positions (CellMetric::gradient). Flux through the face: area x (w_n B - B_n w), its components Cartesian.
 */
void AmrMultifluidSolver::ambipolarRateShell(Real time, const amrex::MultiFab &acoef, amrex::MultiFab &rate) const {
  const CellMetric mt = cellMetric(0);
  const bool bg = m_physics_config.enable_background_field;
  const ProblemParams prm = m_prob_params;
  const auto &mag = m_state.magneticField(0);
  std::array<amrex::MultiFab, 3> flux;
  for (int d = 0; d < 3; ++d) {
    flux[d].define(amrex::convert(mag.boxArray(), amrex::IntVect::TheDimensionVector(d)), mag.DistributionMap(), 3, 0);
    flux[d].setVal(0.0);
    for (amrex::MFIter mfi(flux[d]); mfi.isValid(); ++mfi) {
      auto mg = mag.const_array(mfi);
      auto ac = acoef.const_array(mfi);
      auto f = flux[d].array(mfi);
      amrex::ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) {
        const int L[3] = {i - (d == 0), j - (d == 1), k - (d == 2)};
        const Real aL = ac(L[0], L[1], L[2]), aR = ac(i, j, k);
        const Real af = (aL < 0.0 || aR < 0.0) ? Real(0.0) : 0.5 * (aL + aR);
        if (!(af > 0.0)) return;
        auto pos = [&](int a, int b, int c) { Real x, y, z; mt.center(a, b, c, x, y, z); return Vector3{x, y, z}; };
        auto diff = [](const Vector3 &p, const Vector3 &q) { return Vector3{p.x - q.x, p.y - q.y, p.z - q.z}; };
        Vector3 X[3];
        Real D[3][3];   // D[c][a]
        X[d] = diff(pos(i, j, k), pos(L[0], L[1], L[2]));
        for (int c = 0; c < 3; ++c) D[c][d] = mg(i, j, k, c) - mg(L[0], L[1], L[2], c);
        for (int e = 0; e < 3; ++e) {
          if (e == d) continue;
          const int ei = (e == 0), ej = (e == 1), ek = (e == 2);
          const Vector3 a = diff(pos(i + ei, j + ej, k + ek), pos(i - ei, j - ej, k - ek));
          const Vector3 b = diff(pos(L[0] + ei, L[1] + ej, L[2] + ek), pos(L[0] - ei, L[1] - ej, L[2] - ek));
          X[e] = {0.25 * (a.x + b.x), 0.25 * (a.y + b.y), 0.25 * (a.z + b.z)};
          for (int c = 0; c < 3; ++c)
            D[c][e] = 0.25 * ((mg(i + ei, j + ej, k + ek, c) - mg(i - ei, j - ej, k - ek, c)) +
                              (mg(L[0] + ei, L[1] + ej, L[2] + ek, c) - mg(L[0] - ei, L[1] - ej, L[2] - ek, c)));
        }
        Real G[3][3];   // G[c][a] = d_a B1_c
        for (int c = 0; c < 3; ++c) CellMetric::gradient(X, D[c], G[c]);
        const Real J[3] = {G[2][1] - G[1][2], G[0][2] - G[2][0], G[1][0] - G[0][1]};
        const FaceGeometry fg = mt.face(d, i, j, k);
        Real B[3];
        for (int c = 0; c < 3; ++c) B[c] = 0.5 * (mg(i, j, k, c) + mg(L[0], L[1], L[2], c));
        if (bg) {
          Vector3 B0{0.0, 0.0, 0.0};
          ProblemBackgroundField(fg.x.x, fg.x.y, fg.x.z, time, B0, prm);
          B[0] += B0.x; B[1] += B0.y; B[2] += B0.z;
        }
        const Real w[3] = {af * (J[1] * B[2] - J[2] * B[1]), af * (J[2] * B[0] - J[0] * B[2]), af * (J[0] * B[1] - J[1] * B[0])};
        const Real wn = w[0] * fg.n.x + w[1] * fg.n.y + w[2] * fg.n.z, Bn = B[0] * fg.n.x + B[1] * fg.n.y + B[2] * fg.n.z;
        for (int c = 0; c < 3; ++c) f(i, j, k, c) = fg.area * (wn * B[c] - Bn * w[c]);
      });
    }
  }
  m_shell_grid->matchEdgeFluxes(flux[1], flux[2]);
  for (amrex::MFIter mfi(rate); mfi.isValid(); ++mfi) {
    FaceFluxArrays F{};
    for (int d = 0; d < 3; ++d) F[d] = flux[d].const_array(mfi);
    auto r = rate.array(mfi);
    auto ac = acoef.const_array(mfi);
    amrex::ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) {
      if (ac(i, j, k) < 0.0) return;
      for (int c = 0; c < 3; ++c) r(i, j, k, c) = -fluxDivergence(F, c, i, j, k, mt);
    });
  }
}

int AmrMultifluidSolver::advanceShellTo(Real t_end) {
  int n = 0;
  while (t_end - m_cum_time > 1.0e-12 * std::abs(t_end)) {
    computeGLMSpeed();
    const Real left = t_end - m_cum_time, dt = computeTimeStep();
    if (!(dt > 0.0) || !std::isfinite(dt)) amrex::Abort("Tulip: the time step of the spherical shell is not positive and finite");
    advanceStep(left / std::ceil(left / dt * (1.0 - 1.0e-12)));   // equal steps to t_end
    ++n;
  }
  m_cum_time = t_end;
  return n;
}

// =====================================================================================================================
// Set-up
// =====================================================================================================================

namespace {
/// Whether the deck switches the shell on
bool shellRequested() {
  amrex::ParmParse pp_shell("shell");
  return pp_shell.contains("r_interface") || pp_shell.contains("alone");
}

/// Types of the inner and of the outer boundary of the shell (shell.inner_bc, shell.outer_bc)
std::array<AmrMultifluidSolver::BoundaryType, 2> shellBoundaryTypes() {
  using BC = AmrMultifluidSolver::BoundaryType;
  amrex::ParmParse pp_shell("shell");
  int alone = 0;
  pp_shell.query("alone", alone);
  std::string inner = "body", outer = alone ? "zero_gradient" : "external";
  pp_shell.query("inner_bc", inner);
  pp_shell.query("outer_bc", outer);
  auto parse = [](std::string s, bool is_inner) {
    for (auto &c : s) c = std::tolower(c);
    if (s == "body" || s == "body_flow" || s == "external") {
      if (is_inner == (s == "external")) amrex::Abort("Tulip: shell.inner_bc / shell.outer_bc: '" + s + "' is not possible on this side");
      return s == "body" ? BC::Body : s == "body_flow" ? BC::BodyFlow : BC::External;
    }
    const BC t = AmrMultifluidSolver::parseBoundaryType(s);
    if (t == BC::Periodic || t == BC::Absorbing) amrex::Abort("Tulip: a boundary of the shell cannot be " + s);
    return t;
  };
  return {parse(inner, true), parse(outer, false)};
}
} // namespace

void AmrMultifluidSolver::shellBoundaryHooks(bool &userdef, bool &body) {
  if (!shellRequested()) return;
  const auto bc = shellBoundaryTypes();
  for (const BoundaryType t : bc) userdef = userdef || t == BoundaryType::UserDef || t == BoundaryType::OpenInflow;
  body = (bc[0] == BoundaryType::Body || bc[0] == BoundaryType::BodyFlow);
}

void AmrMultifluidSolver::createShell() {
  if (!shellRequested()) return;
  amrex::ParmParse pp_shell("shell");
  int nr = 0, n = 16, max_a = 16, alone = 0, correct = 1, wb = 1;
  Real r_min = 0.0, r_max = 0.0, stretch = 1.0, cfl = m_cfl;
  pp_shell.get("nr", nr); pp_shell.get("r_min", r_min); pp_shell.get("r_max", r_max);
  pp_shell.query("n", n); pp_shell.query("stretch", stretch); pp_shell.query("max_grid_a", max_a); pp_shell.query("cfl", cfl);
  pp_shell.query("alone", alone);
  pp_shell.query("flux_correction", correct); pp_shell.query("well_balanced", wb); pp_shell.query("monitor_int", m_shell_monitor);
  m_coupling.interface_level = maxLevel();
  pp_shell.query("interface_level", m_coupling.interface_level);
  m_shell_alone = (alone != 0);
  if (!(r_min > 0.0) || !(r_max > r_min) || nr < 4) amrex::Abort("Tulip: [shell] needs 0 < r_min < r_max and nr >= 4");

  auto grid = std::make_unique<Shell::Grid>();
  grid->define(nr, n, r_min, r_max, stretch, nr, max_a);
  const amrex::BoxArray ba = grid->boxArray();
  const amrex::DistributionMapping dm = grid->distributionMap();
  amrex::AmrInfo info;
  info.max_level = 0;
  info.blocking_factor = {{amrex::IntVect(8, 1, 1)}};   // only used as the group size of the Jacobian reuse (along x: the radius)
  info.max_grid_size = {{amrex::IntVect(1024)}};
  info.check_input = false;
  {
    // the start-up report of the Cartesian solver holds for the shell as well
    std::ostringstream sink;
    std::streambuf *out = std::cout.rdbuf(sink.rdbuf());
    m_shell = std::unique_ptr<AmrMultifluidSolver>(new AmrMultifluidSolver(std::move(grid), info, *this));
    std::cout.rdbuf(out);
  }
  AmrMultifluidSolver &S = *m_shell;
  S.m_cfl = cfl;
  S.m_shell_well_balanced = (wb != 0);
  const auto bc = shellBoundaryTypes();
  S.m_bc_type[0][0] = bc[0];
  S.m_bc_type[0][1] = bc[1];
  if (m_shell_alone && S.m_bc_type[0][1] == BoundaryType::External) amrex::Abort("Tulip: shell.alone = 1 needs an outer_bc other than external");
  S.SetBoxArray(0, ba);
  S.SetDistributionMap(0, dm);
  S.SetFinestLevel(0);
  if (!m_shell_alone) {
    pp_shell.get("r_interface", m_coupling.r_interface);
    const Real ri = m_coupling.r_interface;
    if (!(ri > r_min) || !(ri < r_max)) amrex::Abort("Tulip: shell.r_interface must lie between shell.r_min and shell.r_max");
    if (m_coupling.interface_level < 0 || m_coupling.interface_level > maxLevel()) amrex::Abort("Tulip: shell.interface_level must be a level of the hierarchy");
    // the ghost cells of the shell use Cartesian cells above the interface only
    Real h = 0.0;
    for (int d = 0; d < 3; ++d) h = std::max(h, geom[m_coupling.interface_level].CellSize(d));
    const Real rg = S.m_shell_grid->data().rc[nr];
    if (rg - std::sqrt(3.0) * h < ri) {
      amrex::Abort("Tulip: shell.r_max is too close to shell.r_interface: the shell must reach sqrt(3) Cartesian cells (" +
                   std::to_string(std::sqrt(3.0) * h) + ") beyond the interface");
    }
    m_coupling.correct = correct;
    S.m_interface_radius = ri;
  }
  if (m_physics_config.has_obstacle) {
    const CellMetric mt = S.cellMetric(0);
    bool inside = false;
    for (int b = 0; b < static_cast<int>(ba.size()); ++b) {
      if (dm[b] != amrex::ParallelDescriptor::MyProc()) continue;
      amrex::Box first = ba[b];
      first.setRange(0, 0, 1);
      amrex::LoopOnCpu(first, [&](int i, int j, int k) {
        Real x, y, z;
        ObstacleState obs;
        mt.center(i, j, k, x, y, z);
        inside = inside || ProblemObstacle(x, y, z, 0.0, 0, obs, m_prob_params);
      });
    }
    amrex::ParallelDescriptor::ReduceBoolOr(inside);
    if (inside) amrex::Abort("Tulip: cells of the shell lie inside the body of ProblemObstacle: shell.r_min must be the radius of its surface");
  }
  setupShellRadiation(geom[m_coupling.interface_level].CellSize(1));
  const int ns = m_state.registry().numSpecies();
  S.m_shell_passed.assign(ns + 4, 0.0);
  for (auto *v : {&m_coupling.passed, &m_coupling.entered, &m_coupling.debt, &m_coupling.sum_passed, &m_coupling.sum_entered}) v->assign(ns + 4, 0.0);
  const auto g = S.m_shell_grid->data();
  amrex::Print() << "Spherical shell: 6 x " << n << " x " << n << " x " << nr << " cells, " << r_min << " <= r <= " << r_max << ", radial cells "
                 << g.rf[1] - g.rf[0] << " to " << g.rf[nr] - g.rf[nr - 1] << (m_shell_alone ? ", alone" : ", coupled at r = " + std::to_string(m_coupling.r_interface))
                 << "\n";
}

void AmrMultifluidSolver::initShell(const std::string &restart_file) {
  if (!m_shell) return;
  AmrMultifluidSolver &S = *m_shell;
  const auto &ba = S.boxArray(0);
  const auto &dm = S.DistributionMap(0);
  S.MakeNewLevelFromScratch(0, 0.0, ba, dm);
  amrex::BoxList bl;
  for (int b = 0; b < static_cast<int>(ba.size()); ++b) { amrex::Box bx = ba[b]; bx.setRange(0, S.m_shell_grid->data().nr, kNGrow); bl.push_back(bx); }
  const amrex::BoxArray slab(bl);
  for (auto &m : S.m_shell_outer) { m.define(slab, dm, S.shellSampleComps(), amrex::IntVect(0, kNGrow, kNGrow)); m.setVal(0.0); }
  if (m_shell_alone) {
    if (!restart_file.empty()) S.readShellState(restart_file + "/shell");
    return;
  }
  for (int lev = 0; lev <= finest_level; ++lev) fillGhostCells(lev, m_cum_time);
  if (!restart_file.empty() && amrex::FileExists(restart_file + "/shell/Header")) {
    S.readShellState(restart_file + "/shell");
    std::ifstream is(restart_file + "/shell/coupling");
    std::string a, line;
    bool good = true;   // a line of a file without momentum and energy ends after the species: these start at zero
    for (auto *v : {&m_coupling.passed, &m_coupling.entered, &m_coupling.debt, &m_coupling.sum_passed, &m_coupling.sum_entered}) {
      good = good && std::getline(is, line);
      std::istringstream ls(line);
      int n = 0;
      for (auto &q : *v) { q = 0.0; if (ls >> a) { q = std::strtod(a.c_str(), nullptr); ++n; } }
      good = good && (n == static_cast<int>(v->size()) || n == m_state.registry().numSpecies());
    }
    if (!good) amrex::Abort("Tulip: cannot read " + restart_file + "/shell/coupling");
    Shell::EntranceMap &L = S.m_shell_light;
    if (L.nb > 0) {
      const std::string name = restart_file + "/shell/light";
      amrex::Vector<char> buf;
      if (amrex::FileExists(name)) amrex::ParallelDescriptor::ReadAndBcastFile(name, buf);
      const std::size_t bytes = L.f[0].size() * sizeof(Real);
      if (buf.size() >= sizeof(L.t) + 2 * bytes) {
        std::memcpy(L.t, buf.data(), sizeof(L.t));
        for (int q = 0; q < 2; ++q) std::memcpy(L.f[q].data(), buf.data() + sizeof(L.t) + q * bytes, bytes);
      } else {   // a restart file without radiation, or another interface level
        for (int q = 0; q < 2; ++q) hierarchyLight(m_cum_time);
      }
    }
    // sums over the ranks: kept by one of them
    S.m_shell_passed = m_coupling.passed;
    std::fill(m_coupling.passed.begin(), m_coupling.passed.end(), 0.0);
    if (!amrex::ParallelDescriptor::IOProcessor())
      for (auto *v : {&S.m_shell_passed, &m_coupling.entered}) std::fill(v->begin(), v->end(), 0.0);
  } else {
    if (!restart_file.empty()) amrex::Print() << "Tulip: " << restart_file << " holds no shell: the shell starts from ProblemInitCell\n";
    S.m_cum_time = m_cum_time;
    for (int q = 0; q < 2; ++q) { hierarchyToShell(m_cum_time); hierarchyLight(m_cum_time); }
  }
  m_coupling.t[0] = m_coupling.t[1] = m_cum_time;
  m_coupling.covered.clear();
  for (int lev = 0; lev <= finest_level; ++lev) applyInternalBoundary(lev, m_cum_time);
  // before the shell existed the covered cells held other values, which the averages of partly covered coarse cells contain
  for (int lev = finest_level; lev > 0; --lev) {
    auto down = [&](const amrex::MultiFab &fine, amrex::MultiFab &crse, int nc) { amrex::average_down(fine, crse, geom[lev], geom[lev - 1], 0, nc, refRatio(lev - 1)); };
    for (int s = 0; s < m_state.registry().numSpecies(); ++s) down(m_state.speciesConserved(lev, s), m_state.speciesConserved(lev - 1, s), NUM_FLUID_VARS);
    down(m_state.magneticField(lev), m_state.magneticField(lev - 1), 3);
    if (m_electrons_evolved) down(m_state.electronEntropy(lev), m_state.electronEntropy(lev - 1), 1);
    applyInternalBoundary(lev - 1, m_cum_time);
  }
}

// =====================================================================================================================
// Exchange
// =====================================================================================================================

void Shell::PointExchange::define(const std::vector<Vector3> &x, const std::vector<int> &owner) {
  const int np = amrex::ParallelDescriptor::NProcs();
  m_nsend.assign(np, 0); m_nrecv.assign(np, 0);
  m_order.resize(x.size());
  for (int o : owner) ++m_nsend[o];
  std::vector<std::size_t> at(np, 0);
  for (int p = 1; p < np; ++p) at[p] = at[p - 1] + m_nsend[p - 1];
  for (std::size_t m = 0; m < x.size(); ++m) m_order[at[owner[m]]++] = m;
  std::vector<Real> sb(3 * x.size());
  for (std::size_t m = 0; m < x.size(); ++m) { const Vector3 &v = x[m_order[m]]; sb[3 * m] = v.x; sb[3 * m + 1] = v.y; sb[3 * m + 2] = v.z; }
#ifdef AMREX_USE_MPI
  const MPI_Comm comm = amrex::ParallelDescriptor::Communicator();
  MPI_Alltoall(m_nsend.data(), 1, MPI_INT, m_nrecv.data(), 1, MPI_INT, comm);
#else
  m_nrecv = m_nsend;
#endif
  std::size_t nr = 0;
  for (int c : m_nrecv) nr += c;
  std::vector<Real> rb(3 * nr);
#ifdef AMREX_USE_MPI
  std::vector<int> cs(np), cr(np), ds(np, 0), dr(np, 0);
  for (int p = 0; p < np; ++p) { cs[p] = 3 * m_nsend[p]; cr[p] = 3 * m_nrecv[p]; }
  for (int p = 1; p < np; ++p) { ds[p] = ds[p - 1] + cs[p - 1]; dr[p] = dr[p - 1] + cr[p - 1]; }
  MPI_Alltoallv(sb.data(), cs.data(), ds.data(), MPI_DOUBLE, rb.data(), cr.data(), dr.data(), MPI_DOUBLE, comm);
#else
  rb = sb;
#endif
  m_eval.resize(nr);
  for (std::size_t m = 0; m < nr; ++m) m_eval[m] = Vector3{rb[3 * m], rb[3 * m + 1], rb[3 * m + 2]};
}

void Shell::PointExchange::values(int nc, const std::function<void(const Vector3 &, Real *)> &eval, std::vector<Real> &out) const {
  std::vector<Real> sb(m_eval.size() * nc), rb(m_order.size() * nc);
  for (std::size_t m = 0; m < m_eval.size(); ++m) eval(m_eval[m], &sb[m * nc]);
#ifdef AMREX_USE_MPI
  const int np = amrex::ParallelDescriptor::NProcs();
  std::vector<int> cs(np), cr(np), ds(np, 0), dr(np, 0);
  for (int p = 0; p < np; ++p) { cs[p] = nc * m_nrecv[p]; cr[p] = nc * m_nsend[p]; }
  for (int p = 1; p < np; ++p) { ds[p] = ds[p - 1] + cs[p - 1]; dr[p] = dr[p - 1] + cr[p - 1]; }
  MPI_Alltoallv(sb.data(), cs.data(), ds.data(), MPI_DOUBLE, rb.data(), cr.data(), dr.data(), MPI_DOUBLE, amrex::ParallelDescriptor::Communicator());
#else
  rb = sb;
#endif
  out.resize(rb.size());
  for (std::size_t m = 0; m < m_order.size(); ++m)
    for (int c = 0; c < nc; ++c) out[m_order[m] * nc + c] = rb[m * nc + c];
}

int AmrMultifluidSolver::shellOwner(const Vector3 &x) const {
  const Shell::GridData g = m_shell_grid->data();
  Real sj, sk;
  const int p = g.locate(x, sj, sk);
  const int j = std::max(0, std::min(g.n - 1, static_cast<int>(std::floor(sj + 0.5)))), k = std::max(0, std::min(g.n - 1, static_cast<int>(std::floor(sk + 0.5))));
  const amrex::IntVect c(0, j + p * g.stride, k);
  const auto is = boxArray(0).intersections(amrex::Box(c, c), true, 0);
  AMREX_ALWAYS_ASSERT(!is.empty());
  return DistributionMap(0)[is[0].first];
}

void AmrMultifluidSolver::sampleShell(const Vector3 &x, Real *out) const {
  const Shell::GridData g = m_shell_grid->data();
  Real sj, sk;
  const int p = g.locate(x, sj, sk), nc = shellSampleComps();
  const amrex::IntVect near(0, std::max(0, std::min(g.n - 1, static_cast<int>(std::floor(sj + 0.5)))) + p * g.stride,
                            std::max(0, std::min(g.n - 1, static_cast<int>(std::floor(sk + 0.5)))));
  const int box = boxArray(0).intersections(amrex::Box(near, near), true, 0)[0].first;
  const SampleState S = sampleState(m_state.registry(), m_electrons_evolved, m_gamma_e, dualSelect());
  SpeciesConsArrays u{};
  for (int s = 0; s < S.ns; ++s) u[s] = m_state.speciesConserved(0, s).const_array(box);
  auto b = m_state.magneticField(0).const_array(box);
  auto ee = m_electrons_evolved ? m_state.electronEntropy(0).const_array(box) : amrex::Array4<const Real>{};
  const Real r = x.norm();
  int lo = -1, hi = g.nr;
  while (hi - lo > 1) { const int m = (lo + hi) / 2; if (g.rc[m] <= r) lo = m; else hi = m; }
  const int j = static_cast<int>(std::floor(sj)), k = static_cast<int>(std::floor(sk));
  const Real fr = (1.0 / g.rc[lo] - 1.0 / r) / (1.0 / g.rc[lo] - 1.0 / g.rc[lo + 1]), fj = sj - j, fk = sk - k;
  Real W[8 * (5 * kMaxSpecies + NUM_MAG_VARS + 1)], w8[8], r2[8];
  for (int q = 0; q < 8; ++q) {
    const int a = q & 1, c = (q >> 1) & 1, d = q >> 2;
    w8[q] = (a ? fr : 1.0 - fr) * (c ? fj : 1.0 - fj) * (d ? fk : 1.0 - fk);
    r2[q] = g.rc[lo + a] * g.rc[lo + a];
    S.load(u, b, ee, lo + a, p * g.stride + j + c, k + d, W + q * nc);
  }
  S.mean(nc, W, w8, r2, r * r, out);
}

/// Finest level of the hierarchy that holds x, and the box; x is mirrored into the domain at reflective faces (sgn: signs of the
/// vector components)
static int findCell(const amrex::AmrCore &core, int finest, Vector3 &x, const bool wall[3][2], Real sgn[3], int &box) {
  Real *q[3] = {&x.x, &x.y, &x.z};
  const auto &g0 = core.Geom(0);
  for (int d = 0; d < 3; ++d) {
    sgn[d] = 1.0;
    if (wall[d][0] && *q[d] < g0.ProbLo(d)) { *q[d] = 2.0 * g0.ProbLo(d) - *q[d]; sgn[d] = -1.0; }
    if (wall[d][1] && *q[d] > g0.ProbHi(d)) { *q[d] = 2.0 * g0.ProbHi(d) - *q[d]; sgn[d] = -1.0; }
  }
  for (int lev = finest; lev >= 0; --lev) {
    const auto &g = core.Geom(lev);
    amrex::IntVect c;
    for (int d = 0; d < 3; ++d) c[d] = static_cast<int>(std::floor((*q[d] - g.ProbLo(d)) / g.CellSize(d)));
    const auto is = core.boxArray(lev).intersections(amrex::Box(c, c), true, 0);
    if (!is.empty()) { box = is[0].first; return lev; }
  }
  amrex::Abort("Tulip: the outer boundary of the shell lies outside the Cartesian domain");
  return -1;
}

void AmrMultifluidSolver::sampleHierarchy(const Vector3 &x0, Real *out) const {
  bool wall[3][2];
  for (int d = 0; d < 3; ++d) for (int s = 0; s < 2; ++s) wall[d][s] = (m_bc_type[d][s] == BoundaryType::Reflective);
  Vector3 x = x0;
  Real sgn[3];
  int box = -1;
  const int lev = findCell(*this, finest_level, x, wall, sgn, box), nc = shellSampleComps();
  const SampleState S = sampleState(m_state.registry(), m_electrons_evolved, m_gamma_e, dualSelect());
  SpeciesConsArrays u{};
  for (int s = 0; s < S.ns; ++s) u[s] = m_state.speciesConserved(lev, s).const_array(box);
  auto b = m_state.magneticField(lev).const_array(box);
  auto ee = m_electrons_evolved ? m_state.electronEntropy(lev).const_array(box) : amrex::Array4<const Real>{};
  const CellMetric mt = cellMetric(lev);
  const Real xx[3] = {x.x, x.y, x.z};
  int lo[3];
  Real f[3];
  for (int d = 0; d < 3; ++d) {
    const Real a = (xx[d] - mt.lo[d]) / mt.dx[d] - 0.5;
    lo[d] = static_cast<int>(std::floor(a));
    f[d] = a - lo[d];
  }
  Real W[8 * (5 * kMaxSpecies + NUM_MAG_VARS + 1)], w8[8], r2[8];
  for (int q = 0; q < 8; ++q) {
    const int a = q & 1, c = (q >> 1) & 1, d = q >> 2;
    w8[q] = (a ? f[0] : 1.0 - f[0]) * (c ? f[1] : 1.0 - f[1]) * (d ? f[2] : 1.0 - f[2]);
    Real X, Y, Z;
    mt.center(lo[0] + a, lo[1] + c, lo[2] + d, X, Y, Z);
    r2[q] = X * X + Y * Y + Z * Z;
    S.load(u, b, ee, lo[0] + a, lo[1] + c, lo[2] + d, W + q * nc);
  }
  S.mean(nc, W, w8, r2, x.norm2(), out);
  for (int d = 0; d < 3; ++d) {
    for (int s = 0; s < S.ns; ++s) out[5 * s + 1 + d] *= sgn[d];
    out[5 * S.ns + d] *= sgn[d];
  }
}

void AmrMultifluidSolver::setShellOuter(const std::vector<Real> &v, Real t) {
  std::swap(m_shell_outer[0], m_shell_outer[1]);
  m_shell_outer_t[0] = m_shell_outer_t[1];
  m_shell_outer_t[1] = t;
  const int nc = shellSampleComps();
  std::size_t m = 0;
  for (amrex::MFIter mfi(m_shell_outer[1]); mfi.isValid(); ++mfi) {
    auto a = m_shell_outer[1].array(mfi);
    amrex::LoopOnCpu(mfi.validbox(), [&](int i, int j, int k) { for (int c = 0; c < nc; ++c) a(i, j, k, c) = v[m * nc + c]; ++m; });
  }
  m_shell_outer[1].FillBoundary();
}

/// The ghost cells of the Cartesian levels must be filled
void AmrMultifluidSolver::hierarchyToShell(Real time) {
  BL_PROFILE("hierarchyToShell");
  AmrMultifluidSolver &S = *m_shell;
  const CellMetric mt = S.cellMetric(0);
  bool wall[3][2];
  for (int d = 0; d < 3; ++d) for (int s = 0; s < 2; ++s) wall[d][s] = (m_bc_type[d][s] == BoundaryType::Reflective);
  std::vector<Vector3> x;
  std::vector<int> owner;
  for (amrex::MFIter mfi(S.m_shell_outer[1]); mfi.isValid(); ++mfi) {
    amrex::LoopOnCpu(mfi.validbox(), [&](int i, int j, int k) {
      Vector3 p;
      mt.center(i, j, k, p.x, p.y, p.z);
      x.push_back(p);
      Real sgn[3];
      int box = -1;
      const int lev = findCell(*this, finest_level, p, wall, sgn, box);
      owner.push_back(DistributionMap(lev)[box]);
    });
  }
  m_outer_exchange.define(x, owner);
  std::vector<Real> v;
  amrex::Gpu::streamSynchronize();
  m_outer_exchange.values(shellSampleComps(), [&](const Vector3 &p, Real *o) { sampleHierarchy(p, o); }, v);
  S.setShellOuter(v, time);
}

void AmrMultifluidSolver::refreshCovered(int lev) {
  auto &cov = m_coupling.covered;
  if (static_cast<int>(cov.size()) <= lev) cov.resize(max_level + 1);
  Shell::CoveredCells &C = cov[lev];
  const auto &mf = m_state.magneticField(lev);
  if (C.ba == mf.boxArray() && C.dm == mf.DistributionMap()) return;
  C.ba = mf.boxArray();
  C.dm = mf.DistributionMap();
  C.ranges.clear();
  const CellMetric mt = cellMetric(lev);
  const Real ri2 = mt.r_cover * mt.r_cover;
  std::vector<Vector3> x;
  std::vector<int> owner;
  std::vector<amrex::IntVect> cells;
  for (amrex::MFIter mfi(mf); mfi.isValid(); ++mfi) {
    const std::size_t begin = cells.size();
    amrex::LoopOnCpu(mfi.validbox(), [&](int i, int j, int k) {
      Vector3 p;
      mt.center(i, j, k, p.x, p.y, p.z);
      ObstacleState obs;
      if (!(p.norm2() < ri2) || ProblemObstacle(p.x, p.y, p.z, m_cum_time, 0, obs, m_prob_params)) return;
      const Real r = p.norm(), rm = m_shell->m_shell_grid->data().rf[0];
      if (r < rm) p = Vector3{p.x * rm / amrex::max(r, Real(1.0e-30)), p.y * rm / amrex::max(r, Real(1.0e-30)), p.z * rm / amrex::max(r, Real(1.0e-30))};
      cells.push_back(amrex::IntVect(i, j, k));
      x.push_back(p);
      owner.push_back(m_shell->shellOwner(p));
    });
    if (cells.size() > begin) C.ranges.push_back({mfi.index(), begin, cells.size()});
  }
  C.exchange.define(x, owner);
  C.cells.resize(cells.size());
  amrex::Gpu::copy(amrex::Gpu::hostToDevice, cells.begin(), cells.end(), C.cells.begin());
  // the shell stands at the present time (regridding takes place between two coarse steps)
  std::vector<Real> v;
  m_shell->fillShellGhosts(m_shell->m_cum_time);
  amrex::Gpu::streamSynchronize();
  C.exchange.values(shellSampleComps(), [&](const Vector3 &p, Real *o) { m_shell->sampleShell(p, o); }, v);
  for (auto &w : C.w) { w.resize(v.size()); amrex::Gpu::copy(amrex::Gpu::hostToDevice, v.begin(), v.end(), w.begin()); }
  m_shell->updateRayDensities(m_shell->m_state);
  for (int q = 0; q < 2; ++q) coveredColumns(lev, q);
}

void AmrMultifluidSolver::shellToCovered(int which) {
  BL_PROFILE("shellToCovered");
  m_shell->fillShellGhosts(m_shell->m_cum_time);
  amrex::Gpu::streamSynchronize();
  std::vector<Real> v;
  m_shell->updateRayDensities(m_shell->m_state);
  for (int lev = 0; lev <= finest_level; ++lev) {
    refreshCovered(lev);
    coveredColumns(lev, which);
    Shell::CoveredCells &C = m_coupling.covered[lev];
    C.exchange.values(shellSampleComps(), [&](const Vector3 &p, Real *o) { m_shell->sampleShell(p, o); }, v);
    amrex::Gpu::copy(amrex::Gpu::hostToDevice, v.begin(), v.end(), C.w[which].begin());
  }
}

void AmrMultifluidSolver::applyShellState(int lev, Real time) {
  if (m_shell->finest_level < 0 || !m_shell->m_state.magneticField(0).ok()) return;   // start-up: the shell has no state yet (initShell)
  refreshCovered(lev);
  const Shell::CoveredCells &C = m_coupling.covered[lev];
  const Real f = m_coupling.weight(time);
  const SampleState S = sampleState(m_state.registry(), m_electrons_evolved, m_gamma_e, dualSelect());
  const int nc = shellSampleComps();
  amrex::Gpu::streamSynchronize();
  for (const auto &rg : C.ranges) {
    SpeciesRhsArrays u{};
    for (int s = 0; s < S.ns; ++s) u[s] = m_state.speciesConserved(lev, s).array(rg.box);
    auto b = m_state.magneticField(lev).array(rg.box);
    auto ee = m_electrons_evolved ? m_state.electronEntropy(lev).array(rg.box) : amrex::Array4<Real>{};
    for (std::size_t m = rg.begin; m < rg.end; ++m) {
      Real W[5 * kMaxSpecies + NUM_MAG_VARS + 1];
      const Real *w0 = C.w[0].data() + m * nc, *w1 = C.w[1].data() + m * nc;
      for (int c = 0; c < nc; ++c) W[c] = (1.0 - f) * w0[c] + f * w1[c];
      const amrex::IntVect &c = C.cells[m];
      S.store(W, u, b, ee, c[0], c[1], c[2]);
    }
  }
}

// =====================================================================================================================
// Radiation: photons along +x through both grids (ShellRays.H)
// =====================================================================================================================

static std::shared_ptr<PhotoionizationEngine> photoEngine(const SourceManager &sm) {
  for (const auto &src : sm.getSources())
    if (auto p = std::dynamic_pointer_cast<PhotoionizationEngine>(src)) return p;
  return nullptr;
}

/// The absorbing species, and for each channel its position in this list
static std::vector<int> absorbers(const PhotoChemistry &chem, std::vector<int> &of_channel) {
  std::vector<int> a;
  of_channel.clear();
  for (int c = 0; c < chem.numChannels(); ++c) {
    const int s = chem.channel(c).i_parent;
    const auto it = std::find(a.begin(), a.end(), s);
    of_channel.push_back(static_cast<int>(it - a.begin()));
    if (it == a.end()) a.push_back(s);
  }
  return a;
}

/// Optical depth of the mass columns N[absorber] in bin b
static Real opticalDepth(const PhotoChemistry &chem, const SpeciesRegistry &reg, const std::vector<int> &of_channel, const Real *N, int b) {
  Real tau = 0.0;
  for (int c = 0; c < chem.numChannels(); ++c) tau += chem.channel(c).sigma[b] * N[of_channel[c]] / reg.getSpecies(chem.channel(c).i_parent).mass;
  return tau;
}

void AmrMultifluidSolver::setupShellRadiation(Real spacing) {
  AmrMultifluidSolver &S = *m_shell;
  auto inner = photoEngine(S.m_source_manager), outer = photoEngine(m_source_manager);
  if (!inner) return;
  std::vector<int> ch;
  const Shell::GridData g = S.m_shell_grid->data();
  S.m_shell_rays.define(g, static_cast<int>(absorbers(inner->chemistry(), ch).size()));
  inner->setFluxSolver([&S](const MultifluidState &state, Real time, amrex::MultiFab &flux, amrex::MultiFab &path) { S.shellRadiation(state, time, flux, path); });
  if (m_shell_alone) return;
  if (geom[0].ProbLo(0) > -g.rf[g.nr]) amrex::Abort("Tulip: photoionization with a spherical shell: the photons enter at x_min, which must lie in front of the shell (x_min < -shell.r_max)");
  S.m_shell_light.define(g.rf[g.nr], spacing, inner->chemistry().numBins());
  outer->setTransmissionHook([this](int lev, Real time, amrex::MultiFab &tr) { coveredTransmission(lev, time, tr); });
}

void AmrMultifluidSolver::updateRayDensities(const MultifluidState &state) {
  if (!m_shell_rays.defined()) return;
  std::vector<int> ch;
  std::vector<const amrex::MultiFab *> rho;
  for (int s : absorbers(photoEngine(m_source_manager)->chemistry(), ch)) rho.push_back(&state.speciesConserved(0, s));
  m_shell_rays.setDensities(rho);
}

/**
 * @brief Flux entering every cell of the shell. The line through the centre of the cell along x is followed from r_max to the point xa
 * where it enters the cell; the source term of the cell takes the length xb - xa of its path in the cell (PhotoionizationEngine).
 */
void AmrMultifluidSolver::shellRadiation(const MultifluidState &state, Real time, amrex::MultiFab &flux, amrex::MultiFab &path) {
  BL_PROFILE("shellRadiation");
  const auto engine = photoEngine(m_source_manager);
  const PhotoChemistry &chem = engine->chemistry();
  const SpeciesRegistry &reg = m_state.registry();
  std::vector<int> ch;
  absorbers(chem, ch);
  updateRayDensities(state);
  const Shell::GridData g = m_shell_grid->data();
  const int nb = chem.numBins();
  const Real rm2 = g.rf[0] * g.rf[0], R = g.rf[g.nr];
  std::vector<Real> F(nb);
  Real N[kMaxSpecies];
  for (amrex::MFIter mfi(flux); mfi.isValid(); ++mfi) {
    auto f = flux.array(mfi);
    auto w = path.array(mfi);
    amrex::LoopOnCpu(mfi.validbox(), [&](int i, int j, int k) {
      const Vector3 x = g.position(i, j, k);
      Real xa, xb;
      m_shell_rays.chord(i, j, k, xa, xb);
      w(i, j, k, PhotoionizationEngine::PathComp::length) = xb - xa;
      w(i, j, k, PhotoionizationEngine::PathComp::x) = x.x;
      w(i, j, k, PhotoionizationEngine::PathComp::y) = x.y;
      w(i, j, k, PhotoionizationEngine::PathComp::z) = x.z;
      const bool shadow = x.x > 0.0 && x.y * x.y + x.z * x.z < rm2;
      if (shadow || !m_shell_rays.column(x.y, x.z, -R, xa, N)) { for (int b = 0; b < nb; ++b) f(i, j, k, b) = 0.0; return; }
      if (m_shell_light.nb > 0) m_shell_light.at(x.y, x.z, time, F.data());
      else for (int b = 0; b < nb; ++b) F[b] = ProblemPhotoInflowFlux(b, x.y, x.z, time, chem.incidentFluxes()[b], m_prob_params);
      for (int b = 0; b < nb; ++b) f(i, j, k, b) = F[b] * std::exp(-opticalDepth(chem, reg, ch, N, b));
    });
  }
}

/**
 * @brief Flux of the Cartesian rays on the day side of the sphere r_max, on a grid in (y, z). In the cell that holds the point
 * x = -sqrt(r_max^2 - y^2 - z^2): flux entering the cell times T^((x - x_lo) / dx), T the transmission of the cell, bilinear in y and z.
 */
void AmrMultifluidSolver::hierarchyLight(Real time) {
  const auto engine = photoEngine(m_source_manager);
  if (!engine) return;
  BL_PROFILE("hierarchyLight");
  m_source_manager.prepareHierarchy(m_state, geom, finest_level, time, 0.0);
  Shell::EntranceMap &L = m_shell->m_shell_light;
  std::swap(L.f[0], L.f[1]);
  L.t[0] = L.t[1];
  L.t[1] = time;
  const int nb = L.nb;
  std::vector<amrex::MultiFab> ray(finest_level + 1);
  for (int lev = 0; lev <= finest_level; ++lev) {
    ray[lev].define(boxArray(lev), DistributionMap(lev), 2 * nb, amrex::IntVect(0, 1, 1));
    ray[lev].setVal(-1.0);   // stays in the ghost cells without a neighbour on this level
    amrex::MultiFab::Copy(ray[lev], engine->transport().fluxIn(lev), 0, 0, nb, 0);
    amrex::MultiFab::Copy(ray[lev], engine->transport().transmission(lev), 0, nb, nb, 0);
    ray[lev].FillBoundary(geom[lev].periodicity());
  }
  bool wall[3][2];
  for (int d = 0; d < 3; ++d) for (int s = 0; s < 2; ++s) wall[d][s] = (m_bc_type[d][s] == BoundaryType::Reflective);
  std::vector<Real> &f = L.f[1];
  std::fill(f.begin(), f.end(), 0.0);
  amrex::Gpu::streamSynchronize();
  const Real R = -L.lo;
  for (int c = 0; c < L.m; ++c) {
    for (int a = 0; a < L.m; ++a) {
      Vector3 p{0.0, L.node(a), L.node(c)};
      const Real b2 = p.y * p.y + p.z * p.z;
      p.x = -std::sqrt(std::max(R * R - b2, Real(0.0)));
      Real sgn[3];
      int box = -1;
      const int lev = findCell(*this, finest_level, p, wall, sgn, box);
      if (DistributionMap(lev)[box] != amrex::ParallelDescriptor::MyProc()) continue;
      const CellMetric mt = cellMetric(lev);
      const Real u = (p.y - mt.lo[1]) / mt.dx[1] - 0.5, v = (p.z - mt.lo[2]) / mt.dx[2] - 0.5, w = (p.x - mt.lo[0]) / mt.dx[0];
      const int i = static_cast<int>(std::floor(w)), j = static_cast<int>(std::floor(u)), k = static_cast<int>(std::floor(v));
      auto q = ray[lev].const_array(box);
      auto at = [&](int jj, int kk, int b) { return q(i, jj, kk, b) * std::pow(q(i, jj, kk, nb + b), w - i); };
      const bool four = q(i, j, k, 0) >= 0.0 && q(i, j + 1, k, 0) >= 0.0 && q(i, j, k + 1, 0) >= 0.0 && q(i, j + 1, k + 1, 0) >= 0.0;
      const int jn = static_cast<int>(std::floor(u + 0.5)), kn = static_cast<int>(std::floor(v + 0.5));
      for (int b = 0; b < nb; ++b)
        f[b + static_cast<std::size_t>(nb) * (a + static_cast<std::size_t>(L.m) * c)] =
            four ? (1.0 - v + k) * ((1.0 - u + j) * at(j, k, b) + (u - j) * at(j + 1, k, b)) + (v - k) * ((1.0 - u + j) * at(j, k + 1, b) + (u - j) * at(j + 1, k + 1, b))
                 : at(jn, kn, b);
    }
  }
  amrex::ParallelDescriptor::ReduceRealSum(f.data(), static_cast<int>(f.size()));
}

void AmrMultifluidSolver::coveredColumns(int lev, int which) {
  const Shell::Rays &rays = m_shell->m_shell_rays;
  if (!rays.defined()) return;
  Shell::CoveredCells &C = m_coupling.covered[lev];
  const CellMetric mt = cellMetric(lev);
  const int na = rays.numAbsorbers();
  std::vector<Real> &N = C.column[which];
  N.resize(C.cells.size() * na);
  for (std::size_t m = 0; m < C.cells.size(); ++m) {
    const amrex::IntVect &c = C.cells[m];
    Real x, y, z;
    mt.center(c[0], c[1], c[2], x, y, z);
    if (!rays.column(y, z, x - 0.5 * mt.dx[0], x + 0.5 * mt.dx[0], &N[m * na]) ) N[m * na] = -1.0;
  }
}

void AmrMultifluidSolver::coveredTransmission(int lev, Real time, amrex::MultiFab &tr) {
  if (m_shell->finest_level < 0 || !m_shell->m_state.magneticField(0).ok()) return;   // start-up
  refreshCovered(lev);
  const Shell::CoveredCells &C = m_coupling.covered[lev];
  const PhotoChemistry &chem = photoEngine(m_source_manager)->chemistry();
  std::vector<int> ch;
  const int na = static_cast<int>(absorbers(chem, ch).size()), nb = chem.numBins();
  const Real f = m_coupling.weight(time);
  amrex::Gpu::streamSynchronize();
  for (const auto &rg : C.ranges) {
    auto T = tr.array(rg.box);
    for (std::size_t m = rg.begin; m < rg.end; ++m) {
      const amrex::IntVect &c = C.cells[m];
      const Real *a = &C.column[0][m * na], *b = &C.column[1][m * na];
      Real N[kMaxSpecies];
      for (int q = 0; q < na; ++q) N[q] = (1.0 - f) * a[q] + f * b[q];
      for (int q = 0; q < nb; ++q) T(c[0], c[1], c[2], q) = (a[0] < 0.0) ? Real(0.0) : std::exp(-opticalDepth(chem, m_state.registry(), ch, N, q));
    }
  }
}

// =====================================================================================================================
// Fluxes through the interface: mass of every species, total momentum, total energy
// =====================================================================================================================

/**
 * @brief Conserved fluxes through a face: the mass of every species, the total momentum (gas, Maxwell stress, electron pressure) and the
 * total energy (gas, electron enthalpy, Poynting flux). Without the energy correction the species energies are not tied to the field:
 * then the energy of the species alone. Only totals of momentum and energy: friction and heat exchange move both between the species.
 */
static void conservedFlux(const amrex::Array4<const Real> &F, int i, int j, int k, int ns, const FluxLayout &lay, bool total_energy, Real *q) {
  for (int c = 0; c < 4; ++c) q[ns + c] = 0.0;
  for (int s = 0; s < ns; ++s) {
    q[s] = F(i, j, k, lay.species(s) + D_INDEX);
    for (int c = 0; c < 3; ++c) {
      q[ns + c] += F(i, j, k, lay.species(s) + MX_INDEX + c);
      if (lay.nps > 0) q[ns + c] += F(i, j, k, lay.pstress(s) + c);
    }
    q[ns + 3] += F(i, j, k, lay.species(s) + ENG_INDEX);
  }
  for (int c = 0; c < 3; ++c) q[ns + c] += F(i, j, k, lay.maxwell() + c) + F(i, j, k, lay.pe() + c);
  if (total_energy) q[ns + 3] += F(i, j, k, lay.poynting()) + F(i, j, k, lay.enthalpy());
}

void AmrMultifluidSolver::accumulateInterfaceFlux(int lev, Real w_dt, const FaceFluxData &ff) {
  const int ns = m_state.registry().numSpecies();
  const FluxLayout lay = fluxLayout();
  const bool poynting = (m_energy_correction != EnergyCorrection::Off);
  amrex::Gpu::streamSynchronize();
  if (m_is_shell) {
    if (!(m_interface_radius > 0.0)) return;
    const Shell::GridData g = m_shell_grid->data();
    int i = 0;
    while (i < g.nr - 1 && g.rf[i + 1] <= m_interface_radius) ++i;
    const Real f = (m_interface_radius - g.rf[i]) / (g.rf[i + 1] - g.rf[i]);   // linear between the two faces around the sphere
    for (amrex::MFIter mfi(m_state.magneticField(0)); mfi.isValid(); ++mfi) {
      auto F = ff.flux[0].const_array(mfi);
      amrex::Box b = mfi.validbox();
      b.setRange(0, i, 1);
      amrex::LoopOnCpu(b, [&](int, int j, int k) {
        Real a[kMaxSpecies + 4], c[kMaxSpecies + 4];
        conservedFlux(F, i, j, k, ns, lay, poynting, a);
        conservedFlux(F, i + 1, j, k, ns, lay, poynting, c);
        for (int q = 0; q < ns + 4; ++q) m_shell_passed[q] += w_dt * ((1.0 - f) * a[q] + f * c[q]);
      });
    }
    return;
  }
  const CellMetric mt = cellMetric(lev);
  const Real ri2 = mt.r_cover * mt.r_cover;
  amrex::iMultiFab fine;   // 1: not covered by a finer level
  const auto &ba = m_state.magneticField(lev).boxArray();
  const auto &dm = m_state.magneticField(lev).DistributionMap();
  const bool has_fine = lev < finest_level;
  if (has_fine) fine = amrex::makeFineMask(ba, dm, amrex::IntVect(1), boxArray(lev + 1), refRatio(lev), geom[lev].periodicity(), 1, 0);
  // Every face of the composite grid between a cell below the interface and one above it counts once: on its level if both cells are
  // on it, by the fine cell where the neighbour is on the next coarser level (the centre of the coarse cell decides on its side).
  amrex::iMultiFab on_level;
  if (lev > 0) {
    on_level.define(ba, dm, 1, 1);
    on_level.BuildMask(geom[lev].Domain(), geom[lev].periodicity(), /*covered=*/1, /*notcovered=*/0, /*physbnd=*/2, /*interior=*/1);
  }
  const amrex::IntVect rr = (lev > 0) ? refRatio(lev - 1) : amrex::IntVect(1);
  const CellMetric mc = (lev > 0) ? cellMetric(lev - 1) : mt;
  const Real vol = mt.dx[0] * mt.dx[1] * mt.dx[2];
  for (amrex::MFIter mfi(ff.flux[0]); mfi.isValid(); ++mfi) {
    FaceFluxArrays F{};
    for (int d = 0; d < 3; ++d) F[d] = ff.flux[d].const_array(mfi);
    auto fm = has_fine ? fine.const_array(mfi) : amrex::Array4<const int>{};
    auto lm = (lev > 0) ? on_level.const_array(mfi) : amrex::Array4<const int>{};
    auto inside = [&](const CellMetric &m, int i, int j, int k) { Real x, y, z; m.center(i, j, k, x, y, z); return x * x + y * y + z * z < ri2; };
    amrex::LoopOnCpu(ba[mfi.index()], [&](int i, int j, int k) {
      if (has_fine && !fm(i, j, k)) return;
      const bool me = inside(mt, i, j, k);
      if (!me && lev == 0) return;
      for (int d = 0; d < 3; ++d) {
        for (int side = 0; side < 2; ++side) {
          const int sg = side ? 1 : -1, a = i + sg * (d == 0), b = j + sg * (d == 1), c = k + sg * (d == 2);
          const int where = (lev > 0) ? lm(a, b, c) : 1;
          if (where == 2) continue;
          if (where == 1) {
            if (!me || inside(mt, a, b, c) || (has_fine && !fm(a, b, c))) continue;
          } else if (inside(mc, amrex::coarsen(a, rr[0]), amrex::coarsen(b, rr[1]), amrex::coarsen(c, rr[2])) == me) {
            continue;
          }
          const int fi = i + side * (d == 0), fj = j + side * (d == 1), fk = k + side * (d == 2);
          const Real w = (me ? 1.0 : -1.0) * w_dt * sg * vol / mt.dx[d];   // positive: from below to above
          Real v[kMaxSpecies + 4];
          conservedFlux(F[d], fi, fj, fk, ns, lay, poynting, v);
          for (int q = 0; q < ns + 4; ++q) m_coupling.entered[q] += w * v[q];
        }
      }
    });
  }
}

/**
 * The sphere r_i and the staircase of Cartesian faces that stands for it enclose thin gaps. The part of a covered cell above the sphere (+)
 * belongs to neither grid, the part of another cell below it (-) to both. With V their volumes, the flux through the staircase is that
 * through the sphere plus the signed sum over the gaps of S V - d(U V)/dt, S the sources. `entered` leaves this sum out:
 *   - the content U V is taken at the start and at the end of the coarse step (coupleShell, closeInterfaceStep), a function of the state;
 *   - the sources of the fluid step are dU/dt + div F of the assembled right-hand side, zero to round-off without forces (accumulateGapSource);
 *   - those of the stiff step are the change of the content over it (gapContent before and after), for which it also integrates the
 *     covered cells of the gap (buildStiffSkipMask).
 */
void AmrMultifluidSolver::refreshGap(int lev) {
  if (static_cast<int>(m_coupling.gap.size()) <= lev) m_coupling.gap.resize(max_level + 1);
  Shell::GapCells &G = m_coupling.gap[lev];
  const auto &ba = m_state.magneticField(lev).boxArray();
  const auto &dm = m_state.magneticField(lev).DistributionMap();
  const bool has_fine = lev < finest_level;
  const amrex::BoxArray fba = has_fine ? boxArray(lev + 1) : amrex::BoxArray();
  if (G.ba == ba && G.dm == dm && G.fine == fba) return;
  G.ba = ba; G.dm = dm; G.fine = fba;
  G.cells.clear();
  const CellMetric mt = cellMetric(lev);
  const Real ri = m_coupling.r_interface, rc2 = mt.r_cover * mt.r_cover, vol = mt.dx[0] * mt.dx[1] * mt.dx[2];
  const Real reach = 0.5 * std::sqrt(mt.dx[0] * mt.dx[0] + mt.dx[1] * mt.dx[1] + mt.dx[2] * mt.dx[2]);
  amrex::iMultiFab fine;
  if (has_fine) fine = amrex::makeFineMask(ba, dm, fba, refRatio(lev), 1, 0);
  constexpr int m = 6;   // sub-cells per direction for the volume of the part of a cell (numerical choice)
  for (amrex::MFIter mfi(m_state.magneticField(lev)); mfi.isValid(); ++mfi) {
    auto fm = has_fine ? fine.const_array(mfi) : amrex::Array4<const int>{};
    amrex::LoopOnCpu(mfi.validbox(), [&](int i, int j, int k) {
      Real x, y, z;
      mt.center(i, j, k, x, y, z);
      const Real r2 = x * x + y * y + z * z;
      if (std::abs(std::sqrt(r2) - ri) >= reach || (has_fine && !fm(i, j, k))) return;
      const bool covered = r2 < rc2;
      int other = 0;
      for (int c = 0; c < m; ++c) for (int b = 0; b < m; ++b) for (int a = 0; a < m; ++a) {
        const Real X = x + ((a + 0.5) / m - 0.5) * mt.dx[0], Y = y + ((b + 0.5) / m - 0.5) * mt.dx[1], Z = z + ((c + 0.5) / m - 0.5) * mt.dx[2];
        other += ((X * X + Y * Y + Z * Z < ri * ri) != covered);
      }
      if (other > 0) G.cells.push_back({mfi.index(), i, j, k, (covered ? 1.0 : -1.0) * vol * other / Real(m * m * m)});
    });
  }
}

/// q += w * (mass of every species, total momentum, total energy) of a cell of level lev
void AmrMultifluidSolver::addCellContent(int lev, int box, int i, int j, int k, Real w, std::vector<Real> &q) const {
  const int ns = m_state.registry().numSpecies();
  SpeciesConsArrays u{};
  for (int s = 0; s < ns; ++s) {
    u[s] = m_state.speciesConserved(lev, s).const_array(box);
    q[s] += w * u[s](i, j, k, D_INDEX);
    for (int d = 0; d < 3; ++d) q[ns + d] += w * u[s](i, j, k, MX_INDEX + d);
    q[ns + 3] += w * u[s](i, j, k, ENG_INDEX);
  }
  if (m_energy_correction == EnergyCorrection::Off) return;   // the energies are not tied to the field (conservedFlux)
  const auto b = m_state.magneticField(lev).const_array(box);
  for (int d = 0; d < 3; ++d) q[ns + 3] += 0.5 * w * b(i, j, k, BX_INDEX + d) * b(i, j, k, BX_INDEX + d);
  if (m_electrons_evolved) {
    const SampleState S = sampleState(m_state.registry(), m_electrons_evolved, m_gamma_e, dualSelect());
    const Real n = electronDensityAt(u, ns, S.qm, i, j, k);
    if (n > 0.0) q[ns + 3] += w * electronPressureFromEntropy(m_state.electronEntropy(lev).const_array(box)(i, j, k, 0), n, S.gamma_e) / (S.gamma_e - 1.0);
  }
}

/// Signed sum over the gap cells of level lev on this rank
std::vector<Real> AmrMultifluidSolver::gapContent(int lev) {
  refreshGap(lev);
  amrex::Gpu::streamSynchronize();
  std::vector<Real> q(m_coupling.entered.size(), 0.0);
  for (const auto &c : m_coupling.gap[lev].cells) addCellContent(lev, c.box, c.i, c.j, c.k, c.w, q);
  return q;
}

/**
 * @brief entered += sign * (content above the sphere of the coarsest cells that the sphere cuts, summed over the finest cells in them).
 * Called before (-1) and after (+1) a regrid: other cells at the interface stand for another staircase, and interpolated values do not keep
 * the content of the part above the sphere. The difference is returned like a flux difference.
 */
void AmrMultifluidSolver::addInterfaceRegion(Real sign) {
  amrex::Gpu::streamSynchronize();
  std::vector<Real> q(m_coupling.entered.size(), 0.0);
  const CellMetric m0 = cellMetric(0);
  const Real ri = m_coupling.r_interface;
  amrex::IntVect rr(1);
  for (int lev = 0; lev <= finest_level; ++lev) {
    if (lev > 0) rr *= refRatio(lev - 1);
    refreshGap(lev);
    std::map<std::array<int, 4>, Real> cut;
    for (const auto &g : m_coupling.gap[lev].cells) cut[{g.box, g.i, g.j, g.k}] = g.w;
    const CellMetric mt = cellMetric(lev);
    const Real vol = mt.dx[0] * mt.dx[1] * mt.dx[2];
    const bool has_fine = lev < finest_level;
    amrex::iMultiFab fine;
    if (has_fine) fine = amrex::makeFineMask(boxArray(lev), DistributionMap(lev), boxArray(lev + 1), refRatio(lev), 1, 0);
    for (amrex::MFIter mfi(m_state.magneticField(lev)); mfi.isValid(); ++mfi) {
      auto fm = has_fine ? fine.const_array(mfi) : amrex::Array4<const int>{};
      amrex::LoopOnCpu(mfi.validbox(), [&](int i, int j, int k) {
        if (has_fine && !fm(i, j, k)) return;
        Real x, y, z;
        m0.center(amrex::coarsen(i, rr[0]), amrex::coarsen(j, rr[1]), amrex::coarsen(k, rr[2]), x, y, z);
        Real near = 0.0, far = 0.0;   // squared distances of the nearest and the farthest point of the coarsest cell
        const Real X[3] = {std::abs(x), std::abs(y), std::abs(z)};
        for (int d = 0; d < 3; ++d) {
          near += amrex::max(X[d] - 0.5 * m0.dx[d], Real(0.0)) * amrex::max(X[d] - 0.5 * m0.dx[d], Real(0.0));
          far += (X[d] + 0.5 * m0.dx[d]) * (X[d] + 0.5 * m0.dx[d]);
        }
        if (near >= ri * ri || far <= ri * ri) return;
        mt.center(i, j, k, x, y, z);
        const bool covered = x * x + y * y + z * z < mt.r_cover * mt.r_cover;
        const auto it = cut.find({mfi.index(), i, j, k});
        const Real w = (covered ? Real(0.0) : vol) + (it != cut.end() ? it->second : Real(0.0));
        if (w > 0.0) addCellContent(lev, mfi.index(), i, j, k, w, q);
      });
    }
  }
  for (std::size_t c = 0; c < q.size(); ++c) m_coupling.entered[c] += sign * q[c];
}

/// entered += sign * (content of the gaps of all levels)
void AmrMultifluidSolver::addGapContent(Real sign) {
  for (int lev = 0; lev <= finest_level; ++lev) {
    const std::vector<Real> q = gapContent(lev);
    for (std::size_t c = 0; c < q.size(); ++c) m_coupling.entered[c] += sign * q[c];
  }
}

void AmrMultifluidSolver::closeInterfaceStep() { addGapContent(1.0); }

void AmrMultifluidSolver::accumulateGapSource(int lev, Real w_dt, const FaceFluxData &ff, const amrex::Vector<amrex::MultiFab> &rhs_species,
                                              const amrex::MultiFab *rhs_etot) {
  refreshGap(lev);
  const int ns = m_state.registry().numSpecies();
  const FluxLayout lay = fluxLayout();
  const CellMetric mt = cellMetric(lev);
  amrex::Gpu::streamSynchronize();
  for (const auto &c : m_coupling.gap[lev].cells) {
    const int i = c.i, j = c.j, k = c.k;
    std::vector<Real> S(ns + 4, 0.0);
    for (int s = 0; s < ns; ++s) {
      const auto rh = rhs_species[s].const_array(c.box);
      S[s] = rh(i, j, k, D_INDEX);
      for (int d = 0; d < 3; ++d) S[ns + d] += rh(i, j, k, MX_INDEX + d);
      if (!rhs_etot) S[ns + 3] += rh(i, j, k, ENG_INDEX);
    }
    if (rhs_etot) S[ns + 3] = rhs_etot->const_array(c.box)(i, j, k);
    for (int d = 0; d < 3; ++d) {
      const auto F = ff.flux[d].const_array(c.box);
      Real lo[kMaxSpecies + 4], hi[kMaxSpecies + 4];
      conservedFlux(F, i, j, k, ns, lay, rhs_etot != nullptr, lo);
      conservedFlux(F, i + (d == 0), j + (d == 1), k + (d == 2), ns, lay, rhs_etot != nullptr, hi);
      for (int q = 0; q < ns + 4; ++q) S[q] += (hi[q] - lo[q]) / mt.dx[d];
    }
    for (int q = 0; q < ns + 4; ++q) m_coupling.entered[q] -= w_dt * c.w * S[q];
  }
}

/**
 * @brief What left the shell through the interface but did not enter the Cartesian grid (its first faces form a staircase and reconstruct
 * the state on their own) is added to the cells with r_i <= r < r_i + 2 dx, dx of the level of the cell:
 *   1. mass: all conserved variables of species s times 1 + dm_s / M_s, which keeps its velocity and temperature, and T_e;
 *   2. total momentum: the same velocity change dP / M for all species;
 *   3. total energy: all thermal energies, electrons included, times 1 + dE / E_th.
 * Momentum and energy that step 1 brings, and the kinetic energy of step 2, are taken off the debt first. A step changes a species or the
 * thermal energy by 10 % and the velocity by 0.1 sqrt(E_th / M) at most (numerical thresholds); the rest is added in the following steps.
 */
void AmrMultifluidSolver::correctInterfaceFlux() {
  const int ns = m_state.registry().numSpecies(), nq = ns + 4;
  Shell::Coupling &C = m_coupling;
  Real copies = 1.0;   // a domain bounded by reflective planes through the centre holds a part of the sphere
  bool mirror[3] = {false, false, false};
  for (int d = 0; d < 3; ++d)
    for (int side = 0; side < 2; ++side)
      if (m_bc_type[d][side] == BoundaryType::Reflective && std::abs(side ? geom[0].ProbHi(d) : geom[0].ProbLo(d)) < 1.0e-10 * geom[0].CellSize(d)) { copies *= 2.0; mirror[d] = true; }
  C.passed = m_shell->m_shell_passed;
  amrex::ParallelDescriptor::ReduceRealSum(C.passed.data(), nq);
  amrex::ParallelDescriptor::ReduceRealSum(C.entered.data(), nq);
  for (int d = 0; d < 3; ++d) if (mirror[d]) C.passed[ns + d] = C.entered[ns + d] = 0.0;   // cancelled by the mirror image
  for (int q = 0; q < nq; ++q) {
    C.entered[q] *= copies;
    C.sum_passed[q] += C.passed[q]; C.sum_entered[q] += C.entered[q];
    C.debt[q] += C.passed[q] - C.entered[q];
    C.passed[q] = 0.0; C.entered[q] = 0.0;
    m_shell->m_shell_passed[q] = 0.0;
  }
  if (C.correct == 0) return;
  const Real ri = C.r_interface;
  const SampleState S = sampleState(m_state.registry(), m_electrons_evolved, m_gamma_e, dualSelect());
  amrex::Gpu::streamSynchronize();
  struct Cell { SpeciesRhsArrays u; amrex::Array4<Real> ee; int i, j, k; Real vol; };
  std::vector<Cell> cells;
  for (int lev = 0; lev <= finest_level; ++lev) {
    const CellMetric mt = cellMetric(lev);
    refreshGap(lev);
    amrex::iMultiFab fine;
    if (lev < finest_level) fine = amrex::makeFineMask(boxArray(lev), DistributionMap(lev), boxArray(lev + 1), refRatio(lev), 1, 0);
    for (amrex::MFIter mfi(m_state.magneticField(lev)); mfi.isValid(); ++mfi) {
      Cell c{};
      for (int s = 0; s < ns; ++s) c.u[s] = m_state.speciesConserved(lev, s).array(mfi);
      if (m_electrons_evolved) c.ee = m_state.electronEntropy(lev).array(mfi);
      const Real vol = mt.dx[0] * mt.dx[1] * mt.dx[2], r1 = ri + 2.0 * mt.dx[0];   // two cells of the level
      std::map<std::array<int, 3>, Real> cut;   // a cell cut by the sphere counts with its part above it
      for (const auto &g : C.gap[lev].cells) if (g.box == mfi.index() && g.w < 0.0) cut[{g.i, g.j, g.k}] = g.w;
      auto fm = (lev < finest_level) ? fine.const_array(mfi) : amrex::Array4<const int>{};
      amrex::LoopOnCpu(mfi.validbox(), [&](int i, int j, int k) {
        Real x, y, z;
        mt.center(i, j, k, x, y, z);
        const Real r2 = x * x + y * y + z * z;
        if (r2 < ri * ri || r2 >= r1 * r1 || (lev < finest_level && !fm(i, j, k))) return;
        c.i = i; c.j = j; c.k = k;
        const auto it = cut.find({i, j, k});
        c.vol = (vol + (it != cut.end() ? it->second : Real(0.0))) * copies;
        cells.push_back(c);
      });
    }
  }
  auto thermal = [&](const amrex::Array4<Real> &u, int i, int j, int k) {
    const Real ke = 0.5 * (u(i, j, k, MX_INDEX) * u(i, j, k, MX_INDEX) + u(i, j, k, MY_INDEX) * u(i, j, k, MY_INDEX) + u(i, j, k, MZ_INDEX) * u(i, j, k, MZ_INDEX)) / u(i, j, k, D_INDEX);
    return amrex::max(thermalEnergy(u(i, j, k, ENG_INDEX), ke, m_dual_energy ? u(i, j, k, DUAL_INDEX) : Real(0.0), S.dsel), Real(0.0));
  };
  // of all these cells: mass of every species, momentum, energy, and the thermal energy
  auto totals = [&]() {
    std::vector<Real> t(nq + 1, 0.0);
    for (const Cell &c : cells) {
      for (int s = 0; s < ns; ++s) {
        const auto &u = c.u[s];
        if (!(u(c.i, c.j, c.k, D_INDEX) > 0.0)) continue;
        t[s] += u(c.i, c.j, c.k, D_INDEX) * c.vol;
        for (int q = 0; q < 3; ++q) t[ns + q] += u(c.i, c.j, c.k, MX_INDEX + q) * c.vol;
        t[ns + 3] += u(c.i, c.j, c.k, ENG_INDEX) * c.vol;
        t[nq] += thermal(u, c.i, c.j, c.k) * c.vol;
      }
      if (S.electrons) {
        const Real n = electronDensityAt(c.u, ns, S.qm, c.i, c.j, c.k);
        const Real e = (n > 0.0) ? electronPressureFromEntropy(c.ee(c.i, c.j, c.k, 0), n, S.gamma_e) / (S.gamma_e - 1.0) * c.vol : Real(0.0);
        t[ns + 3] += e; t[nq] += e;
      }
    }
    amrex::ParallelDescriptor::ReduceRealSum(t.data(), nq + 1);
    for (int d = 0; d < 3; ++d) if (mirror[d]) t[ns + d] = 0.0;
    return t;
  };
  auto clip = [](Real v) { return amrex::max(Real(-0.1), amrex::min(Real(0.1), v)); };
  std::vector<Real> t0 = totals();
  // 1. mass
  std::vector<Real> fac(ns, 1.0);
  for (int s = 0; s < ns; ++s) {
    if (!(t0[s] > 0.0)) continue;
    const Real e = clip(C.debt[s] / t0[s]);
    fac[s] = 1.0 + e;
    C.debt[s] -= e * t0[s];
  }
  for (const Cell &c : cells) {
    Real T_e = 0.0;
    if (S.electrons) {
      const Real n = electronDensityAt(c.u, ns, S.qm, c.i, c.j, c.k);
      T_e = (n > 0.0) ? electronPressureFromEntropy(c.ee(c.i, c.j, c.k, 0), n, S.gamma_e) / n : Real(0.0);
    }
    for (int s = 0; s < ns; ++s) if (c.u[s](c.i, c.j, c.k, D_INDEX) > 0.0) for (int q = 0; q < NUM_FLUID_VARS; ++q) c.u[s](c.i, c.j, c.k, q) *= fac[s];
    if (S.electrons) {
      const Real n = electronDensityAt(c.u, ns, S.qm, c.i, c.j, c.k);
      c.ee(c.i, c.j, c.k, 0) = electronEntropyFromPressure(n * T_e, n, S.gamma_e);
    }
  }
  if (C.correct == 2) { for (int q = ns; q < nq; ++q) C.debt[q] = 0.0; return; }   // mass alone
  std::vector<Real> t1 = totals();
  for (int q = ns; q < nq; ++q) C.debt[q] -= t1[q] - t0[q];
  // 2. momentum
  Real M = 0.0, du[3], size = 0.0;
  for (int s = 0; s < ns; ++s) M += t1[s];
  if (!(M > 0.0) || !(t1[nq] > 0.0)) return;
  for (int d = 0; d < 3; ++d) { du[d] = C.debt[ns + d] / M; size += du[d] * du[d]; }
  const Real limit = 0.1 * std::sqrt(t1[nq] / M), f = (std::sqrt(size) > limit) ? limit / std::sqrt(size) : Real(1.0);
  for (int d = 0; d < 3; ++d) { du[d] *= f; C.debt[ns + d] -= du[d] * M; }
  for (const Cell &c : cells) {
    for (int s = 0; s < ns; ++s) {
      const auto &u = c.u[s];
      const Real rho = u(c.i, c.j, c.k, D_INDEX);
      if (!(rho > 0.0)) continue;
      for (int d = 0; d < 3; ++d) {
        u(c.i, c.j, c.k, ENG_INDEX) += u(c.i, c.j, c.k, MX_INDEX + d) * du[d] + 0.5 * rho * du[d] * du[d];
        u(c.i, c.j, c.k, MX_INDEX + d) += rho * du[d];
      }
    }
  }
  // 3. energy
  const std::vector<Real> t2 = totals();
  C.debt[ns + 3] -= t2[ns + 3] - t1[ns + 3];
  const Real e = clip(C.debt[ns + 3] / t2[nq]);
  C.debt[ns + 3] -= e * t2[nq];
  for (const Cell &c : cells) {
    for (int s = 0; s < ns; ++s) {
      const auto &u = c.u[s];
      if (!(u(c.i, c.j, c.k, D_INDEX) > 0.0)) continue;
      const Real th = e * thermal(u, c.i, c.j, c.k);
      u(c.i, c.j, c.k, ENG_INDEX) += th;
      if (m_dual_energy) u(c.i, c.j, c.k, DUAL_INDEX) *= 1.0 + e;
    }
    if (S.electrons) c.ee(c.i, c.j, c.k, 0) *= 1.0 + e;
  }
}

void AmrMultifluidSolver::coupleShell(Real time, Real dt) {
  BL_PROFILE("coupleShell");
  // after a sub-cycled step the covered coarse cells hold the means of finer cells: the step starts from the shell solution, as after a restart
  for (int lev = 0; lev <= finest_level; ++lev) applyInternalBoundary(lev, time);
  for (int lev = 0; lev <= finest_level; ++lev) fillGhostCells(lev, time);
  hierarchyToShell(time);
  hierarchyLight(time);
  correctInterfaceFlux();
  Shell::Coupling &C = m_coupling;
  if (m_shell_monitor > 0 && m_step_count % m_shell_monitor == 0) {
    amrex::Print().SetPrecision(8) << "SHELL t " << time;
    const int ns = m_state.registry().numSpecies();
    const char *total[4] = {"momentum_x", "momentum_y", "momentum_z", "energy"};
    for (int s = 0; s < static_cast<int>(C.debt.size()); ++s)
      amrex::Print().SetPrecision(8) << " | " << (s < ns ? std::string(m_state.registry().getSpecies(s).name) : std::string(total[s - ns])) << " passed " << C.sum_passed[s] << " entered " << C.sum_entered[s] << " debt " << C.debt[s];
    amrex::Print() << "\n";
  }
  for (int lev = 0; lev <= finest_level; ++lev) {
    refreshCovered(lev);
    std::swap(C.covered[lev].w[0], C.covered[lev].w[1]);
    std::swap(C.covered[lev].column[0], C.covered[lev].column[1]);
  }
  C.t[0] = time;
  m_shell_substeps = m_shell->advanceShellTo(time + dt);
  C.t[1] = time + dt;
  shellToCovered(1);
  addGapContent(-1.0);   // the state is still that of the start of the step
}

/// Advances only the shell. The output is written by the Cartesian solver, as in a coupled run (restart included).
void AmrMultifluidSolver::evolveShellAlone(Real target_time, int max_steps) {
  AmrMultifluidSolver &S = *m_shell;
  const bool by_time = (m_plot_int <= 0);
  if (by_time && !(m_plot_dt > 0.0)) m_plot_dt = target_time / 100.0;
  while (S.m_cum_time < target_time * (1.0 - 1.0e-12) && S.m_step_count < max_steps) {
    const Real next = by_time ? std::min(target_time, (std::floor(S.m_cum_time / m_plot_dt + 1.0e-9) + 1.0) * m_plot_dt) : target_time;
    S.computeGLMSpeed();
    const Real left = next - S.m_cum_time, dt = S.computeTimeStep();
    const Real t0 = amrex::second();
    S.advanceStep(left / std::ceil(left / dt * (1.0 - 1.0e-12)));
    if (std::abs(S.m_cum_time - next) < 1.0e-12 * next) S.m_cum_time = next;
    Real wall = amrex::second() - t0;
    amrex::ParallelDescriptor::ReduceRealMax(wall);
    amrex::Print() << "Shell step " << S.m_step_count << " | t = " << S.m_cum_time << " | dt = " << dt << " | wall " << wall << " s\n";
    const bool last = S.m_cum_time >= target_time || S.m_step_count >= max_steps;
    if (last || (by_time ? S.m_cum_time == next : S.m_step_count % m_plot_int == 0)) {
      m_cum_time = S.m_cum_time;
      m_step_count = S.m_step_count;
      writePlotfile();
    }
  }
}

// =====================================================================================================================
// Restart: the conserved variables as they are in memory
// =====================================================================================================================

static std::string hexReal(Real v) { char b[64]; std::snprintf(b, sizeof(b), "%a", v); return b; }

void AmrMultifluidSolver::writeShellState(const std::string &dir) const {
  const AmrMultifluidSolver &S = *m_shell;
  if (amrex::ParallelDescriptor::IOProcessor() && !amrex::UtilCreateDirectory(dir, 0755)) amrex::CreateDirectoryFailed(dir);
  amrex::ParallelDescriptor::Barrier();
  const int ns = m_state.registry().numSpecies();
  for (int s = 0; s < ns; ++s) amrex::VisMF::Write(S.m_state.speciesConserved(0, s), dir + "/cons_" + std::to_string(s));
  amrex::VisMF::Write(S.m_state.magneticField(0), dir + "/mag");
  if (m_electrons_evolved) amrex::VisMF::Write(S.m_state.electronEntropy(0), dir + "/ee");
  if (!m_shell_alone) for (int q = 0; q < 2; ++q) amrex::VisMF::Write(S.m_shell_outer[q], dir + "/outer_" + std::to_string(q));
  Shell::Coupling C = m_coupling;
  std::vector<Real> passed = S.m_shell_passed;
  amrex::ParallelDescriptor::ReduceRealSum(passed.data(), static_cast<int>(passed.size()));
  amrex::ParallelDescriptor::ReduceRealSum(C.entered.data(), static_cast<int>(C.entered.size()));
  if (!amrex::ParallelDescriptor::IOProcessor()) return;
  {
    std::ofstream os(dir + "/coupling");
    for (auto *v : {&passed, &C.entered, &C.debt, &C.sum_passed, &C.sum_entered}) { for (Real q : *v) os << hexReal(q) << " "; os << "\n"; }
  }
  const Shell::EntranceMap &L = S.m_shell_light;
  if (L.nb > 0) {
    std::ofstream os(dir + "/light", std::ios::binary);
    os.write(reinterpret_cast<const char *>(L.t), sizeof(L.t));
    for (const auto &f : L.f) os.write(reinterpret_cast<const char *>(f.data()), f.size() * sizeof(Real));
  }
  const auto g = S.m_shell_grid->data();
  std::ofstream os(dir + "/Header");
  os << "TULIP spherical shell 1\n" << g.nr << " " << g.n << " " << ns << " " << hexReal(g.rf[0]) << " " << hexReal(g.rf[g.nr]) << "\n"
     << hexReal(S.m_cum_time) << " " << S.m_step_count << " " << hexReal(S.m_ch_speed_prev) << " " << hexReal(S.m_shell_outer_t[0]) << " "
     << hexReal(S.m_shell_outer_t[1]) << "\n";
}

void AmrMultifluidSolver::readShellState(const std::string &dir) {
  amrex::Vector<char> buf;
  amrex::ParallelDescriptor::ReadAndBcastFile(dir + "/Header", buf);
  std::istringstream is(std::string(buf.dataPtr()));
  std::string line, a[8];
  std::getline(is, line);
  int nr = 0, n = 0, ns = 0;
  is >> nr >> n >> ns >> a[0] >> a[1] >> a[2] >> m_step_count >> a[3] >> a[4] >> a[5];
  auto num = [](const std::string &s) { return std::strtod(s.c_str(), nullptr); };
  const auto g = m_shell_grid->data();
  if (nr != g.nr || n != g.n || ns != m_state.registry().numSpecies() || num(a[0]) != g.rf[0] || num(a[1]) != g.rf[nr])
    amrex::Abort("Tulip: the shell in " + dir + " has another grid or number of species than the deck");
  m_cum_time = num(a[2]); m_ch_speed_prev = num(a[3]); m_shell_outer_t[0] = num(a[4]); m_shell_outer_t[1] = num(a[5]);
  auto read = [&](amrex::MultiFab &mf, const std::string &name) {
    amrex::MultiFab t;
    amrex::VisMF::Read(t, dir + "/" + name);
    // the file has the boxes of the run that wrote it: valid cells first, then the ghost cells inside the panels
    mf.ParallelCopy(t, 0, 0, mf.nComp(), amrex::IntVect(0), amrex::IntVect(0));
    mf.FillBoundary();
  };
  for (int s = 0; s < ns; ++s) read(m_state.speciesConserved(0, s), "cons_" + std::to_string(s));
  read(m_state.magneticField(0), "mag");
  if (m_electrons_evolved) read(m_state.electronEntropy(0), "ee");
  if (m_bc_type[0][1] == BoundaryType::External) for (int q = 0; q < 2; ++q) read(m_shell_outer[q], "outer_" + std::to_string(q));
}

#endif // AMREX_SPACEDIM == 3
} // namespace Tulip
