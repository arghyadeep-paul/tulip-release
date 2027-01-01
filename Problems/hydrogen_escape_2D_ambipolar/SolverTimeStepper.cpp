/**
 * @file SolverTimeStepper.cpp
 * @brief AmrMultifluidSolver, part: time step, GLM speed, Strang substeps, subcycling (Berger-Colella).
 *        (The solver is split over the files src/Numerics/AmrMultifluidSolver.cpp and src/Numerics/Solver*.cpp; the class is declared
 *        in AmrMultifluidSolver.H and the device helpers they share are in SolverDetail.H.)
 */

#include "src/Numerics/AmrMultifluidSolver.H"
#include "src/Core/HookCheck.H"
#include "src/Core/BuildInfo.H"
#include "src/Physics/Sources/EngineRegistry.H"
#include "src/Core/ParamParser.H"
#include "src/Numerics/Reconstruction.H"
#include "src/Physics/Sources/ElectronBookkeeping.H"
#include "src/Physics/Sources/ElectronThermalExchangeSource.H"
#include "src/Physics/Sources/GravitySource.H"
#include "src/Physics/Sources/MultiFluidCollisionEngine.H"
#include "src/Physics/Sources/MultiFluidReactionEngine.H"
#include "src/Physics/Sources/OpticallyThinCoolingEngine.H"
#include "src/Physics/Sources/PhotoionizationEngine.H"
#include "src/Physics/Sources/ProblemBodyForceSource.H"
#include <AMReX_FillPatchUtil.H>
#include <AMReX_GpuAtomic.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_Math.H>
#include <AMReX_MultiFabUtil.H>
#include <AMReX_ParReduce.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include "src/Numerics/SolverDetail.H"

namespace Tulip {

/**
 * @brief Computes maximum characteristic wave speed max(|u| + c_fast) across all valid cells on level lev.
 * Used for dynamic Dedner GLM error propagation speed c_h and CFL timestep constraints.
 * Excludes internal boundary zones.
 */
Real AmrMultifluidSolver::computeMaxSignalSpeed(int lev) {
  const Real dsel = dualSelect();   // dual energy: pressures from the advanced internal energy where E - rho u^2 / 2 is round-off
  const auto &mag_mf = m_state.magneticField(lev);
  int num_sp = m_state.registry().numSpecies();
  bool has_flags =
      (lev < static_cast<int>(m_cell_flags.size()) && m_cell_flags[lev].nComp() > 0 &&
       m_cell_flags[lev].boxArray() == mag_mf.boxArray() &&
       m_cell_flags[lev].DistributionMap() == mag_mf.DistributionMap());
  auto const &flag_arrays =
      has_flags ? m_cell_flags[lev].const_arrays() : amrex::MultiArray4<const int>{};
  auto const &mag_arrays = mag_mf.const_arrays();
  bool check_obs = hasExcludedCells();
  bool enable_bg_field = m_physics_config.enable_background_field;
  const auto prob_lo = geom[lev].ProbLoArray();
  const CellMetric mt = cellMetric(lev);
  const auto dx = geom[lev].CellSizeArray();
  const ProblemParams prob_params = m_prob_params;
  Real time = m_cum_time;

  // Total ion mass density rho_b = sum over charged species: the plasma Alfven speed of all
  // charged species is B^2 / rho_b
  amrex::MultiFab rho_plasma_mf(mag_mf.boxArray(), mag_mf.DistributionMap(), 1, 0);
  rho_plasma_mf.setVal(0.0);
  for (int s = 0; s < num_sp; ++s) {
    if (m_state.registry().getSpecies(s).is_charged) {
      amrex::MultiFab::Add(rho_plasma_mf, m_state.speciesConserved(lev, s), D_INDEX, 0, 1, 0);
    }
  }
  auto const &plasma_arrays = rho_plasma_mf.const_arrays();
  const amrex::MultiFab ge_pe_mf = electronAcousticTerm(lev);
  auto const &ge_pe_arrays = ge_pe_mf.const_arrays();
  // Lorentz split: every species (neutrals included) carries the field waves of the coupled gas, B^2 / rho over all species
  const bool lsplit = m_lorentz_split;
  const amrex::MultiFab lsp_mf = lorentzSplitSpeeds(lev);
  auto const &lsp_arrays = lsp_mf.const_arrays();

  Real local_max = 0.0;
  for (int s = 0; s < num_sp; ++s) {
    const auto &sp = m_state.registry().getSpecies(s);
    const auto &cons_mf = m_state.speciesConserved(lev, s);
    auto const &cons_arrays = cons_mf.const_arrays();
    Real gamma = sp.eos ? sp.eos->gamma() : (5.0 / 3.0);
    bool is_charged = sp.is_charged;

    Real sp_max = amrex::ParReduce(
        amrex::TypeList<amrex::ReduceOpMax>{},
        amrex::TypeList<Real>{}, cons_mf, amrex::IntVect(0),
        [=] AMREX_GPU_DEVICE(int box_no, int i, int j,
                             int k) noexcept -> Real {
          if (has_flags && (flag_arrays[box_no](i, j, k) & CellFlags::InternalBoundary)) {
            return 0.0;
          }
          if (check_obs) {
            Real x, y, z;
            mt.center(i, j, k, x, y, z);
            ObstacleState obs;
            if (excludedCell(mt, x, y, z, time, s, obs, prob_params)) {
              return 0.0;
            }
          }
          auto const &cons_arr = cons_arrays[box_no];
          Real rho_s = cons_arr(i, j, k, D_INDEX);
          if (!(rho_s > 0.0)) return 0.0;

          auto const &mag_arr = mag_arrays[box_no];
          Tulip::MagneticState mag{
              mag_arr(i, j, k, BX_INDEX), mag_arr(i, j, k, BY_INDEX),
              mag_arr(i, j, k, BZ_INDEX), mag_arr(i, j, k, PSI_INDEX)};

          SpeciesConservedState cons = consAt(cons_arr, i, j, k, dsel);
          IdealGasEOS sp_eos(gamma);
          SpeciesPrimitiveState prim =
              MultifluidState::conservedToPrimitive(cons, sp_eos);
          Real a2 = gamma * prim.pressure / rho_s;
          Real vmag = std::sqrt(prim.vx * prim.vx + prim.vy * prim.vy + prim.vz * prim.vz);

          Real c_wave = 0.0;
          if (lsplit) {
            Real Bt[3] = {mag.Bx, mag.By, mag.Bz};
            if (enable_bg_field) {
              Real x, y, z;
              mt.center(i, j, k, x, y, z);
              Vector3 B0{0.0, 0.0, 0.0};
              ProblemBackgroundField(x, y, z, time, B0, prob_params);
              Bt[0] += B0.x; Bt[1] += B0.y; Bt[2] += B0.z;
            }
            const Real rw = lsp_arrays[box_no](i, j, k, 0);
            const Real cw = std::sqrt((lsp_arrays[box_no](i, j, k, 1) + Bt[0] * Bt[0] + Bt[1] * Bt[1] + Bt[2] * Bt[2]) / rw);
            if (is_charged) a2 += ge_pe_arrays[box_no](i, j, k) / plasma_arrays[box_no](i, j, k, 0);
            c_wave = amrex::max(std::sqrt(a2), cw);
          } else if (is_charged) {
            Real B2_tot = mag.B2();
            if (enable_bg_field) {
              Real x, y, z;
              mt.center(i, j, k, x, y, z);
              Vector3 B0{0.0, 0.0, 0.0};
              ProblemBackgroundField(x, y, z, time, B0, prob_params);
              Real Bx_tot = mag.Bx + B0.x;
              Real By_tot = mag.By + B0.y;
              Real Bz_tot = mag.Bz + B0.z;
              B2_tot = Bx_tot * Bx_tot + By_tot * By_tot + Bz_tot * Bz_tot;
            }
            Real rho_p = plasma_arrays[box_no](i, j, k, 0);
            // ion-acoustic speed: the electron pressure adds gamma_e p_e / rho_b to the sound speed of the plasma
            a2 += ge_pe_arrays[box_no](i, j, k) / rho_p;
            Real vA2 = B2_tot / rho_p;
            c_wave = std::sqrt(a2 + vA2);
          } else {
            c_wave = std::sqrt(a2);
          }
          return vmag + c_wave;
        });
    local_max = amrex::max(local_max, sp_max);
  }

  // Global reduction across all MPI ranks
  amrex::ParallelDescriptor::ReduceRealMax(local_max);
  return local_max;
}

/// Species constants of ionNeutralCell from the registry
IonNeutralConsts AmrMultifluidSolver::ionNeutralConsts() const {
  IonNeutralConsts c;
  c.num_sp = m_state.registry().numSpecies();
  c.collisions = m_physics_config.enable_collisional_coupling;
  for (int s = 0; s < c.num_sp; ++s) {
    const auto &sp = m_state.registry().getSpecies(s);
    c.gam[s] = sp.eos ? sp.eos->gamma() : (5.0 / 3.0);
    c.mass[s] = sp.mass;
    c.tp[s] = sp.thermal_particles;
    c.qm[s] = sp.is_charged ? sp.q_over_m : Real(0.0);
    c.chg[s] = sp.is_charged ? 1 : 0;
  }
  return c;
}

/**
 * @brief Speeds of the Lorentz split on level lev (valid cells; zero without the split):
 *  0  rho = sum_s rho_s (all species): the inertia of the field waves of the fluid step, whose Lorentz force acts by mass;
 *  1  sum_s gamma_s p_s + gamma_e p_e: with rho, the sound speed of the coupled gas in the fast speed;
 *  2  c_amb, the speed that bounds the time step through the ion-neutral drift (zero without neutrals or ions).
 *
 * The stiff step gives the ions the remainder (rho_n / rho) J x B (sum over the ions of f_s - w_s), which the friction
 * K (u_n - u_i) balances: terminal drift u_+ - u_m = (rho_n / rho)^2 J x B / K (u_m the mass-weighted velocity), reached at the
 * rate nu_d = K (1 / rho_i + 1 / rho_n). The field carried by u_+ then diffuses with eta = B^2 (rho_n / rho)^2 / K (ambipolar
 * diffusion). Let C = CFL dx (the time step is dt = C / c) and a = 2 d eta / dx (explicit diffusion: dt <= dx^2 / (2 d eta)).
 *  - Without super time stepping the drift enters the induction explicitly: dt <= C / a, i.e. c_amb = a. Where the collisions
 *    cannot lock the ions within a grid wave crossing, the ions follow their own field waves instead: c_amb is at most the fast
 *    speed of the ions alone, c_i = sqrt((gamma_i p_i + gamma_e p_e + B^2) / rho_i), which is also its value without collisions.
 *  - With super time stepping (tulip.ambipolar_sts) the induction keeps only the fraction 1 - chi = (1 + 2 x) / (1 + x)^2,
 *    x = nu_d dt, of the drift (ambipolarStsFraction), whose diffusivity eta (1 - chi) is stable if a dt (1 + 2 x) / (1 + x)^2 <= C.
 *    The left side grows monotonically with dt towards 2 a / nu_d: no limit at all where 2 a <= nu_d C (eta / nu_d <=
 *    CFL dx^2 / (4 d)); else the bound is the positive root of (2 a nu_d - C nu_d^2) dt^2 + (a - 2 C nu_d) dt - C = 0, i.e. the
 *    speed C / dt = (a - 2 C nu_d + sqrt((a - 2 C nu_d)^2 + 4 C (2 a nu_d - C nu_d^2))) / 2 (= a without collisions). The cell is
 *    stable with either this step or the ion wave step C / c_i, so c_amb = min(c_i, that speed).
 * Momentum exchange by reactions (charge exchange) is not counted in K: c_amb is an upper bound (safe).
 */
amrex::MultiFab AmrMultifluidSolver::lorentzSplitSpeeds(int lev) const {
  const auto &mag_mf = m_state.magneticField(lev);
  amrex::MultiFab out(mag_mf.boxArray(), mag_mf.DistributionMap(), 3, 0);
  out.setVal(0.0);
  if (!m_lorentz_split) return out;
  const int num_sp = m_state.registry().numSpecies();
  const IonNeutralConsts inc = ionNeutralConsts();
  const Real dsel = dualSelect();
  const bool sts = m_ambipolar_sts;
  const bool enable_bg_field = m_physics_config.enable_background_field;
  const ProblemParams prob_params = m_prob_params;
  const auto prob_lo = geom[lev].ProbLoArray();
  const CellMetric mt = cellMetric(lev);
  const auto dx = geom[lev].CellSizeArray();
  Real min_dx = dx[0];
  for (int d = 1; d < AMREX_SPACEDIM; ++d) min_dx = std::min(min_dx, dx[d]);
  const Real C0 = m_cfl * min_dx, cfl = m_cfl;
  const bool shell = mt.on;
  const Real time = m_cum_time;
  const amrex::MultiFab ge_pe_mf = electronAcousticTerm(lev);
  for (amrex::MFIter mfi(out); mfi.isValid(); ++mfi) {
    auto o = out.array(mfi);
    auto mg = mag_mf.const_array(mfi);
    auto gpe = ge_pe_mf.const_array(mfi);
    SpeciesConsArrays cons{};
    for (int s = 0; s < num_sp; ++s) cons[s] = m_state.speciesConserved(lev, s).const_array(mfi);
    amrex::ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) {
      const IonNeutralCell cell = ionNeutralCell(cons, i, j, k, inc, prob_params, dsel);
      o(i, j, k, 0) = cell.rho;
      o(i, j, k, 1) = cell.gp_all + gpe(i, j, k);
      if (!(cell.rho_i > 0.0) || !(cell.rho_n > 0.0)) return;
      Real B[3] = {mg(i, j, k, BX_INDEX), mg(i, j, k, BY_INDEX), mg(i, j, k, BZ_INDEX)};
      if (enable_bg_field) {
        Real x, y, z;
        mt.center(i, j, k, x, y, z);
        Vector3 B0{0.0, 0.0, 0.0};
        ProblemBackgroundField(x, y, z, time, B0, prob_params);
        B[0] += B0.x; B[1] += B0.y; B[2] += B0.z;
      }
      const Real B2 = B[0] * B[0] + B[1] * B[1] + B[2] * B[2];
      const Real c_ion = std::sqrt((cell.gp_i + gpe(i, j, k) + B2) / cell.rho_i);
      Real c_amb = c_ion;
      if (cell.K > 0.0) {
        const Real fn = cell.rho_n / cell.rho;
        Real a, C;
        if (shell) {   // the time step is C / c, C = CFL h with h = width(); the diffusive limit h_min^2 / (2 d eta) uses the smallest extent
          const Real h = mt.width(i, j, k), hm = mt.minWidth(i, j, k);
          a = Real(2 * AMREX_SPACEDIM) * B2 * fn * fn / cell.K * h / (hm * hm);
          C = cfl * h;
        } else {
          a = Real(2 * AMREX_SPACEDIM) * B2 * fn * fn / (cell.K * min_dx);
          C = C0;
        }
        if (sts) {
          const Real nu = cell.nuDrift();
          if (2.0 * a <= nu * C) {
            c_amb = 0.0;
          } else {
            const Real bq = a - 2.0 * C * nu;
            const Real aq = 2.0 * a * nu - C * nu * nu;
            c_amb = amrex::min(c_ion, 0.5 * (bq + std::sqrt(bq * bq + 4.0 * C * aq)));
          }
        } else {
          c_amb = amrex::min(c_ion, a);
        }
      }
      o(i, j, k, 2) = c_amb;
    });
  }
  return out;
}

// =============================================================================
// Ambipolar super time stepping (tulip.ambipolar_sts)
// =============================================================================

/**
 * @brief d_t B1 = curl(w x B) = -div(w B - B w) of the ambipolar drift w = a J x B (a = chi (rho_n / rho)^2 / K per cell, `acoef`,
 * J = curl B1, B = B0 + B1) for the current field of level lev, whose ghost cells must be filled. Face-flux form with a compact
 * stencil: on the face normal to d between the cells L and R, B and a are the means of L and R, d_d B1 is the difference R - L,
 * and the tangential derivatives are the means of the central differences in L and R. The flux of component c along d is
 * w_d B_c - B_d w_c (antisymmetric: zero for c = d). A face next to an immersed-body cell (acoef < 0) carries no flux, and the
 * rate is zero in immersed-body cells.
 */
void AmrMultifluidSolver::ambipolarRate(int lev, Real time, const amrex::MultiFab &acoef, amrex::MultiFab &rate) {
  const auto dx = geom[lev].CellSizeArray();
  const auto prob_lo = geom[lev].ProbLoArray();
  const CellMetric mt = cellMetric(lev);
  const bool bg = m_physics_config.enable_background_field;
  const ProblemParams prm = m_prob_params;
  const auto &mag = m_state.magneticField(lev);
  rate.setVal(0.0);
  if (mt.on) {
    ambipolarRateShell(time, acoef, rate);
    return;
  }
  for (amrex::MFIter mfi(rate); mfi.isValid(); ++mfi) {
    const amrex::Box &vbx = mfi.validbox();
    auto mg = mag.const_array(mfi);
    auto ac = acoef.const_array(mfi);
    auto r = rate.array(mfi);
    for (int d = 0; d < AMREX_SPACEDIM; ++d) {
      const amrex::Box fbx = amrex::surroundingNodes(vbx, d);
      amrex::FArrayBox F(fbx, 3);
      amrex::Elixir eli = F.elixir();
      auto f = F.array();
      amrex::ParallelFor(fbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
        const int di = (d == 0), dj = (d == 1), dk = (d == 2);
        const int iL = i - di, jL = j - dj, kL = k - dk;
        const Real aL = ac(iL, jL, kL), aR = ac(i, j, k);
        const Real af = (aL < 0.0 || aR < 0.0) ? Real(0.0) : 0.5 * (aL + aR);
        if (!(af > 0.0)) {
          f(i, j, k, 0) = 0.0; f(i, j, k, 1) = 0.0; f(i, j, k, 2) = 0.0;
          return;
        }
        Real G[3][3] = {{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}};   // G[e][c] = d_e B1_c on the face
        for (int c = 0; c < 3; ++c) G[d][c] = (mg(i, j, k, BX_INDEX + c) - mg(iL, jL, kL, BX_INDEX + c)) / dx[d];
        for (int e = 0; e < AMREX_SPACEDIM; ++e) {
          if (e == d) continue;
          const int ei = (e == 0), ej = (e == 1), ek = (e == 2);
          for (int c = 0; c < 3; ++c) {
            G[e][c] = 0.25 * ((mg(i + ei, j + ej, k + ek, BX_INDEX + c) - mg(i - ei, j - ej, k - ek, BX_INDEX + c)) +
                              (mg(iL + ei, jL + ej, kL + ek, BX_INDEX + c) - mg(iL - ei, jL - ej, kL - ek, BX_INDEX + c))) / dx[e];
          }
        }
        const Real J[3] = {G[1][2] - G[2][1], G[2][0] - G[0][2], G[0][1] - G[1][0]};
        Real B[3];
        for (int c = 0; c < 3; ++c) B[c] = 0.5 * (mg(i, j, k, BX_INDEX + c) + mg(iL, jL, kL, BX_INDEX + c));
        if (bg) {
          const Real xf = prob_lo[0] + (i + ((d == 0) ? 0.0 : 0.5)) * dx[0];
          const Real yf = cellCoord(prob_lo, dx, 1, j, (d == 1) ? 0.0 : 0.5);
          const Real zf = (AMREX_SPACEDIM == 3) ? (prob_lo[2] + (k + ((d == 2) ? 0.0 : 0.5)) * dx[2]) : 0.0;
          Vector3 B0{0.0, 0.0, 0.0};
          ProblemBackgroundField(xf, yf, zf, time, B0, prm);
          B[0] += B0.x; B[1] += B0.y; B[2] += B0.z;
        }
        const Real w[3] = {af * (J[1] * B[2] - J[2] * B[1]), af * (J[2] * B[0] - J[0] * B[2]), af * (J[0] * B[1] - J[1] * B[0])};
        for (int c = 0; c < 3; ++c) f(i, j, k, c) = w[d] * B[c] - B[d] * w[c];
      });
      amrex::ParallelFor(vbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
        if (ac(i, j, k) < 0.0) return;
        const int di = (d == 0), dj = (d == 1), dk = (d == 2);
        for (int c = 0; c < 3; ++c) r(i, j, k, c) -= (f(i + di, j + dj, k + dk, c) - f(i, j, k, c)) / dx[d];
      });
    }
  }
}

/**
 * @brief RKL2 super time step (Meyer, Balsara & Aslam 2014, J. Comput. Phys. 257, 594, Eqs. 16-17 and 20) of the ambipolar
 * induction d_t B1 = curl(chi w_A x B), w_A = (rho_n / rho)^2 J x B / K, on level lev over dt_sub, starting at `time`.
 * chi = (x / (1 + x))^2, x = nu_d dt_level (ambipolarStsFraction), is the fraction of the drift that the fluid step left out of its induction velocity
 * (computeFaceFluxes). The species are not changed (their drift and its friction heating are those of the stiff step); the
 * coefficient a = chi (rho_n / rho)^2 / K is frozen over the super step. Stages: the smallest s >= 2 with
 * dt_sub <= dt_expl (s^2 + s - 2) / 4, dt_expl = min(dx)^2 / (2 d max(a B^2)) the forward-Euler limit of the diffusion.
 */
void AmrMultifluidSolver::applyAmbipolarSTS(int lev, Real time, Real dt_sub, Real dt_level) {
  if (!m_ambipolar_sts || !(dt_sub > 0.0)) return;
  fillGhostCells(lev, time);
  auto &mag = m_state.magneticField(lev);
  const auto &ba = mag.boxArray();
  const auto &dm = mag.DistributionMap();
  const int num_sp = m_state.registry().numSpecies();
  const IonNeutralConsts inc = ionNeutralConsts();
  const Real dsel = dualSelect();
  const ProblemParams prm = m_prob_params;
  const auto dx = geom[lev].CellSizeArray();
  const auto prob_lo = geom[lev].ProbLoArray();
  const CellMetric mt = cellMetric(lev);
  const bool bg = m_physics_config.enable_background_field;
  const bool check_obs = hasExcludedCells();
  const bool has_flags = (lev < static_cast<int>(m_cell_flags.size()) && m_cell_flags[lev].nComp() > 0 &&
                          m_cell_flags[lev].boxArray() == ba && m_cell_flags[lev].DistributionMap() == dm);

  // coefficient a of the cells and their first ghost layer (negative in immersed-body cells)
  amrex::MultiFab acoef(ba, dm, 1, 1);
  for (amrex::MFIter mfi(acoef); mfi.isValid(); ++mfi) {
    auto ac = acoef.array(mfi);
    auto fl = has_flags ? m_cell_flags[lev].const_array(mfi) : amrex::Array4<const int>{};
    const amrex::Box vbx = mfi.validbox();
    SpeciesConsArrays cons{};
    for (int s = 0; s < num_sp; ++s) cons[s] = m_state.speciesConserved(lev, s).const_array(mfi);
    amrex::ParallelFor(amrex::grow(vbx, 1), [=] AMREX_GPU_DEVICE(int i, int j, int k) {
      if (has_flags && vbx.contains(amrex::IntVect(AMREX_D_DECL(i, j, k))) && (fl(i, j, k) & CellFlags::InternalBoundary)) {
        ac(i, j, k) = -1.0;
        return;
      }
      if (check_obs) {
        Real x, y, z;
        mt.center(i, j, k, x, y, z);
        ObstacleState obs;
        if (excludedCell(mt, x, y, z, time, 0, obs, prm)) {
          ac(i, j, k) = -1.0;
          return;
        }
      }
      const IonNeutralCell cell = ionNeutralCell(cons, i, j, k, inc, prm, dsel);
      Real a = 0.0;
      if (cell.K > 0.0 && cell.rho_i > 0.0 && cell.rho_n > 0.0) {
        const Real fn = cell.rho_n / cell.rho;
        a = ambipolarStsFraction(cell.nuDrift(), dt_level) * fn * fn / cell.K;
      }
      ac(i, j, k) = a;
    });
  }
  // largest diffusivity a B^2 of the valid cells (shell: divided by the square of the smallest extent of the cell)
  const bool shell = mt.on;
  auto const &ac_arrs = acoef.const_arrays();
  auto const &mg_arrs = mag.const_arrays();
  Real eta_max = amrex::ParReduce(amrex::TypeList<amrex::ReduceOpMax>{}, amrex::TypeList<Real>{}, acoef, amrex::IntVect(0),
                                  [=] AMREX_GPU_DEVICE(int b, int i, int j, int k) noexcept -> Real {
                                    const Real a = ac_arrs[b](i, j, k);
                                    if (!(a > 0.0)) return 0.0;
                                    Real B[3] = {mg_arrs[b](i, j, k, BX_INDEX), mg_arrs[b](i, j, k, BY_INDEX),
                                                 mg_arrs[b](i, j, k, BZ_INDEX)};
                                    if (bg) {
                                      Real x, y, z;
                                      mt.center(i, j, k, x, y, z);
                                      Vector3 B0{0.0, 0.0, 0.0};
                                      ProblemBackgroundField(x, y, z, time, B0, prm);
                                      B[0] += B0.x; B[1] += B0.y; B[2] += B0.z;
                                    }
                                    const Real eta = a * (B[0] * B[0] + B[1] * B[1] + B[2] * B[2]);
                                    if (!shell) return eta;
                                    const Real h = mt.minWidth(i, j, k);
                                    return eta / (h * h);
                                  });
  amrex::ParallelDescriptor::ReduceRealMax(eta_max);
  if (!(eta_max > 0.0)) return;
  Real min_dx = dx[0];
  for (int d = 1; d < AMREX_SPACEDIM; ++d) min_dx = std::min(min_dx, dx[d]);
  if (shell) min_dx = 1.0;
  const Real dt_expl = min_dx * min_dx / (2.0 * AMREX_SPACEDIM * eta_max);
  int s = static_cast<int>(std::ceil(0.5 * (std::sqrt(9.0 + 16.0 * dt_sub / dt_expl) - 1.0)));
  s = std::max(s, 2);
  m_sts_stages_max = std::max(m_sts_stages_max, s);

  // RKL2 coefficients: b_0 = b_1 = b_2 = 1/3, b_j = (j^2 + j - 2) / (2 j (j + 1)), a_j = 1 - b_j, w_1 = 4 / (s^2 + s - 2)
  auto bj = [](int j) -> Real { return (j <= 2) ? Real(1.0 / 3.0) : Real(j * j + j - 2) / Real(2 * j * (j + 1)); };
  const Real w1 = 4.0 / Real(s * s + s - 2);
  const int nc = 3;
  amrex::MultiFab Y0(ba, dm, nc, 0), Ym1(ba, dm, nc, 0), Ym2(ba, dm, nc, 0), Yj(ba, dm, nc, 0);
  amrex::MultiFab M0(ba, dm, nc, 0), M(ba, dm, nc, 0);
  amrex::MultiFab::Copy(Y0, mag, BX_INDEX, 0, nc, 0);
  ambipolarRate(lev, time, acoef, M0);
  // stage 1: Y_1 = Y_0 + mu~_1 dt M(Y_0), mu~_1 = b_1 w_1
  amrex::MultiFab::Copy(Ym2, Y0, 0, 0, nc, 0);
  amrex::MultiFab::LinComb(Ym1, 1.0, Y0, 0, bj(1) * w1 * dt_sub, M0, 0, 0, nc, 0);
  for (int j = 2; j <= s; ++j) {
    const Real mu = Real(2 * j - 1) / Real(j) * bj(j) / bj(j - 1);
    const Real nu = -Real(j - 1) / Real(j) * bj(j) / bj(j - 2);
    const Real mut = mu * w1;
    const Real gat = -(1.0 - bj(j - 1)) * mut;
    amrex::MultiFab::Copy(mag, Ym1, 0, BX_INDEX, nc, 0);
    fillGhostCells(lev, time);
    ambipolarRate(lev, time, acoef, M);
    // Y_j = mu Y_{j-1} + nu Y_{j-2} + (1 - mu - nu) Y_0 + mu~ dt M(Y_{j-1}) + gamma~ dt M(Y_0)
    amrex::MultiFab::LinComb(Yj, mu, Ym1, 0, nu, Ym2, 0, 0, nc, 0);
    amrex::MultiFab::Saxpy(Yj, 1.0 - mu - nu, Y0, 0, 0, nc, 0);
    amrex::MultiFab::Saxpy(Yj, mut * dt_sub, M, 0, 0, nc, 0);
    amrex::MultiFab::Saxpy(Yj, gat * dt_sub, M0, 0, 0, nc, 0);
    std::swap(Ym2, Ym1);
    std::swap(Ym1, Yj);
  }
  amrex::MultiFab::Copy(mag, Ym1, 0, BX_INDEX, nc, 0);
  mag.FillBoundary(geom[lev].periodicity());
  applyInternalBoundary(lev, time);
}

/**
 * @brief Sets the Dedner speed c_h = max over all levels of max(|u| + c_f) (0 without an evolved field). Called before the
 * time step is chosen, so the GLM waves obey the same CFL condition as the physical waves; c_h is then held fixed for the
 * whole (coarse) step. Divergence cleaning is not optional: it is active whenever a charged species carries the field.
 */
void AmrMultifluidSolver::computeGLMSpeed() {
  Real max_c = 0.0;
  if (glmActive()) {
    for (int lev = 0; lev <= finest_level; ++lev) max_c = std::max(max_c, computeMaxSignalSpeed(lev));
  }
  // tulip.glm_energy = conserved: the cleaning energy psi^2 / (2 c_h^2) must not change with c_h; psi is rescaled by
  // c_h,new / c_h,old, i.e. psi / c_h is kept (the variable of Tricco, Price & Bate 2016). The first step of a run (or of a
  // restart) has no previous c_h and keeps psi.
  if (m_glm_energy_conserved && m_ch_speed_prev > 0.0 && max_c > 0.0 && max_c != m_ch_speed_prev) {
    const Real ratio = max_c / m_ch_speed_prev;
    for (int lev = 0; lev <= finest_level; ++lev) m_state.magneticField(lev).mult(ratio, PSI_INDEX, 1, m_state.magneticField(lev).nGrow());
  }
  m_ch_speed = max_c;
  m_ch_speed_prev = max_c;
}

/**
 * @brief Applies exact analytical 2nd-order Strang split parabolic damping for Dedner GLM scalar psi:
 * d(psi)/dt = - (c_h^2 / c_p^2) * psi = - (alpha * c_h / h) * psi
 * Solution over sub-step dt_sub: psi(t + dt_sub) = psi(t) * exp(- (alpha * c_h / h) * dt_sub)
 * tulip.glm_energy = conserved: the cleaning energy removed, (1 - damp^2) psi^2 / (2 c_h^2) >= 0, is returned to the charged
 * species and the evolved electrons as heat with equal temperature increments (the rule of applyEnergyCorrection), so the
 * total energy including the cleaning energy is conserved; a cell without charged species keeps nothing (no field there).
 */
void AmrMultifluidSolver::applyGLMStrangSource(int lev, Real time, Real dt_sub) {
  if (!glmActive())
    return;
  const auto dx = geom[lev].CellSizeArray();
  Real h = dx[0];
  for (int d = 1; d < AMREX_SPACEDIM; ++d) {
    h = amrex::min(h, dx[d]);
  }
  // Parabolic decay rate lambda = alpha * c_h / h
  Real lambda = m_glm_alpha * (m_ch_speed / h);
  Real damp = std::exp(-lambda * dt_sub);

  bool has_flags =
      (lev < static_cast<int>(m_cell_flags.size()) && m_cell_flags[lev].nComp() > 0 &&
       m_cell_flags[lev].boxArray() == m_state.magneticField(lev).boxArray() &&
       m_cell_flags[lev].DistributionMap() == m_state.magneticField(lev).DistributionMap());
  auto const &flag_arrays =
      has_flags ? m_cell_flags[lev].const_arrays() : amrex::MultiArray4<const int>{};
  bool check_obs = hasExcludedCells();
  const auto prob_lo = geom[lev].ProbLoArray();
  const CellMetric mt = cellMetric(lev);
  ProblemParams prob = m_prob_params;
  // conserved cleaning energy: heat to the charged species and electrons by heat capacity
  const bool heat = m_glm_energy_conserved && (m_ch_speed > 0.0);
  const Real inv_2ch2 = heat ? 0.5 / (m_ch_speed * m_ch_speed) : Real(0.0);
  const int num_sp = m_state.registry().numSpecies();
  amrex::GpuArray<Real, kMaxSpecies> sp_cap{}, qm{};
  for (int s = 0; s < num_sp; ++s) {
    const auto &sp = m_state.registry().getSpecies(s);
    sp_cap[s] = sp.is_charged ? (sp.thermal_particles / (sp.mass * (sp.eos->gamma() - 1.0))) : 0.0;
    qm[s] = sp.q_over_m;
  }
  const bool has_ee = heat && m_electrons_evolved;
  const Real gamma_e = m_gamma_e;
  const bool shell = mt.on;
  const Real damp0 = damp, ach_dt = m_glm_alpha * m_ch_speed * dt_sub;

  auto &mag_mf = m_state.magneticField(lev);
  for (amrex::MFIter mfi(mag_mf); mfi.isValid(); ++mfi) {
    const auto &box = mfi.validbox();
    auto mag_arr = mag_mf.array(mfi);
    auto flag_arr = has_flags ? m_cell_flags[lev].const_array(mfi)
                              : amrex::Array4<const int>{};
    SpeciesRhsArrays cons{};
    if (heat) {
      for (int s = 0; s < num_sp; ++s) cons[s] = m_state.speciesConserved(lev, s).array(mfi);
    }
    auto ee_arr = has_ee ? m_state.electronEntropy(lev).array(mfi) : amrex::Array4<Real>{};
    amrex::ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
      if (has_flags && (flag_arr(i, j, k) & CellFlags::InternalBoundary)) {
        return;
      }
      if (check_obs) {
        Real x, y, z;
        mt.center(i, j, k, x, y, z);
        ObstacleState obs;
        if (excludedCell(mt, x, y, z, time, 0, obs, prob)) {
          return;
        }
      }
      const Real psi0 = mag_arr(i, j, k, PSI_INDEX);
      const Real damp = shell ? std::exp(-ach_dt / mt.minWidth(i, j, k)) : damp0;
      mag_arr(i, j, k, PSI_INDEX) *= damp;
      if (heat) {
        const Real q = (1.0 - damp * damp) * psi0 * psi0 * inv_2ch2;   // >= 0
        if (!(q > 0.0)) return;
        Real wsum = 0.0, n_e = 0.0;
        for (int s = 0; s < num_sp; ++s) {
          const Real rho = cons[s](i, j, k, D_INDEX);
          if (rho > 0.0) {
            wsum += sp_cap[s] * rho;
            if (qm[s] > 0.0) n_e += qm[s] * rho;
          }
        }
        Real w_e = 0.0, e_e = 0.0;
        if (has_ee && n_e > 0.0) {
          e_e = electronEnergyFromEntropy(ee_arr(i, j, k, 0), n_e, gamma_e);
          w_e = n_e / (gamma_e - 1.0);
          wsum += w_e;
        }
        if (!(wsum > 0.0)) return;
        for (int s = 0; s < num_sp; ++s) {
          const Real rho = cons[s](i, j, k, D_INDEX);
          if (rho > 0.0 && sp_cap[s] > 0.0) {
            cons[s](i, j, k, ENG_INDEX) += q * sp_cap[s] * rho / wsum;
            cons[s](i, j, k, DUAL_INDEX) += q * sp_cap[s] * rho / wsum;   // heat: also the internal energy of the dual energy
          }
        }
        if (w_e > 0.0) ee_arr(i, j, k, 0) = electronEntropyFromEnergy(e_e + q * w_e / wsum, n_e, gamma_e);
      }
    });
  }
}

/**
 * @brief Computes the global hyperbolic CFL time step across all active AMR levels.
 * @return Minimum stable dt = min_lev(dt_lev).
 */
Real AmrMultifluidSolver::computeTimeStep() {
  Real dt = std::numeric_limits<Real>::max();
  // Restrict global timestep by the most constrained active AMR level
  for (int lev = 0; lev <= finest_level; ++lev) {
    dt = std::min(dt, computeTimeStep(lev));
  }
  return dt;
}

/**
 * @brief Computes the hyperbolic CFL time step for a specific AMR level:
 * dt = CFL * min(dx) / max_wave_speed.
 * Evaluates fast magnetosonic speeds for charged species and sound speed for neutrals.
 */
Real AmrMultifluidSolver::computeTimeStep(int lev) {
  const Real dsel = dualSelect();   // dual energy: pressures from the advanced internal energy where E - rho u^2 / 2 is round-off
  const auto dx = geom[lev].CellSizeArray();
  Real min_dx = dx[0];
#if (AMREX_SPACEDIM >= 2)
  min_dx = std::min(min_dx, dx[1]);
#endif
#if (AMREX_SPACEDIM == 3)
  min_dx = std::min(min_dx, dx[2]);
#endif

  Real dt = std::numeric_limits<Real>::max();
  int num_sp = m_state.registry().numSpecies();
  auto const &mag_mf = m_state.magneticField(lev);

  // Pre-accumulate total plasma density rho_plasma across all charged species
  // (Eq. 127, ch04) to evaluate the shared Alfven speed v_A^2 = B^2 / rho_plasma
  amrex::MultiFab rho_plasma_mf(mag_mf.boxArray(), mag_mf.DistributionMap(), 1,
                                0);
  rho_plasma_mf.setVal(0.0);
  for (int s = 0; s < num_sp; ++s) {
    if (m_state.registry().getSpecies(s).is_charged) {
      amrex::MultiFab::Add(rho_plasma_mf, m_state.speciesConserved(lev, s),
                           D_INDEX, 0, 1, 0);
    }
  }

  const auto prob_lo = geom[lev].ProbLoArray();
  const CellMetric mt = cellMetric(lev);
  bool enable_bg_field = m_physics_config.enable_background_field;
  const ProblemParams prob_params = m_prob_params;
  Real time = m_cum_time;

  bool has_flags =
      (lev < static_cast<int>(m_cell_flags.size()) && m_cell_flags[lev].nComp() > 0 &&
       m_cell_flags[lev].boxArray() == mag_mf.boxArray() &&
       m_cell_flags[lev].DistributionMap() == mag_mf.DistributionMap());
  auto const &flag_arrays =
      has_flags ? m_cell_flags[lev].const_arrays() : amrex::MultiArray4<const int>{};
  bool check_obs = hasExcludedCells();
  // shell: every cell has its own width, the reduction is over speed / width, cleaning wave included
  const bool shell = mt.on;
  const Real ch_shell = (shell && glmActive()) ? m_ch_speed : Real(0.0);
  if (shell) min_dx = 1.0;

  Real max_wave_speed = 0.0;
  // Electron contribution gamma_e p_e of the ion-acoustic speed (zero without evolved electrons)
  const amrex::MultiFab ge_pe_mf = electronAcousticTerm(lev);
  // Lorentz split: fast speed of the coupled gas for every species, and the ambipolar drift speed c_amb (lorentzSplitSpeeds)
  const bool lsplit = m_lorentz_split;
  const amrex::MultiFab lsp_mf = lorentzSplitSpeeds(lev);

  // Scan wave characteristics across each fluid species
  for (int s = 0; s < num_sp; ++s) {
    auto const &cons_mf = m_state.speciesConserved(lev, s);
    const auto &sp = m_state.registry().getSpecies(s);

    auto const &cons_arrays = cons_mf.const_arrays();
    auto const &mag_arrays = mag_mf.const_arrays();
    auto const &plasma_arrays = rho_plasma_mf.const_arrays();
    auto const &ge_pe_arrays = ge_pe_mf.const_arrays();
    auto const &lsp_arrays = lsp_mf.const_arrays();
    Real gamma_s = sp.eos->gamma();
    bool is_charged = sp.is_charged;

    // Parallel reduction over cells on level lev: compute maximum signal speed max(|u| + c_f)
    auto reduce_res = amrex::ParReduce(
        amrex::TypeList<amrex::ReduceOpMax>{},
        amrex::TypeList<Real>{}, cons_mf, amrex::IntVect(0),
        [=] AMREX_GPU_DEVICE(int box_no, int i, int j,
                             int k) noexcept -> Real {
          // Internal obstacle cells are non-propagating and do not constrain hyperbolic timestep
          if (has_flags && (flag_arrays[box_no](i, j, k) & CellFlags::InternalBoundary)) {
            return 0.0;
          }
          if (check_obs) {
            Real x, y, z;
            mt.center(i, j, k, x, y, z);
            ObstacleState obs;
            if (excludedCell(mt, x, y, z, time, s, obs, prob_params)) {
              return 0.0;
            }
          }

          auto const &cons_arr = cons_arrays[box_no];
          auto const &mag_arr = mag_arrays[box_no];
          auto const &plasma_arr = plasma_arrays[box_no];

          SpeciesConservedState cons = consAt(cons_arr, i, j, k, dsel);
          MagneticState mag{
              mag_arr(i, j, k, BX_INDEX), mag_arr(i, j, k, BY_INDEX),
              mag_arr(i, j, k, BZ_INDEX), mag_arr(i, j, k, PSI_INDEX)};

          // A non-finite state (the solution has blown up) is returned as an infinite signal speed: the maximum
          // keeps an infinity but drops a NaN, and the pressure repair would turn a NaN energy into the floor
          constexpr Real inf = std::numeric_limits<Real>::infinity();
          if (!amrex::Math::isfinite(cons.rho) || !amrex::Math::isfinite(cons.mx) || !amrex::Math::isfinite(cons.my) ||
              !amrex::Math::isfinite(cons.mz) || !amrex::Math::isfinite(cons.energy) || !amrex::Math::isfinite(mag.Bx) ||
              !amrex::Math::isfinite(mag.By) || !amrex::Math::isfinite(mag.Bz) || !amrex::Math::isfinite(mag.psi)) {
            return inf;
          }

          // Vacuum cells do not limit signal speeds
          if (cons.rho <= 0.0) {
            return 0.0;
          }

          Real rho = cons.rho;

          // Primitive state of the species (hydrodynamic energy in the split formulation). The pressure is positive:
          // conservedToPrimitive repairs a non-positive value (Floors.H).
          const IdealGasEOS eos_s(gamma_s);
          const SpeciesPrimitiveState prim =
              MultifluidState::conservedToPrimitive(cons, eos_s);
          const Real vx = prim.vx, vy = prim.vy, vz = prim.vz;
          amrex::ignore_unused(vz);
          // Squared sound speed; charged species add the electron pressure of the plasma, giving the ion-acoustic
          // speed c_ia^2 = a_s^2 + gamma_e p_e / rho_b (p_e is carried by the whole plasma mass density rho_b)
          Real a2 = gamma_s * prim.pressure / rho;
          if (is_charged) {
            a2 += ge_pe_arrays[box_no](i, j, k) / plasma_arr(i, j, k, 0);
          }
          Real a = std::sqrt(a2);
          Real local_speed = 0.0;

          if (lsplit) {
            MagneticState mag_eval = mag;
            if (enable_bg_field) {
              Real xc, yc, zc;
              mt.center(i, j, k, xc, yc, zc);
              Vector3 B0{0.0, 0.0, 0.0};
              ProblemBackgroundField(xc, yc, zc, time, B0, prob_params);
              mag_eval.Bx += B0.x;
              mag_eval.By += B0.y;
              mag_eval.Bz += B0.z;
            }
            const Real rw = lsp_arrays[box_no](i, j, k, 0);
            const Real aw = std::sqrt(lsp_arrays[box_no](i, j, k, 1) / rw);
            const Real vA2 = mag_eval.B2() / rw;
            const Real cf_x = amrex::max(a, PlasmaRiemann::fastMagnetosonicSpeed(aw, vA2, mag_eval.Bx * mag_eval.Bx / rw));
            const Real cf_y = amrex::max(a, PlasmaRiemann::fastMagnetosonicSpeed(aw, vA2, mag_eval.By * mag_eval.By / rw));
            local_speed = std::max(std::abs(vx) + cf_x, std::abs(vy) + cf_y);
#if (AMREX_SPACEDIM == 3)
            const Real cf_z = amrex::max(a, PlasmaRiemann::fastMagnetosonicSpeed(aw, vA2, mag_eval.Bz * mag_eval.Bz / rw));
            local_speed = std::max(local_speed, std::abs(vz) + cf_z);
#endif
            local_speed = std::max(local_speed, lsp_arrays[box_no](i, j, k, 2));   // ambipolar drift (diffusive) limit
          } else if (is_charged) {
            MagneticState mag_eval = mag;
            if (enable_bg_field) {
              Real xc, yc, zc;
              mt.center(i, j, k, xc, yc, zc);
              Vector3 B0{0.0, 0.0, 0.0};
              ProblemBackgroundField(xc, yc, zc, time, B0, prob_params);
              mag_eval.Bx += B0.x;
              mag_eval.By += B0.y;
              mag_eval.Bz += B0.z;
            }
            // Alfven speed and directional fast magnetosonic speeds
            Real rho_p = plasma_arr(i, j, k, 0);
            Real vA2 = mag_eval.B2() / rho_p;
            Real vAn2_x = (mag_eval.Bx * mag_eval.Bx) / rho_p;
            Real vAn2_y = (mag_eval.By * mag_eval.By) / rho_p;
            Real cf_x = PlasmaRiemann::fastMagnetosonicSpeed(a, vA2, vAn2_x);
            Real cf_y = PlasmaRiemann::fastMagnetosonicSpeed(a, vA2, vAn2_y);
            local_speed = std::max(std::abs(vx) + cf_x, std::abs(vy) + cf_y);
#if (AMREX_SPACEDIM == 3)
            Real vAn2_z = (mag_eval.Bz * mag_eval.Bz) / rho_p;
            Real cf_z = PlasmaRiemann::fastMagnetosonicSpeed(a, vA2, vAn2_z);
            local_speed = std::max(local_speed, std::abs(vz) + cf_z);
#endif
          } else {
            // Neutral species: maximum acoustic signal speed |u| + a
            local_speed = std::max(std::abs(vx) + a, std::abs(vy) + a);
#if (AMREX_SPACEDIM == 3)
            local_speed = std::max(local_speed, std::abs(vz) + a);
#endif
          }

          // NaN from the derived quantities (plasma density, electron pressure, background field) as well
          if (shell) local_speed = std::max(local_speed, ch_shell) / mt.width(i, j, k);
          return amrex::Math::isfinite(local_speed) ? local_speed : inf;
        });

    max_wave_speed = std::max(max_wave_speed, reduce_res);
  }

  // Include the Dedner GLM cleaning wave speed (set by computeGLMSpeed before the step) to ensure hyperbolic CFL stability
  if (glmActive() && !shell) {
    max_wave_speed = std::max(max_wave_speed, m_ch_speed);
  }

  amrex::ParallelDescriptor::ReduceRealMax(max_wave_speed);

  // Stop rather than step on: with an infinite speed the step would be zero, and a NaN state would go unnoticed
  if (!std::isfinite(max_wave_speed)) {
    std::ostringstream msg;
    msg << "Tulip: the solution is no longer finite on level " << lev << " at t = " << std::scientific
        << std::setprecision(6) << m_cum_time << " (after step " << m_step_count
        << "): a conserved variable, the field or a signal speed is NaN or infinite. The run has become unstable; "
           "reduce tulip.cfl or check the initial and boundary conditions (tulip.warnings = 1 reports positivity "
           "repairs).";
    amrex::Abort(msg.str());
  }

  // A level without any signal (vacuum, or all fluids at rest with zero pressure and no field) has no CFL limit
  if (max_wave_speed > 0.0) dt = std::min(dt, m_cfl * min_dx / max_wave_speed);
  return dt;
}

/**
 * @brief Cells that the stiff (CVODE) integration skips on level lev: cells covered by the next finer level
 * (their values are replaced by the average-down) and immersed-body cells (reset by the internal boundary condition).
 */
amrex::iMultiFab AmrMultifluidSolver::buildStiffSkipMask(int lev) const {
  const auto &ba = m_state.magneticField(lev).boxArray();
  const auto &dm = m_state.magneticField(lev).DistributionMap();
  amrex::iMultiFab mask;
  if (lev < finest_level) {
    mask = amrex::makeFineMask(ba, dm, boxArray(lev + 1), refRatio(lev), 0, 1);
  } else {
    mask.define(ba, dm, 1, 0);
    mask.setVal(0);
  }
  if (lev < static_cast<int>(m_cell_flags.size()) && m_cell_flags[lev].size() > 0) {
    for (amrex::MFIter mfi(mask); mfi.isValid(); ++mfi) {
      auto m = mask.array(mfi);
      auto f = m_cell_flags[lev].const_array(mfi);
      amrex::ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) {
        if (static_cast<uint32_t>(f(i, j, k)) & CellFlags::InternalBoundary) m(i, j, k) = 1;
      });
    }
  }
#if (AMREX_SPACEDIM == 3)
  // spherical shell: the sources of the covered cells cut by the interface are needed (SolverShell.cpp, refreshGap); their state is reset
  if (!m_is_shell && m_coupling.r_interface > 0.0 && lev < static_cast<int>(m_coupling.gap.size()) && m_coupling.gap[lev].ba == ba &&
      m_coupling.gap[lev].dm == dm) {
    for (const auto &c : m_coupling.gap[lev].cells) if (c.w > 0.0) mask.array(c.box)(c.i, c.j, c.k) = 0;
  }
#endif
  return mask;
}

/// Spherical shell: the change of the content of the interface gaps by the stiff sources (sign 1 before, -1 after them)
void AmrMultifluidSolver::countStiffGap(int lev, Real sign) {
  if (m_is_shell || !(m_coupling.r_interface > 0.0)) return;
  const std::vector<Real> q = gapContent(lev);
  for (std::size_t c = 0; c < q.size(); ++c) m_coupling.entered[c] += sign * q[c];
}

/**
 * @brief One full time step (all levels, common dt):
 *
 *   Strang half step: stiff sources (CVODE, dt/2) then gyro coupling (backward Euler, dt/2)
 *   GLM damping dt/2
 *   SSP-RK2 for the hyperbolic system. Every stage:
 *       face fluxes on all levels -> refluxing -> divergences + sources -> stage update
 *       (split formulation: total-energy update and energy correction) -> floors
 *   GLM damping dt/2
 *   Strang half step: gyro coupling (dt/2) then stiff sources (CVODE, dt/2)
 */
void AmrMultifluidSolver::advanceStep(Real dt) {
  int num_sp = m_state.registry().numSpecies();
  m_step_cvode_stats.reset();
  m_sts_stages_max = 0;
  m_step_floors_triggered = 0;

  // Total energy sum_s E_s + B^2/2 is advanced conservatively next to the species energies
  const bool use_etot = (m_energy_correction != EnergyCorrection::Off);
  const bool use_shock = use_etot && (m_energy_correction == EnergyCorrection::Shocks);

  // Averages fine levels down onto the coarse levels (valid cells under fine grids)
  auto averageDownState = [&](Real t_floor) {
    for (int lev = finest_level; lev > 0; --lev) {
      for (int s = 0; s < num_sp; ++s) {
        amrex::average_down(m_state.speciesConserved(lev, s),
                            m_state.speciesConserved(lev - 1, s), geom[lev],
                            geom[lev - 1], 0, NUM_FLUID_VARS, refRatio(lev - 1));
      }
      amrex::average_down(m_state.magneticField(lev), m_state.magneticField(lev - 1),
                          geom[lev], geom[lev - 1], 0, 3, refRatio(lev - 1));
      if (m_electrons_evolved) {
        amrex::average_down(m_state.electronEntropy(lev), m_state.electronEntropy(lev - 1),
                            geom[lev], geom[lev - 1], 0, 1, refRatio(lev - 1));
      }
      applyInternalBoundary(lev - 1, t_floor);
      enforceLevelFloors(lev - 1, t_floor, 0, false);
    }
  };

  // -------------------------------------------------------------
  // Strang Splitting Sub-step 1: stiff sources (CVODE) and gyro coupling over dt / 2
  // -------------------------------------------------------------
  m_source_manager.prepareHierarchy(m_state, geom, finest_level, m_cum_time, 0.5 * dt);
  for (int lev = 0; lev <= finest_level; ++lev) {
    prepareAmbipolarStiff(lev, m_cum_time, 0.5 * dt, /*second_half=*/false);
    const amrex::iMultiFab skip = buildStiffSkipMask(lev);
    countStiffGap(lev, 1.0);
    m_source_manager.solveStiffSources(m_state, lev, 0.5 * dt, geom[lev],
                                       m_cum_time, &m_step_cvode_stats, &skip);
    countStiffGap(lev, -1.0);
    applyGyroCoupling(lev, m_cum_time + 0.5 * dt, 0.5 * dt);
    applyInternalBoundary(lev, m_cum_time + 0.5 * dt);
    enforceLevelFloors(lev, m_cum_time + 0.5 * dt, 0, false);
  }
  averageDownState(m_cum_time + 0.5 * dt);

  // Temporaries for the TVD-RK2 predictor/corrector stages
  amrex::Vector<amrex::Vector<amrex::MultiFab>> rhs_sp(finest_level + 1);
  amrex::Vector<amrex::Vector<amrex::MultiFab>> cons_star(finest_level + 1);
  amrex::Vector<amrex::Vector<amrex::MultiFab>> rhs_sp_star(finest_level + 1);
  amrex::Vector<amrex::MultiFab> rhs_mag(finest_level + 1);
  amrex::Vector<amrex::MultiFab> mag_star(finest_level + 1);
  amrex::Vector<amrex::MultiFab> rhs_mag_star(finest_level + 1);
  amrex::Vector<amrex::MultiFab> rhs_ee(finest_level + 1);
  amrex::Vector<amrex::MultiFab> ee_star(finest_level + 1);
  amrex::Vector<amrex::MultiFab> rhs_ee_star(finest_level + 1);
  amrex::Vector<amrex::MultiFab> etot_n(finest_level + 1), etot_star(finest_level + 1),
      etot_new(finest_level + 1), rhs_etot(finest_level + 1), rhs_etot_star(finest_level + 1);
  amrex::Vector<amrex::MultiFab> shock1(finest_level + 1), shock2(finest_level + 1);

  for (int lev = 0; lev <= finest_level; ++lev) {
    const auto &ba = m_state.magneticField(lev).boxArray();
    const auto &dm = m_state.magneticField(lev).DistributionMap();

    rhs_sp[lev].resize(num_sp);
    cons_star[lev].resize(num_sp);
    rhs_sp_star[lev].resize(num_sp);

    for (int s = 0; s < num_sp; ++s) {
      rhs_sp[lev][s].define(ba, dm, NUM_FLUID_VARS, 0);
      cons_star[lev][s].define(ba, dm, NUM_FLUID_VARS, 2);
      rhs_sp_star[lev][s].define(ba, dm, NUM_FLUID_VARS, 0);
    }
    rhs_mag[lev].define(ba, dm, NUM_MAG_VARS, 0);
    mag_star[lev].define(ba, dm, NUM_MAG_VARS, 2);
    rhs_mag_star[lev].define(ba, dm, NUM_MAG_VARS, 0);

    if (m_electrons_evolved) {
      rhs_ee[lev].define(ba, dm, 1, 0);
      ee_star[lev].define(ba, dm, 1, 2);
      rhs_ee_star[lev].define(ba, dm, 1, 0);
    }
    if (use_etot) {
      etot_n[lev].define(ba, dm, 1, 0);
      etot_star[lev].define(ba, dm, 1, 0);
      etot_new[lev].define(ba, dm, 1, 0);
      rhs_etot[lev].define(ba, dm, 1, 0);
      rhs_etot_star[lev].define(ba, dm, 1, 0);
    }
    if (use_shock) {
      shock1[lev].define(ba, dm, 1, 0);
      shock2[lev].define(ba, dm, 1, 0);
      shock1[lev].setVal(0.0);
      shock2[lev].setVal(0.0);
    }
  }

  // Absorbing layer, first half (nothing without a layer)
  if (m_absorbing_layer) {
    for (int lev = 0; lev <= finest_level; ++lev) applyAbsorbingLayer(lev, m_cum_time, 0.5 * dt);
    averageDownState(m_cum_time);
  }
  // Strang damping sub-step 1 of the GLM scalar: psi <- psi * exp(-lambda * dt / 2) (c_h was set before dt was chosen)
  for (int lev = 0; lev <= finest_level; ++lev) {
    applyGLMStrangSource(lev, m_cum_time, 0.5 * dt);
  }
  // Ambipolar super time stepping: first half (the fluid step of every level has the common step dt)
  m_level_dt.assign(finest_level + 1, dt);
  if (m_ambipolar_sts) {
    for (int lev = 0; lev <= finest_level; ++lev) applyAmbipolarSTS(lev, m_cum_time, 0.5 * dt, dt);
    averageDownState(m_cum_time);
  }

  // Save U^n before Stage 1
  amrex::Vector<amrex::Vector<amrex::MultiFab>> cons_n(finest_level + 1);
  amrex::Vector<amrex::MultiFab> mag_n(finest_level + 1);
  amrex::Vector<amrex::MultiFab> ee_n(finest_level + 1);

  for (int lev = 0; lev <= finest_level; ++lev) {
    const auto &ba = m_state.magneticField(lev).boxArray();
    const auto &dm = m_state.magneticField(lev).DistributionMap();

    cons_n[lev].resize(num_sp);
    for (int s = 0; s < num_sp; ++s) {
      cons_n[lev][s].define(ba, dm, NUM_FLUID_VARS, 0);
      amrex::MultiFab::Copy(cons_n[lev][s], m_state.speciesConserved(lev, s), 0,
                            0, NUM_FLUID_VARS, 0);
    }
    mag_n[lev].define(ba, dm, NUM_MAG_VARS, 0);
    amrex::MultiFab::Copy(mag_n[lev], m_state.magneticField(lev), 0, 0,
                          NUM_MAG_VARS, 0);
    if (m_electrons_evolved) {
      ee_n[lev].define(ba, dm, 1, 0);
      amrex::MultiFab::Copy(ee_n[lev], m_state.electronEntropy(lev), 0, 0, 1, 0);
    }
    if (use_etot) {
      std::vector<const amrex::MultiFab *> cptr(num_sp);
      for (int s = 0; s < num_sp; ++s) cptr[s] = &cons_n[lev][s];
      computeTotalEnergy(cptr, mag_n[lev], m_electrons_evolved ? &ee_n[lev] : nullptr, etot_n[lev]);
    }
  }

  // -------------------------------------------------------------
  // TVD-RK2 Stage 1 (Predictor step: U* = U^n + dt * RHS(U^n))
  // -------------------------------------------------------------
  for (int lev = 0; lev <= finest_level; ++lev) {
    fillGhostCells(lev, m_cum_time);
  }

  // Face fluxes on all levels, refluxing, divergences and sources at time t^n
  computeRHSHierarchy(m_cum_time, dt, rhs_sp, rhs_mag,
                      m_electrons_evolved ? &rhs_ee : nullptr,
                      use_etot ? &rhs_etot : nullptr, use_shock ? &shock1 : nullptr);

  // Predictor update into cons_star, mag_star, ee_star (m_state is not modified yet)
  for (int lev = 0; lev <= finest_level; ++lev) {
    for (int s = 0; s < num_sp; ++s) {
      amrex::MultiFab::LinComb(cons_star[lev][s], 1.0, cons_n[lev][s], 0, dt,
                               rhs_sp[lev][s], 0, 0, NUM_FLUID_VARS, 0);
    }
    amrex::MultiFab::LinComb(mag_star[lev], 1.0, mag_n[lev], 0, dt, rhs_mag[lev], 0, 0,
                             NUM_MAG_VARS, 0);
    mag_star[lev].FillBoundary(geom[lev].periodicity());

    if (m_electrons_evolved) {
      amrex::MultiFab::LinComb(ee_star[lev], 1.0, ee_n[lev], 0, dt, rhs_ee[lev], 0, 0, 1, 0);
    }

    // Total energy and conservative energy correction on the predicted state
    if (use_etot) {
      amrex::MultiFab::LinComb(etot_star[lev], 1.0, etot_n[lev], 0, dt, rhs_etot[lev], 0, 0, 1, 0);
      std::vector<amrex::MultiFab *> cptr(num_sp);
      for (int s = 0; s < num_sp; ++s) cptr[s] = &cons_star[lev][s];
      applyEnergyCorrection(cptr, mag_star[lev], m_electrons_evolved ? &ee_star[lev] : nullptr, etot_star[lev],
                            use_shock ? &shock1[lev] : nullptr);
    }

    {
      std::vector<amrex::MultiFab *> cptr(num_sp);
      for (int s = 0; s < num_sp; ++s) cptr[s] = &cons_star[lev][s];
      enforceSpeciesFloors(cptr, lev, m_cum_time + dt, 0, true);
    }
    for (int s = 0; s < num_sp; ++s) cons_star[lev][s].FillBoundary(geom[lev].periodicity());
    if (m_electrons_evolved) {
      std::vector<const amrex::MultiFab *> cptr(num_sp);
      for (int s = 0; s < num_sp; ++s) cptr[s] = &cons_star[lev][s];
      enforceElectronFloors(ee_star[lev], cptr, 0);
      ee_star[lev].FillBoundary(geom[lev].periodicity());
    }
  }

  // Average down U* from the finest level to the coarsest level
  for (int lev = finest_level; lev > 0; --lev) {
    for (int s = 0; s < num_sp; ++s) {
      amrex::average_down(cons_star[lev][s], cons_star[lev - 1][s], geom[lev],
                          geom[lev - 1], 0, NUM_FLUID_VARS, refRatio(lev - 1));
    }
    amrex::average_down(mag_star[lev], mag_star[lev - 1], geom[lev], geom[lev - 1], 0, 3,
                        refRatio(lev - 1));
    if (m_electrons_evolved) {
      amrex::average_down(ee_star[lev], ee_star[lev - 1], geom[lev], geom[lev - 1], 0, 1,
                          refRatio(lev - 1));
    }
    {
      std::vector<amrex::MultiFab *> cptr(num_sp);
      for (int s = 0; s < num_sp; ++s) cptr[s] = &cons_star[lev - 1][s];
      enforceSpeciesFloors(cptr, lev - 1, m_cum_time + dt, 0, true);
    }
    if (m_electrons_evolved) {
      std::vector<const amrex::MultiFab *> cptr(num_sp);
      for (int s = 0; s < num_sp; ++s) cptr[s] = &cons_star[lev - 1][s];
      enforceElectronFloors(ee_star[lev - 1], cptr, 0);
    }
  }

  // Copy U* into m_state on all levels and enforce obstacle boundary conditions on U*
  for (int lev = 0; lev <= finest_level; ++lev) {
    for (int s = 0; s < num_sp; ++s) {
      amrex::MultiFab::Copy(m_state.speciesConserved(lev, s), cons_star[lev][s], 0, 0,
                            NUM_FLUID_VARS, 0);
    }
    amrex::MultiFab::Copy(m_state.magneticField(lev), mag_star[lev], 0, 0, NUM_MAG_VARS, 0);
    if (m_electrons_evolved) {
      amrex::MultiFab::Copy(m_state.electronEntropy(lev), ee_star[lev], 0, 0, 1, 0);
    }
    applyInternalBoundary(lev, m_cum_time + dt);

    // Sync obstacle values back to the *_star containers
    for (int s = 0; s < num_sp; ++s) {
      amrex::MultiFab::Copy(cons_star[lev][s], m_state.speciesConserved(lev, s), 0, 0,
                            NUM_FLUID_VARS, 0);
    }
    amrex::MultiFab::Copy(mag_star[lev], m_state.magneticField(lev), 0, 0, NUM_MAG_VARS, 0);
    if (m_electrons_evolved) {
      amrex::MultiFab::Copy(ee_star[lev], m_state.electronEntropy(lev), 0, 0, 1, 0);
    }
    // The stage state has been modified after the total-energy update (positivity floors,
    // refluxed/averaged-down coarse cells, obstacle cells): carry the energy of the state that is
    // actually used to evaluate the corrector stage, sum_s E_s* + B*^2/2
    if (use_etot) {
      std::vector<const amrex::MultiFab *> cptr(num_sp);
      for (int s = 0; s < num_sp; ++s) cptr[s] = &cons_star[lev][s];
      computeTotalEnergy(cptr, mag_star[lev], m_electrons_evolved ? &ee_star[lev] : nullptr, etot_star[lev]);
    }
  }

  // -------------------------------------------------------------
  // TVD-RK2 Stage 2 (Corrector: U^{n+1} = 0.5 U^n + 0.5 U* + 0.5 dt RHS(U*))
  // -------------------------------------------------------------
  for (int lev = 0; lev <= finest_level; ++lev) {
    fillGhostCells(lev, m_cum_time + dt);
  }

  computeRHSHierarchy(m_cum_time + dt, dt, rhs_sp_star, rhs_mag_star,
                      m_electrons_evolved ? &rhs_ee_star : nullptr,
                      use_etot ? &rhs_etot_star : nullptr, use_shock ? &shock2 : nullptr);

  for (int lev = 0; lev <= finest_level; ++lev) {
    for (int s = 0; s < num_sp; ++s) {
      amrex::MultiFab::LinComb(m_state.speciesConserved(lev, s), 0.5, cons_n[lev][s], 0, 0.5,
                               cons_star[lev][s], 0, 0, NUM_FLUID_VARS, 0);
      amrex::MultiFab::Saxpy(m_state.speciesConserved(lev, s), 0.5 * dt, rhs_sp_star[lev][s], 0,
                             0, NUM_FLUID_VARS, 0);
    }
    amrex::MultiFab::LinComb(m_state.magneticField(lev), 0.5, mag_n[lev], 0, 0.5,
                             mag_star[lev], 0, 0, NUM_MAG_VARS, 0);
    amrex::MultiFab::Saxpy(m_state.magneticField(lev), 0.5 * dt, rhs_mag_star[lev], 0, 0,
                           NUM_MAG_VARS, 0);

    m_state.magneticField(lev).FillBoundary(geom[lev].periodicity());

    if (m_electrons_evolved) {
      amrex::MultiFab::LinComb(m_state.electronEntropy(lev), 0.5, ee_n[lev], 0, 0.5,
                               ee_star[lev], 0, 0, 1, 0);
      amrex::MultiFab::Saxpy(m_state.electronEntropy(lev), 0.5 * dt, rhs_ee_star[lev], 0, 0, 1, 0);
    }

    // Total energy and conservative energy correction on the corrected state
    if (use_etot) {
      amrex::MultiFab::LinComb(etot_new[lev], 0.5, etot_n[lev], 0, 0.5, etot_star[lev], 0, 0, 1, 0);
      amrex::MultiFab::Saxpy(etot_new[lev], 0.5 * dt, rhs_etot_star[lev], 0, 0, 1, 0);
      std::vector<amrex::MultiFab *> cptr(num_sp);
      for (int s = 0; s < num_sp; ++s) cptr[s] = &m_state.speciesConserved(lev, s);
      applyEnergyCorrection(cptr, m_state.magneticField(lev),
                            m_electrons_evolved ? &m_state.electronEntropy(lev) : nullptr, etot_new[lev],
                            use_shock ? &shock2[lev] : nullptr);
    }

    enforceLevelFloors(lev, m_cum_time + dt, 0, true);
    for (int s = 0; s < num_sp; ++s) {
      m_state.speciesConserved(lev, s).FillBoundary(geom[lev].periodicity());
    }
    if (m_electrons_evolved) m_state.electronEntropy(lev).FillBoundary(geom[lev].periodicity());
    applyInternalBoundary(lev, m_cum_time + dt);
  }

  // Ambipolar super time stepping: second half
  if (m_ambipolar_sts) {
    averageDownState(m_cum_time + dt);
    for (int lev = 0; lev <= finest_level; ++lev) applyAmbipolarSTS(lev, m_cum_time + dt, 0.5 * dt, dt);
  }

  // Strang damping sub-step 2 for Dedner GLM psi scalar: psi <- psi * exp(-lambda * dt / 2)
  for (int lev = 0; lev <= finest_level; ++lev) {
    applyGLMStrangSource(lev, m_cum_time + dt, 0.5 * dt);
  }
  // Absorbing layer, second half
  for (int lev = 0; lev <= finest_level; ++lev) applyAbsorbingLayer(lev, m_cum_time + dt, 0.5 * dt);

  averageDownState(m_cum_time + dt);

  // -------------------------------------------------------------
  // Strang Splitting Sub-step 2: gyro coupling and stiff sources (CVODE) over dt / 2
  // -------------------------------------------------------------
  for (int lev = 0; lev <= finest_level; ++lev) {
    applyGyroCoupling(lev, m_cum_time + dt, 0.5 * dt);
  }
  m_source_manager.prepareHierarchy(m_state, geom, finest_level, m_cum_time + dt, 0.5 * dt);
  for (int lev = 0; lev <= finest_level; ++lev) {
    prepareAmbipolarStiff(lev, m_cum_time + dt, 0.5 * dt, /*second_half=*/true);
    const amrex::iMultiFab skip = buildStiffSkipMask(lev);
    // the second half step integrates over [t + dt/2, t + dt]: the sources receive the time of its start
    countStiffGap(lev, 1.0);
    m_source_manager.solveStiffSources(m_state, lev, 0.5 * dt, geom[lev],
                                       m_cum_time + 0.5 * dt, &m_step_cvode_stats, &skip);
    countStiffGap(lev, -1.0);
    applyInternalBoundary(lev, m_cum_time + dt);
    enforceLevelFloors(lev, m_cum_time + dt, 0, false);
  }

  averageDownState(m_cum_time + dt);

  m_cum_time += dt;
  m_step_count++;
}

// =============================================================================
// Subcycled time integration (Berger-Colella)
// =============================================================================

/**
 * @brief Largest coarse step dt_0 such that every level satisfies its CFL condition when level lev advances
 * with dt_0 / N_lev, N_lev = prod_{k <= lev} r_k (the sub-steps of a level are equal):
 * dt_0 = min_lev ( N_lev * dt_lev^CFL ). The GLM speed c_h is a global maximum over the levels, and since
 * dt_lev <= dt_m^CFL (dx_lev / dx_m) for every level m, the CFL condition for c_h holds on every level.
 */
Real AmrMultifluidSolver::computeCoarseTimeStep() {
  Real dt0 = std::numeric_limits<Real>::max();
  Real cum = 1.0;
  for (int lev = 0; lev <= finest_level; ++lev) {
    if (lev > 0) {
      const amrex::IntVect r = refRatio(lev - 1);
      for (int d = 1; d < AMREX_SPACEDIM; ++d) {
        if (r[d] != r[0]) amrex::Abort("tulip.subcycling requires the same refinement ratio in every direction");
      }
      cum *= static_cast<Real>(r[0]);
    }
    dt0 = std::min(dt0, cum * computeTimeStep(lev));
  }
  return dt0;
}

/// Copy of level lev (valid + ghost cells) after its first stiff half step; see LevelOldState
void AmrMultifluidSolver::saveOldState(int lev, Real time) {
  const int num_sp = m_state.registry().numSpecies();
  auto &O = m_old[lev];
  const auto &ba = m_state.magneticField(lev).boxArray();
  const auto &dm = m_state.magneticField(lev).DistributionMap();
  O.cons.clear();
  O.cons.resize(num_sp);
  for (int s = 0; s < num_sp; ++s) {
    O.cons[s].define(ba, dm, NUM_FLUID_VARS, 2);
    amrex::MultiFab::Copy(O.cons[s], m_state.speciesConserved(lev, s), 0, 0, NUM_FLUID_VARS, 2);
  }
  O.mag.define(ba, dm, NUM_MAG_VARS, 2);
  amrex::MultiFab::Copy(O.mag, m_state.magneticField(lev), 0, 0, NUM_MAG_VARS, 2);
  if (m_electrons_evolved) {
    O.ee.define(ba, dm, 1, 2);
    amrex::MultiFab::Copy(O.ee, m_state.electronEntropy(lev), 0, 0, 1, 2);
  }
  O.t_old = time;
  O.t_new = time;
  O.valid = false;
}

/**
 * @brief Rays on the composite grid at `time` as seen while level lev is being advanced. The levels coarser than
 * lev are in the middle of their own step: their density is interpolated linearly in time between the copy taken at
 * the start of their hydrodynamic step and their post-hydro state. Level lev and the finer levels are at `time`.
 */
void AmrMultifluidSolver::prepareRadiationAt(int lev, Real time) {
  // tulip.radiation_once_per_step: only level 0 solves the transport (at the start of the coarse step, with every level at that time,
  // and again at its second half step, when the finer levels have synchronized). The finer levels keep the incident photon fluxes
  // (fluxIn) of the last solve: each cell still absorbs from them according to its own current state, only the attenuation by the
  // cells upstream lags by up to one coarse step. The grids do not change inside a coarse step (regrids are between steps).
  if (m_subcycling && (m_radiation_once || m_radiation_interval > 0.0) && lev > 0) return;
  // tulip.radiation_interval > 0: level 0 solves only when the interval has passed since the last solve or the grids changed
  // (m_grid_generation); otherwise the fluxes of the last solve, also from earlier coarse steps, are reused.
  if (m_subcycling && m_radiation_interval > 0.0 && m_rad_generation == static_cast<long>(m_grid_generation) &&
      time - m_last_rad_time < m_radiation_interval * (1.0 - 1.0e-9)) return;
  m_rad_generation = static_cast<long>(m_grid_generation);
  m_last_rad_time = time;
  bool has_radiation = false;
  for (const auto &src : m_source_manager.getSources()) {
    if (std::dynamic_pointer_cast<PhotoionizationEngine>(src)) { has_radiation = true; break; }
  }
  if (!has_radiation) return;

  static_assert(D_INDEX == 0, "density must be component 0 of the species state");
  const int num_sp = m_state.registry().numSpecies();
  amrex::Vector<amrex::Vector<const amrex::MultiFab *>> rho(finest_level + 1);
  std::vector<std::unique_ptr<amrex::MultiFab>> tmp;
  for (int l = 0; l <= finest_level; ++l) {
    rho[l].resize(num_sp);
    for (int s = 0; s < num_sp; ++s) {
      const auto &cur = m_state.speciesConserved(l, s);
      if (l < lev && l < static_cast<int>(m_old.size()) && m_old[l].valid) {
        const auto &O = m_old[l];
        // linear interpolation weight; the clamp only removes round-off outside [t_old, t_new]
        Real w = (time - O.t_old) / (O.t_new - O.t_old);
        w = std::min(std::max(w, Real(0.0)), Real(1.0));
        auto mf = std::make_unique<amrex::MultiFab>(cur.boxArray(), cur.DistributionMap(), 1, 0);
        amrex::MultiFab::LinComb(*mf, 1.0 - w, O.cons[s], D_INDEX, w, cur, D_INDEX, 0, 1, 0);
        rho[l][s] = mf.get();
        tmp.push_back(std::move(mf));
      } else {
        rho[l][s] = &cur;
      }
    }
  }
  m_source_manager.prepareComposite(m_state, rho, geom, finest_level, time, 0.0);
}

/**
 * @brief Stiff half step on level lev (Strang splitting of the level step). The CVODE sources are integrated on the
 * cells that are not covered by a finer level and are not inside an immersed body; the implicit ion gyro coupling acts
 * on all cells (first half: after the CVODE sources; second half: before them, so that the splitting is symmetric).
 */
void AmrMultifluidSolver::stiffHalfStepLevel(int lev, Real time, Real dt_half, bool gyro_first) {
  const Real t_state = gyro_first ? time : time + dt_half;   // time label of the state after the half step (internal boundary)
  if (gyro_first) applyGyroCoupling(lev, t_state, dt_half);
  prepareRadiationAt(lev, time);
  // ambipolar split: the force of the state at the start of the half step and the withheld work (the second half step of a level
  // step is the one with gyro_first)
  prepareAmbipolarStiff(lev, time, dt_half, /*second_half=*/gyro_first);
  const amrex::iMultiFab skip = buildStiffSkipMask(lev);
  // `time` is the time of the state; the second half step (gyro_first) integrates over [time - dt_half, time], so the sources
  // receive the time of the start of the integration
  countStiffGap(lev, 1.0);
  m_source_manager.solveStiffSources(m_state, lev, dt_half, geom[lev], gyro_first ? time - dt_half : time, &m_step_cvode_stats, &skip);
  countStiffGap(lev, -1.0);
  if (!gyro_first) applyGyroCoupling(lev, t_state, dt_half);
  applyInternalBoundary(lev, t_state);
  enforceLevelFloors(lev, t_state, 0, false);
}

/**
 * @brief SSP-RK2 hydrodynamic step of level lev from `time` to `time + dt`. The ghost cells of level lev at `time`
 * must have been filled by the caller. The face fluxes of both stages are added to the flux registers with weight dt/2
 * each (the effective flux of the SSP-RK2 step is the mean of the two stages): as the coarse side of the register
 * between lev and lev+1, and as the fine side of the register between lev-1 and lev. The state update, the
 * conservative total-energy correction and the floors are those of the synchronous step (advanceStep).
 */
void AmrMultifluidSolver::hydroStepLevel(int lev, Real time, Real dt) {
  const int num_sp = m_state.registry().numSpecies();
  const bool use_etot = (m_energy_correction != EnergyCorrection::Off);
  const bool use_shock = use_etot && (m_energy_correction == EnergyCorrection::Shocks);
  const auto &ba = m_state.magneticField(lev).boxArray();
  const auto &dm = m_state.magneticField(lev).DistributionMap();

  amrex::Vector<amrex::MultiFab> cons_n(num_sp), cons_star(num_sp), rhs_sp(num_sp), rhs_sp_star(num_sp);
  for (int s = 0; s < num_sp; ++s) {
    cons_n[s].define(ba, dm, NUM_FLUID_VARS, 0);
    cons_star[s].define(ba, dm, NUM_FLUID_VARS, 2);
    rhs_sp[s].define(ba, dm, NUM_FLUID_VARS, 0);
    rhs_sp_star[s].define(ba, dm, NUM_FLUID_VARS, 0);
    amrex::MultiFab::Copy(cons_n[s], m_state.speciesConserved(lev, s), 0, 0, NUM_FLUID_VARS, 0);
  }
  amrex::MultiFab mag_n(ba, dm, NUM_MAG_VARS, 0), mag_star(ba, dm, NUM_MAG_VARS, 2);
  amrex::MultiFab rhs_mag(ba, dm, NUM_MAG_VARS, 0), rhs_mag_star(ba, dm, NUM_MAG_VARS, 0);
  amrex::MultiFab::Copy(mag_n, m_state.magneticField(lev), 0, 0, NUM_MAG_VARS, 0);
  amrex::MultiFab ee_n, ee_star, rhs_ee, rhs_ee_star;
  if (m_electrons_evolved) {
    ee_n.define(ba, dm, 1, 0); ee_star.define(ba, dm, 1, 2);
    rhs_ee.define(ba, dm, 1, 0); rhs_ee_star.define(ba, dm, 1, 0);
    amrex::MultiFab::Copy(ee_n, m_state.electronEntropy(lev), 0, 0, 1, 0);
  }
  amrex::MultiFab etot_n, etot_star, etot_new, rhs_etot, rhs_etot_star, shock1, shock2;
  if (use_etot) {
    etot_n.define(ba, dm, 1, 0); etot_star.define(ba, dm, 1, 0); etot_new.define(ba, dm, 1, 0);
    rhs_etot.define(ba, dm, 1, 0); rhs_etot_star.define(ba, dm, 1, 0);
    std::vector<const amrex::MultiFab *> cptr(num_sp);
    for (int s = 0; s < num_sp; ++s) cptr[s] = &cons_n[s];
    computeTotalEnergy(cptr, mag_n, m_electrons_evolved ? &ee_n : nullptr, etot_n);
  }
  if (use_shock) {
    shock1.define(ba, dm, 1, 0); shock2.define(ba, dm, 1, 0);
    shock1.setVal(0.0); shock2.setVal(0.0);
  }

  // Flux registers: this level is the coarse side of lev+1 and the fine side of lev
  if (lev < finest_level) m_flux_reg[lev + 1]->reset();
  auto accumulateFluxes = [&](FaceFluxData &ff, Real w_dt) {
    if (m_coupling.r_interface > 0.0) accumulateInterfaceFlux(lev, w_dt, ff);
    const amrex::Real *dxp = geom[lev].CellSize();
    for (amrex::MFIter mfi(m_state.magneticField(lev)); mfi.isValid(); ++mfi) {
      std::array<amrex::FArrayBox const *, AMREX_SPACEDIM> fl;
      for (int d = 0; d < AMREX_SPACEDIM; ++d) fl[d] = &ff.flux[d][mfi];
      if (lev < finest_level) m_flux_reg[lev + 1]->CrseAdd(mfi, fl, dxp, w_dt, amrex::RunOn::Gpu);
      if (lev > 0) m_flux_reg[lev]->FineAdd(mfi, fl, dxp, w_dt, amrex::RunOn::Gpu);
    }
  };

  // ---------------- Stage 1: U* = U^n + dt RHS(U^n) ----------------
  {
    FaceFluxData ff;
    computeFaceFluxes(lev, time, ff);
    accumulateFluxes(ff, 0.5 * dt);
    assembleRHS(lev, time, dt, ff, rhs_sp, rhs_mag, m_electrons_evolved ? &rhs_ee : nullptr,
                use_etot ? &rhs_etot : nullptr, use_shock ? &shock1 : nullptr);
  }
  for (int s = 0; s < num_sp; ++s) {
    amrex::MultiFab::LinComb(cons_star[s], 1.0, cons_n[s], 0, dt, rhs_sp[s], 0, 0, NUM_FLUID_VARS, 0);
  }
  amrex::MultiFab::LinComb(mag_star, 1.0, mag_n, 0, dt, rhs_mag, 0, 0, NUM_MAG_VARS, 0);
  mag_star.FillBoundary(geom[lev].periodicity());
  if (m_electrons_evolved) {
    amrex::MultiFab::LinComb(ee_star, 1.0, ee_n, 0, dt, rhs_ee, 0, 0, 1, 0);
  }
  if (use_etot) {
    amrex::MultiFab::LinComb(etot_star, 1.0, etot_n, 0, dt, rhs_etot, 0, 0, 1, 0);
    std::vector<amrex::MultiFab *> cptr(num_sp);
    for (int s = 0; s < num_sp; ++s) cptr[s] = &cons_star[s];
    applyEnergyCorrection(cptr, mag_star, m_electrons_evolved ? &ee_star : nullptr, etot_star,
                          use_shock ? &shock1 : nullptr);
  }
  {
    std::vector<amrex::MultiFab *> cptr(num_sp);
    for (int s = 0; s < num_sp; ++s) cptr[s] = &cons_star[s];
    enforceSpeciesFloors(cptr, lev, time + dt, 0, true);
  }
  for (int s = 0; s < num_sp; ++s) cons_star[s].FillBoundary(geom[lev].periodicity());
  if (m_electrons_evolved) {
    std::vector<const amrex::MultiFab *> cptr(num_sp);
    for (int s = 0; s < num_sp; ++s) cptr[s] = &cons_star[s];
    enforceElectronFloors(ee_star, cptr, 0);
    ee_star.FillBoundary(geom[lev].periodicity());
  }

  // U* into the state, internal boundary, and the energy of the stage state actually used in stage 2
  for (int s = 0; s < num_sp; ++s) {
    amrex::MultiFab::Copy(m_state.speciesConserved(lev, s), cons_star[s], 0, 0, NUM_FLUID_VARS, 0);
  }
  amrex::MultiFab::Copy(m_state.magneticField(lev), mag_star, 0, 0, NUM_MAG_VARS, 0);
  if (m_electrons_evolved) amrex::MultiFab::Copy(m_state.electronEntropy(lev), ee_star, 0, 0, 1, 0);
  applyInternalBoundary(lev, time + dt);
  for (int s = 0; s < num_sp; ++s) {
    amrex::MultiFab::Copy(cons_star[s], m_state.speciesConserved(lev, s), 0, 0, NUM_FLUID_VARS, 0);
  }
  amrex::MultiFab::Copy(mag_star, m_state.magneticField(lev), 0, 0, NUM_MAG_VARS, 0);
  if (m_electrons_evolved) amrex::MultiFab::Copy(ee_star, m_state.electronEntropy(lev), 0, 0, 1, 0);
  if (use_etot) {
    std::vector<const amrex::MultiFab *> cptr(num_sp);
    for (int s = 0; s < num_sp; ++s) cptr[s] = &cons_star[s];
    computeTotalEnergy(cptr, mag_star, m_electrons_evolved ? &ee_star : nullptr, etot_star);
  }

  // ---------------- Stage 2: U^{n+1} = 0.5 U^n + 0.5 U* + 0.5 dt RHS(U*) ----------------
  fillGhostCells(lev, time + dt);
  {
    FaceFluxData ff;
    computeFaceFluxes(lev, time + dt, ff);
    accumulateFluxes(ff, 0.5 * dt);
    assembleRHS(lev, time + dt, dt, ff, rhs_sp_star, rhs_mag_star, m_electrons_evolved ? &rhs_ee_star : nullptr,
                use_etot ? &rhs_etot_star : nullptr, use_shock ? &shock2 : nullptr);
  }
  for (int s = 0; s < num_sp; ++s) {
    amrex::MultiFab::LinComb(m_state.speciesConserved(lev, s), 0.5, cons_n[s], 0, 0.5, cons_star[s], 0, 0,
                             NUM_FLUID_VARS, 0);
    amrex::MultiFab::Saxpy(m_state.speciesConserved(lev, s), 0.5 * dt, rhs_sp_star[s], 0, 0, NUM_FLUID_VARS, 0);
  }
  amrex::MultiFab::LinComb(m_state.magneticField(lev), 0.5, mag_n, 0, 0.5, mag_star, 0, 0, NUM_MAG_VARS, 0);
  amrex::MultiFab::Saxpy(m_state.magneticField(lev), 0.5 * dt, rhs_mag_star, 0, 0, NUM_MAG_VARS, 0);
  m_state.magneticField(lev).FillBoundary(geom[lev].periodicity());
  if (m_electrons_evolved) {
    amrex::MultiFab::LinComb(m_state.electronEntropy(lev), 0.5, ee_n, 0, 0.5, ee_star, 0, 0, 1, 0);
    amrex::MultiFab::Saxpy(m_state.electronEntropy(lev), 0.5 * dt, rhs_ee_star, 0, 0, 1, 0);
  }
  if (use_etot) {
    amrex::MultiFab::LinComb(etot_new, 0.5, etot_n, 0, 0.5, etot_star, 0, 0, 1, 0);
    amrex::MultiFab::Saxpy(etot_new, 0.5 * dt, rhs_etot_star, 0, 0, 1, 0);
    std::vector<amrex::MultiFab *> cptr(num_sp);
    for (int s = 0; s < num_sp; ++s) cptr[s] = &m_state.speciesConserved(lev, s);
    applyEnergyCorrection(cptr, m_state.magneticField(lev),
                          m_electrons_evolved ? &m_state.electronEntropy(lev) : nullptr, etot_new,
                          use_shock ? &shock2 : nullptr);
  }
  enforceLevelFloors(lev, time + dt, 0, true);
  for (int s = 0; s < num_sp; ++s) m_state.speciesConserved(lev, s).FillBoundary(geom[lev].periodicity());
  if (m_electrons_evolved) m_state.electronEntropy(lev).FillBoundary(geom[lev].periodicity());
  applyInternalBoundary(lev, time + dt);
}

/**
 * @brief Synchronizes level lev with the next finer level after the fine sub-steps:
 *  1. average down the fine solution onto the coarse cells under the fine grids;
 *  2. reflux: the coarse cells next to the fine grids receive the difference between the time-integrated fine
 *     fluxes and the coarse flux they used (flux register of lev+1), for every component of the face-flux layout:
 *       - species mass, momentum, energy and the magnetic field components directly,
 *       - the Maxwell-stress flux as Lorentz momentum, distributed over the charged species with the charge
 *         fractions f_s (sum = 1: total momentum exact), with the work f_s u_s . dP in the species energy,
 *       - with the ambipolar split, the electron-pressure stress flux over all species by mass, w_s = rho_s / rho (sum = 1),
 *         with the work w_s u_s . dPe, as the ambipolar force of the fluid step,
 *       - the total-energy correction (sum of the species-energy and Poynting flux differences) is carried to the
 *         energy correction, which returns any residual to the ions (exact total energy);
 *  3. floors and internal boundary.
 */
void AmrMultifluidSolver::syncLevelWithFiner(int lev, Real time) {
  const int num_sp = m_state.registry().numSpecies();
  const FluxLayout lay = fluxLayout();
  const auto &ba = m_state.magneticField(lev).boxArray();
  const auto &dm = m_state.magneticField(lev).DistributionMap();
  const bool use_etot = (m_energy_correction != EnergyCorrection::Off);

  // 1. average down (covered coarse cells)
  for (int s = 0; s < num_sp; ++s) {
    amrex::average_down(m_state.speciesConserved(lev + 1, s), m_state.speciesConserved(lev, s), geom[lev + 1],
                        geom[lev], 0, NUM_FLUID_VARS, refRatio(lev));
  }
  amrex::average_down(m_state.magneticField(lev + 1), m_state.magneticField(lev), geom[lev + 1], geom[lev], 0, 3,
                      refRatio(lev));
  if (m_electrons_evolved) {
    amrex::average_down(m_state.electronEntropy(lev + 1), m_state.electronEntropy(lev), geom[lev + 1], geom[lev], 0, 1,
                        refRatio(lev));
  }

  // 2. reflux correction
  amrex::MultiFab etot_target;
  if (use_etot) {
    etot_target.define(ba, dm, 1, 0);
    std::vector<const amrex::MultiFab *> cptr(num_sp);
    for (int s = 0; s < num_sp; ++s) cptr[s] = &m_state.speciesConserved(lev, s);
    computeTotalEnergy(cptr, m_state.magneticField(lev), m_electrons_evolved ? &m_state.electronEntropy(lev) : nullptr,
                       etot_target);
  }
  amrex::MultiFab corr(ba, dm, lay.ncomp(), 0);
  corr.setVal(0.0);
  m_flux_reg[lev + 1]->Reflux(corr, 0, 0, lay.ncomp());

  for (int s = 0; s < num_sp; ++s) {
    amrex::MultiFab::Add(m_state.speciesConserved(lev, s), corr, lay.species(s), 0, NUM_FLUID_VARS, 0);
  }
  if (m_dual_energy) {
    // dual energy: the work -p div u of the internal energy used the coarse face velocities; the correction of their divergence
    // (component uface of the register) times the pressure of the cell completes the reflux of e
    for (int s = 0; s < num_sp; ++s) {
      const int iuf = lay.uface(s);
      const Real gm1 = m_state.registry().getSpecies(s).eos->gamma() - 1.0;
      const Real dsel_w = m_dual_select;
      for (amrex::MFIter mfi(m_state.speciesConserved(lev, s)); mfi.isValid(); ++mfi) {
        auto a_ = m_state.speciesConserved(lev, s).array(mfi);
        auto c_ = corr.const_array(mfi);
        amrex::ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) {
          const Real r = a_(i, j, k, D_INDEX);
          if (!(r > 0.0) || c_(i, j, k, iuf) == 0.0) return;
          const Real ke = 0.5 * (a_(i, j, k, MX_INDEX) * a_(i, j, k, MX_INDEX) + a_(i, j, k, MY_INDEX) * a_(i, j, k, MY_INDEX) +
                                 a_(i, j, k, MZ_INDEX) * a_(i, j, k, MZ_INDEX)) / r;
          a_(i, j, k, DUAL_INDEX) +=
              amrex::max(gm1 * thermalEnergy(a_(i, j, k, ENG_INDEX), ke, a_(i, j, k, DUAL_INDEX), dsel_w), Real(0.0)) * c_(i, j, k, iuf);
        });
      }
    }
  }
  amrex::MultiFab::Add(m_state.magneticField(lev), corr, lay.mag(), 0, NUM_MAG_VARS, 0);
  if (m_electrons_evolved) amrex::MultiFab::Add(m_state.electronEntropy(lev), corr, lay.electron(), 0, 1, 0);

  // Lorentz momentum and work: f_s * dPi, f_s u_s . dPi. Ambipolar split: the correction dPe of the electron-pressure stress acts
  // on all species by mass, w_s * dPe and w_s u_s . dPe, like the ambipolar force of the fluid step (assembleRHS); with f_s it would
  // give a trace ion the explicit acceleration that the split avoids
  amrex::GpuArray<Real, kMaxSpecies> sp_qm{};
  amrex::GpuArray<int, kMaxSpecies> sp_charged{};
  for (int s = 0; s < num_sp; ++s) {
    const auto &sp = m_state.registry().getSpecies(s);
    sp_qm[s] = sp.q_over_m;
    sp_charged[s] = sp.is_charged ? 1 : 0;
  }
  const int imax = lay.maxwell();
  const int ipe = lay.pe();
  const bool split = m_ambipolar_split;
  // Lorentz split: the correction dP of the Maxwell stress acts by mass as well, like the Lorentz force of the fluid step
  const bool lsplit = m_lorentz_split;
  const bool any_split = split || lsplit;
  // Pressure split: the species momentum corrections exclude the face pressures; the correction of the total pressure stress,
  // dP_t = sum_s dP_s, acts by mass, w_s dP_t, like the pressure force of the fluid step. The work of the remainder,
  // sum_s u_s . (dP_s - w_s dP_t), is withheld from the species energies (their flux corrections contain the whole pressure work)
  // and booked in m_ambipolar_work, which the second stiff half step of this level injects: the total energy stays exact
  const bool psplit = m_pressure_split;
  const int ips = psplit ? lay.pstress(0) : 0;
  for (amrex::MFIter mfi(m_state.magneticField(lev)); mfi.isValid(); ++mfi) {
    auto corr_arr = corr.const_array(mfi);
    auto wk = psplit ? m_ambipolar_work[lev].array(mfi) : amrex::Array4<Real>{};
    auto et = (psplit && use_etot) ? etot_target.array(mfi) : amrex::Array4<Real>{};
    SpeciesRhsArrays cons_ptrs{};
    for (int s = 0; s < num_sp; ++s) cons_ptrs[s] = m_state.speciesConserved(lev, s).array(mfi);
    amrex::ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) {
      const Real dP[3] = {corr_arr(i, j, k, imax), corr_arr(i, j, k, imax + 1), corr_arr(i, j, k, imax + 2)};
      Real dPe[3] = {0.0, 0.0, 0.0};
      if (split) {
        for (int c = 0; c < 3; ++c) dPe[c] = corr_arr(i, j, k, ipe + c);
      }
      Real qtot = 0.0, rho_all = 0.0;
      for (int s = 0; s < num_sp; ++s) {
        const Real r = amrex::max(cons_ptrs[s](i, j, k, D_INDEX), Real(0.0));
        rho_all += r;
        if (sp_charged[s]) qtot += sp_qm[s] * r;
      }
      if (psplit && rho_all > 0.0) {
        Real dPt[3] = {0.0, 0.0, 0.0};
        bool any = false;
        for (int s = 0; s < num_sp; ++s) {
          for (int c = 0; c < 3; ++c) {
            dPt[c] += corr_arr(i, j, k, ips + 3 * s + c);
            any = any || (corr_arr(i, j, k, ips + 3 * s + c) != 0.0);
          }
        }
        if (any) {
          Real withheld = 0.0;
          for (int s = 0; s < num_sp; ++s) {
            const Real rho = cons_ptrs[s](i, j, k, D_INDEX);
            if (!(rho > 0.0)) continue;
            const Real ws = rho / rho_all;
            Real rem = 0.0;
            for (int c = 0; c < 3; ++c) {
              const Real u = cons_ptrs[s](i, j, k, MX_INDEX + c) / rho;
              rem += u * (corr_arr(i, j, k, ips + 3 * s + c) - ws * dPt[c]);
              cons_ptrs[s](i, j, k, MX_INDEX + c) += ws * dPt[c];
            }
            // the energy flux correction holds the whole pressure work; the momentum receives w_s dP_t instead of dP_s, so the
            // kinetic energy changes by u_s . dP_s - rem: removing rem leaves the thermal energy as without the split
            cons_ptrs[s](i, j, k, ENG_INDEX) -= rem;
            withheld += rem;
          }
          wk(i, j, k, 0) += withheld;
          if (et) et(i, j, k) -= withheld;
        }
      }
      if (dP[0] == 0.0 && dP[1] == 0.0 && dP[2] == 0.0 && dPe[0] == 0.0 && dPe[1] == 0.0 && dPe[2] == 0.0) return;
      if (!(qtot > 0.0)) return;
      for (int s = 0; s < num_sp; ++s) {
        if (!sp_charged[s] && !any_split) continue;
        const Real rho = amrex::max(cons_ptrs[s](i, j, k, D_INDEX), Real(0.0));
        if (!(rho > 0.0)) continue;
        // share of dP: by mass with the Lorentz split (neutrals included), else the charge fraction
        const Real fs = lsplit ? rho / rho_all : (sp_charged[s] ? sp_qm[s] * rho / qtot : Real(0.0));
        const Real ws = any_split ? rho / rho_all : Real(0.0);
        const Real inv = 1.0 / rho;
        const Real ux = cons_ptrs[s](i, j, k, MX_INDEX) * inv;
        const Real uy = cons_ptrs[s](i, j, k, MY_INDEX) * inv;
        const Real uz = cons_ptrs[s](i, j, k, MZ_INDEX) * inv;
        cons_ptrs[s](i, j, k, MX_INDEX) += fs * dP[0];
        cons_ptrs[s](i, j, k, MY_INDEX) += fs * dP[1];
        cons_ptrs[s](i, j, k, MZ_INDEX) += fs * dP[2];
        cons_ptrs[s](i, j, k, ENG_INDEX) += fs * (ux * dP[0] + uy * dP[1] + uz * dP[2]);
        if (split) {
          cons_ptrs[s](i, j, k, MX_INDEX) += ws * dPe[0];
          cons_ptrs[s](i, j, k, MY_INDEX) += ws * dPe[1];
          cons_ptrs[s](i, j, k, MZ_INDEX) += ws * dPe[2];
          cons_ptrs[s](i, j, k, ENG_INDEX) += ws * (ux * dPe[0] + uy * dPe[1] + uz * dPe[2]);
        }
      }
    });
  }

  if (use_etot) {
    // target total energy: the value before the correction plus the conservative flux differences
    for (amrex::MFIter mfi(etot_target); mfi.isValid(); ++mfi) {
      auto et = etot_target.array(mfi);
      auto corr_arr = corr.const_array(mfi);
      const int ipoy = lay.poynting();
      const int ienth = lay.enthalpy();
      const bool electrons = m_electrons_evolved;
      amrex::ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) {
        Real d = corr_arr(i, j, k, ipoy);
        for (int s = 0; s < num_sp; ++s) d += corr_arr(i, j, k, s * NUM_FLUID_VARS + ENG_INDEX);
        if (electrons) d += corr_arr(i, j, k, ienth);
        et(i, j, k) += d;
      });
    }
    std::vector<amrex::MultiFab *> cptr(num_sp);
    for (int s = 0; s < num_sp; ++s) cptr[s] = &m_state.speciesConserved(lev, s);
    applyEnergyCorrection(cptr, m_state.magneticField(lev),
                          m_electrons_evolved ? &m_state.electronEntropy(lev) : nullptr, etot_target, nullptr);
  }

  // 3. a species the reflux left negative takes the missing mass back from its neighbours (conservative; redistributeOverdraft),
  // then floors and internal boundary on the synchronized level
  redistributeOverdraft(lev, time);
  applyInternalBoundary(lev, time);
  enforceLevelFloors(lev, time, 0, false);
}

/**
 * @brief Advances level lev from `time` to `time + dt` and all finer levels with ref_ratio sub-steps each.
 */
void AmrMultifluidSolver::advanceLevelSubcycled(int lev, Real time, Real dt) {
  const bool has_finer = (lev < finest_level);
  if (static_cast<int>(m_level_dt.size()) < lev + 1) m_level_dt.resize(lev + 1, 0.0);
  m_level_dt[lev] = dt;

  // 1. first stiff half step
  stiffHalfStepLevel(lev, time, 0.5 * dt, /*gyro_first=*/false);

  // absorbing layer, first half (nothing without a layer)
  applyAbsorbingLayer(lev, time, 0.5 * dt);
  // GLM damping (the Dedner speed c_h is the global maximum of the levels, set before the coarse step was chosen)
  applyGLMStrangSource(lev, time, 0.5 * dt);
  // ambipolar super time stepping, first half (tulip.ambipolar_sts; nothing otherwise)
  applyAmbipolarSTS(lev, time, 0.5 * dt, dt);

  // 2. hydrodynamic step; the copy of the start state serves the time interpolation of the finer level
  fillGhostCells(lev, time);
  if (has_finer) saveOldState(lev, time);
  hydroStepLevel(lev, time, dt);
  applyAmbipolarSTS(lev, time + dt, 0.5 * dt, dt);
  applyGLMStrangSource(lev, time + dt, 0.5 * dt);

  // 3./4. finer levels sub-cycle, then synchronize
  if (has_finer) {
    fillGhostCells(lev, time + dt);
    m_old[lev].t_old = time;
    m_old[lev].t_new = time + dt;
    m_old[lev].valid = true;
    const int r = refRatio(lev)[0];
    for (int i = 0; i < r; ++i) {
      advanceLevelSubcycled(lev + 1, time + i * dt / r, dt / r);
    }
    syncLevelWithFiner(lev, time + dt);
    m_old[lev].valid = false;
  }

  // 5. second half of the absorbing layer and second stiff half step. Both follow the sub-steps of the finer level: the two coarse
  // states between which its ghost cells were interpolated then hold the first half only (dt/2), while the sub-steps themselves hold
  // less than that at first and more at the end, a difference that cancels to first order in dt
  applyAbsorbingLayer(lev, time + dt, 0.5 * dt, /*skip_covered=*/true);
  stiffHalfStepLevel(lev, time + dt, 0.5 * dt, /*gyro_first=*/true);
}

/**
 * @brief One coarse step: all levels advance from m_cum_time to m_cum_time + dt0 with their own time steps.
 */
void AmrMultifluidSolver::advanceCoarseStep(Real dt0) {
  m_step_cvode_stats.reset();
  m_sts_stages_max = 0;
  m_step_floors_triggered = 0;
  if (static_cast<int>(m_old.size()) < max_level + 1) m_old.resize(max_level + 1);
  for (auto &O : m_old) O.valid = false;
  defineFluxRegisters();
  advanceLevelSubcycled(0, m_cum_time, dt0);
  m_cum_time += dt0;
  m_step_count++;
}

} // namespace Tulip
