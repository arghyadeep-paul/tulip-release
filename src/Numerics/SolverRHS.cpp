/**
 * @file SolverRHS.cpp
 * @brief AmrMultifluidSolver, part: face fluxes, reflux, assembly of the hyperbolic right-hand side.
 *        (The solver is split over the files src/Numerics/AmrMultifluidSolver.cpp and src/Numerics/Solver*.cpp; the class is declared
 *        in AmrMultifluidSolver.H and the device helpers they share are in SolverDetail.H.)
 */

#include "src/Numerics/AmrMultifluidSolver.H"
#include "src/Core/TraceSpecies.H"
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
#include <AMReX_MultiFabUtil.H>
#include <AMReX_ParReduce.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>
#include <algorithm>
#include <set>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include "src/Numerics/SolverDetail.H"

namespace Tulip {

/**
 * @brief gamma_e p_e of every valid cell of level lev (0 if the electrons are not evolved). Added to gamma_b p_b / rho_b in the
 * ion-acoustic speed c_ia^2 = (gamma_b p_b + gamma_e p_e) / rho_b of the charged species (CFL condition, GLM speed c_h,
 * shock sensor). The electron pressure acts on the ions through the ambipolar force, which supports the ion-acoustic wave;
 * the electron thermal speed does not appear anywhere.
 */
amrex::MultiFab AmrMultifluidSolver::electronAcousticTerm(int lev) const {
  const auto &mag_mf = m_state.magneticField(lev);
  amrex::MultiFab out(mag_mf.boxArray(), mag_mf.DistributionMap(), 1, 0);
  out.setVal(0.0);
  if (!m_electrons_evolved) return out;
  const int num_sp = m_state.registry().numSpecies();
  amrex::GpuArray<Real, kMaxSpecies> qm{};
  for (int s = 0; s < num_sp; ++s) qm[s] = m_state.registry().getSpecies(s).q_over_m;
  const Real gamma_e = m_gamma_e;
  for (amrex::MFIter mfi(out); mfi.isValid(); ++mfi) {
    auto o = out.array(mfi);
    auto ee = m_state.electronEntropy(lev).const_array(mfi);
    amrex::GpuArray<amrex::Array4<const Real>, kMaxSpecies> cptr{};
    for (int s = 0; s < num_sp; ++s) cptr[s] = m_state.speciesConserved(lev, s).const_array(mfi);
    amrex::ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) {
      const Real n_e = electronDensityAt(cptr, num_sp, qm, i, j, k);
      o(i, j, k) = gamma_e * electronPressureFromEntropy(ee(i, j, k, 0), n_e, gamma_e);
    });
  }
  return out;
}

// =============================================================================
// Face fluxes
// =============================================================================

/**
 * @brief Computes all face fluxes of level lev and stores them in `ff` (face-centred MultiFabs).
 *
 * Component layout (FluxLayout): species s -> 5 hydrodynamic fluxes; then (Bx, By, Bz, psi)
 * induction/GLM fluxes; then the 3 momentum-flux components of the plasma stress (Maxwell stress, plus the
 * electron pressure on its diagonal if the electrons are evolved without the ambipolar split); then the flux of magnetic energy;
 * then the electron entropy flux and the electron enthalpy flux; then, with the ambipolar split, the 3 momentum-flux components
 * of the electron pressure p_e I.
 *
 * Bulk-plasma HLL solve (PlasmaRiemann::solve) once per face, then a purely hydrodynamic HLL flux per species
 * (PlasmaRiemann::speciesFlux).
 */
void AmrMultifluidSolver::computeFaceFluxes(int lev, Real time, FaceFluxData &ff) {
  tagInternalBoundaryCells(lev, time);
  fillGhostCells(lev, time);
  applyInternalBoundary(lev, time);
  if (m_electrons_evolved) {
    m_state.electronEntropy(lev).FillBoundary(geom[lev].periodicity());
  }
  const bool electrons = m_electrons_evolved;
  const bool split = m_ambipolar_split;
  const bool lsplit = m_lorentz_split;
  const bool cleaning_energy_flux = m_glm_energy_conserved;
  // Ambipolar super time stepping: the induction velocity of the fluid step is u_+ - chi (u_+ - u_m) (the drift fraction chi is
  // integrated by applyAmbipolarSTS)
  const bool sts = m_ambipolar_sts;
  const Real dt_lev = (sts && lev < static_cast<int>(m_level_dt.size())) ? m_level_dt[lev] : Real(0.0);
  const IonNeutralConsts inc = ionNeutralConsts();
  const Real gamma_e = m_gamma_e;
  const Real dsel = dualSelect();   // dual energy: pressures from the advanced internal energy where E - rho u^2 / 2 is round-off

  const auto dx = geom[lev].CellSizeArray();
  const auto prob_lo = geom[lev].ProbLoArray();
  const CellMetric mt = cellMetric(lev);
  // spherical shell (CellMetric.H): the fluxes are stored multiplied by the area of their face; radial walls and boundary slopes
  const bool shell = mt.on;
  const ShellRadialEdges redge = shellRadialEdges();
  amrex::MultiFab radial_g;   // radial acceleration of every species (well-balanced radial reconstruction)
  if (shell && m_shell_well_balanced) computeRadialAcceleration(lev, time, radial_g);
  const bool balanced = radial_g.ok();
  const int num_sp = m_state.registry().numSpecies();
  const FluxLayout lay = fluxLayout();
  // GLM speed of the fluxes: 0 (no cleaning wave) when the field is not evolved
  const Real ch_speed = glmActive() ? m_ch_speed : Real(0.0);
  const LimiterType limiter = m_limiter;
  const TraceGroups trace_groups = makeTraceGroups(m_state.registry());   // trace species (Phase B3)
  const Real cell_trace = m_cell_trace;   // traces of the cell (tulip.cell_trace): their fluxes are shares of the gas they follow (Phase B2b)
  const bool face_rho = trace_groups.any || (cell_trace > 0.0);   // the face densities of every species are needed (Phases B2b, B3)
  const bool dual = m_dual_energy;   // dual energy: flux e u of the internal energy and the face velocity (user guide, chapter "Trace Species and Dual Energy")
  // Boundary slopes (tulip.boundary_slopes, SolverDetail.H): mode of each domain face [d][side], none unless switched on
  const bool boundary_slopes = g_boundary_slopes;
  amrex::GpuArray<int, 6> bslope{};
  amrex::GpuArray<int, 3> bdom_lo{}, bdom_hi{};
  {
    const amrex::Box dom = geom[lev].Domain();
    for (int d = 0; d < AMREX_SPACEDIM; ++d) {
      bdom_lo[d] = dom.smallEnd(d);
      bdom_hi[d] = dom.bigEnd(d);
      for (int side = 0; side < 2; ++side) {
        int mode = kBoundarySlopeNone;
        if (boundary_slopes && !shell && !geom[lev].isPeriodic(d)) {
          if (m_bc_type[d][side] == BoundaryType::Reflective) mode = kBoundarySlopeReflect;
          else if (m_bc_type[d][side] == BoundaryType::ZeroGradient) mode = kBoundarySlopeCopy;
        }
        bslope[2 * d + side] = mode;
      }
    }
  }
  const bool enable_bg_field = m_physics_config.enable_background_field;
  const ProblemParams prob_params = m_prob_params;

  amrex::GpuArray<Real, kMaxSpecies> sp_gamma{}, sp_qm{};
  amrex::GpuArray<int, kMaxSpecies> sp_charged{};
  int num_charged = 0;
  Real first_charged_gamma = 5.0 / 3.0;
  for (int s = 0; s < num_sp; ++s) {
    const auto &sp = m_state.registry().getSpecies(s);
    sp_gamma[s] = sp.eos ? sp.eos->gamma() : (5.0 / 3.0);
    sp_qm[s] = sp.q_over_m;
    sp_charged[s] = sp.is_charged ? 1 : 0;
    if (sp.is_charged) {
      if (num_charged == 0) first_charged_gamma = sp_gamma[s];
      ++num_charged;
    }
  }
  amrex::ignore_unused(first_charged_gamma, prob_params, enable_bg_field);

  const auto &mag_mf = m_state.magneticField(lev);
  const auto &ba = mag_mf.boxArray();
  const auto &dm = mag_mf.DistributionMap();

  for (int d = 0; d < AMREX_SPACEDIM; ++d) {
    ff.flux[d].define(amrex::convert(ba, amrex::IntVect::TheDimensionVector(d)), dm,
                      lay.ncomp(), 0);
    ff.flux[d].setVal(0.0);
  }

  // Cell-centred bulk plasma and electron state (needs 2 ghost cells for the 4-point face stencil)
  if (num_charged > 0) {
    ff.bulk.define(ba, dm, BulkComp::count, 2);
    ff.bulk.setVal(0.0);
    for (amrex::MFIter mfi(mag_mf); mfi.isValid(); ++mfi) {
      const amrex::Box gbx = amrex::grow(mfi.validbox(), 2);
      auto bulk_arr = ff.bulk.array(mfi);
      auto mag_arr = mag_mf.const_array(mfi);
      auto ee_arr = electrons ? m_state.electronEntropy(lev).const_array(mfi) : amrex::Array4<const Real>{};
      SpeciesConsArrays cons_ptrs{};
      for (int s = 0; s < num_sp; ++s) {
        cons_ptrs[s] = m_state.speciesConserved(lev, s).const_array(mfi);
      }
      amrex::ParallelFor(gbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
        Real out[6];
        computeBulkState(cons_ptrs, mag_arr, i, j, k, num_sp, sp_gamma, sp_qm,
                         sp_charged, out, dsel);
        if (sts) {
          const IonNeutralCell cell = ionNeutralCell(cons_ptrs, i, j, k, inc, prob_params, dsel);
          const Real chi = ambipolarStsFraction(cell.nuDrift(), dt_lev);
          for (int d = 0; d < 3; ++d) out[1 + d] -= chi * (out[1 + d] - cell.u_m[d]);
        }
        for (int c = 0; c < 6; ++c) bulk_arr(i, j, k, c) = out[c];
        // Electron state: n_e, p_e = S_e n_e^(gamma_e - 1), K_e = S_e / n_e, T_e = p_e / n_e
        const Real n_e = electronDensityAt(cons_ptrs, num_sp, sp_qm, i, j, k);
        bulk_arr(i, j, k, BulkComp::n_e) = n_e;
        Real p_e = 0.0, K_e = 0.0, T_e = 0.0;
        if (electrons && n_e > 0.0) {
          const Real S_e = ee_arr(i, j, k, 0);
          p_e = electronPressureFromEntropy(S_e, n_e, gamma_e);
          K_e = S_e / n_e;
          T_e = p_e / n_e;
        }
        bulk_arr(i, j, k, BulkComp::p_e) = p_e;
        bulk_arr(i, j, k, BulkComp::K_e) = K_e;
        bulk_arr(i, j, k, BulkComp::T_e) = T_e;
        // Lorentz split: the field waves of the fluid step carry the whole gas (signal speed of PlasmaRiemann::solve)
        Real rho_w = 0.0, gp_w = 0.0;
        if (lsplit) {
          for (int s = 0; s < num_sp; ++s) {
            const auto &c = cons_ptrs[s];
            SpeciesConservedState u = consAt(c, i, j, k, dsel);
            if (!(u.rho > 0.0)) continue;
            const SpeciesPrimitiveState pr = MultifluidState::conservedToPrimitive(u, IdealGasEOS(sp_gamma[s]));
            rho_w += pr.rho;
            gp_w += sp_gamma[s] * pr.pressure;
          }
          gp_w += gamma_e * p_e;
        }
        bulk_arr(i, j, k, BulkComp::rho_w) = rho_w;
        bulk_arr(i, j, k, BulkComp::gp_w) = gp_w;
      });
    }
  }

  amrex::Gpu::DeviceVector<int> plm_fallback_cnt(1, 0);
  int *p_plm_cnt = m_warnings ? plm_fallback_cnt.data() : nullptr;

  // Pressure split (user guide, chapter "Collisionally Coupled Species"): the sound speed squared of the coupled gas of every cell (1 ghost cell),
  // (sum_s gamma_s p_s + gamma_e p_e) / sum_s rho_s, a lower bound of the signal speeds of every species flux
  const bool psplit = m_pressure_split;
  amrex::MultiFab gas_a2;
  if (psplit) {
    gas_a2.define(ba, dm, 1, 1);
    gas_a2.setVal(0.0);
    for (amrex::MFIter mfi(gas_a2); mfi.isValid(); ++mfi) {
      const amrex::Box gbx = amrex::grow(mfi.validbox(), 1);
      auto g = gas_a2.array(mfi);
      auto ee_arr = electrons ? m_state.electronEntropy(lev).const_array(mfi) : amrex::Array4<const Real>{};
      SpeciesConsArrays cp{};
      for (int s = 0; s < num_sp; ++s) cp[s] = m_state.speciesConserved(lev, s).const_array(mfi);
      amrex::ParallelFor(gbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
        Real rho_all = 0.0, gp = 0.0;
        for (int s = 0; s < num_sp; ++s) {
          SpeciesConservedState u = consAt(cp[s], i, j, k, dsel);
          if (!(u.rho > 0.0)) continue;
          const SpeciesPrimitiveState pr = MultifluidState::conservedToPrimitive(u, IdealGasEOS(sp_gamma[s]));
          rho_all += pr.rho;
          gp += sp_gamma[s] * pr.pressure;
        }
        if (electrons) {
          const Real n_e = electronDensityAt(cp, num_sp, sp_qm, i, j, k);
          if (n_e > 0.0) gp += gamma_e * electronPressureFromEntropy(ee_arr(i, j, k, 0), n_e, gamma_e);
        }
        g(i, j, k) = (rho_all > 0.0) ? gp / rho_all : Real(0.0);
      });
    }
  }

  // Coupled dissipation (tulip.coupled_dissipation; user guide, chapter "Collisionally Coupled Species"): the coupling fraction of every species,
  // chi_s = (x / (1 + x))^2, x = nu_s dt / CFL (speciesCouplingRates, ambipolarStsFraction), in every cell (1 ghost cell). The
  // numerical interdiffusion acts over the time a signal crosses a cell, dt / CFL = dx / c_max: a species is coupled at the grid
  // scale when its friction relaxes the drift within that time, whatever the time step
  const bool cdiss = m_coupled_dissipation;
  amrex::MultiFab chi_mf;
  if (cdiss) {
    const Real dt_c = ((lev < static_cast<int>(m_level_dt.size())) ? m_level_dt[lev] : Real(0.0)) / m_cfl;
    chi_mf.define(ba, dm, num_sp, 1);
    chi_mf.setVal(0.0);
    for (amrex::MFIter mfi(chi_mf); mfi.isValid(); ++mfi) {
      const amrex::Box gbx = amrex::grow(mfi.validbox(), 1);
      auto ch = chi_mf.array(mfi);
      SpeciesConsArrays cp{};
      for (int s = 0; s < num_sp; ++s) cp[s] = m_state.speciesConserved(lev, s).const_array(mfi);
      amrex::ParallelFor(gbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
        Real nu[kMaxSpecies];
        speciesCouplingRates(cp, i, j, k, inc, prob_params, nu, dsel);
        for (int s = 0; s < num_sp; ++s) ch(i, j, k, s) = ambipolarStsFraction(nu[s], dt_c);
      });
    }
  }

  // Face arrays shared by the two passes over the boxes: the face densities of every species (Phases B2b, B3) and the
  // increments of the coupled dissipation (Phase B2), which are limited before they are added (positivity limiter, below)
  std::array<amrex::MultiFab, AMREX_SPACEDIM> face_rho_mf, cd_inc;
  for (int d = 0; d < AMREX_SPACEDIM; ++d) {
    const amrex::BoxArray fba = amrex::convert(ba, amrex::IntVect::TheDimensionVector(d));
    if (face_rho) face_rho_mf[d].define(fba, dm, 2 * num_sp, 0);
    if (cdiss) { cd_inc[d].define(fba, dm, NUM_FLUID_VARS * num_sp, 0); cd_inc[d].setVal(0.0); }
  }

  // ---- Pass 1: Phases A, B, B2 (increments) ----
  for (amrex::MFIter mfi(mag_mf); mfi.isValid(); ++mfi) {
    const amrex::Box &vbx = mfi.validbox();
    auto mag_arr = mag_mf.const_array(mfi);
    SpeciesConsArrays cons_ptrs{};
    for (int s = 0; s < num_sp; ++s) {
      cons_ptrs[s] = m_state.speciesConserved(lev, s).const_array(mfi);
    }
    auto bulk_arr = (num_charged > 0) ? ff.bulk.const_array(mfi)
                                      : amrex::Array4<const Real>{};

    for (int d = 0; d < AMREX_SPACEDIM; ++d) {
      const amrex::Box fbx = amrex::surroundingNodes(vbx, d);
      auto flux_arr = ff.flux[d].array(mfi);
      amrex::FArrayBox aux(fbx, 2);
      amrex::Elixir eli_aux = aux.elixir();
      aux.template setVal<amrex::RunOn::Device>(0.0);
      auto aux_arr = aux.array();
      const Direction dir = static_cast<Direction>(d);

      // ---- Phase A: bulk plasma Riemann problem (field, Maxwell stress, magnetic energy) ----
      if (num_charged > 0) {
        amrex::ParallelFor(fbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
          const int di = (d == 0), dj = (d == 1), dk = (d == 2);
          SpeciesPrimitiveState b[4];
          MagneticState m[4];
          for (int q = 0; q < 4; ++q) {
            const int ci = i + (q - 2) * di, cj = j + (q - 2) * dj, ck = k + (q - 2) * dk;
            b[q] = loadBulkState(bulk_arr, ci, cj, ck);
            m[q] = loadMagneticState(mag_arr, ci, cj, ck);
          }
          SpeciesPrimitiveState bulk_right_L, bulk_left_R;
          MagneticState dummy_m, mag_right_L, mag_left_R;
          if (shell) {
            const FaceGeometry fg = mt.face(d, i, j, k);
            if (d == 0) shellBoundaryStencil(b, fg, i, redge);
            fg.states(b, bulk_right_L, bulk_left_R, limiter, p_plm_cnt);
            fg.states(m, mag_right_L, mag_left_R, limiter);
            Vector3 B0{0.0, 0.0, 0.0};
            if (enable_bg_field) ProblemBackgroundField(fg.x.x, fg.x.y, fg.x.z, time, B0, prob_params);
            fg.toFace(bulk_right_L.vx, bulk_right_L.vy, bulk_right_L.vz);
            fg.toFace(bulk_left_R.vx, bulk_left_R.vy, bulk_left_R.vz);
            fg.toFace(mag_right_L.Bx, mag_right_L.By, mag_right_L.Bz);
            fg.toFace(mag_left_R.Bx, mag_left_R.By, mag_left_R.Bz);
            fg.toFace(B0.x, B0.y, B0.z);
            if (d == 0) shellWallStates(bulk_right_L, bulk_left_R, i, redge);
            if (d == 0) shellWallStates(mag_right_L, mag_left_R, i, redge);
            PlasmaFaceResult r = PlasmaRiemann::solve(
                bulk_right_L, bulk_left_R, bulk_arr(i - di, j - dj, k - dk, BulkComp::gamma), bulk_arr(i, j, k, BulkComp::gamma),
                mag_right_L, mag_left_R, Direction::X, ch_speed, B0, gamma_e * bulk_arr(i - di, j - dj, k - dk, BulkComp::p_e),
                gamma_e * bulk_arr(i, j, k, BulkComp::p_e), bulk_arr(i - di, j - dj, k - dk, BulkComp::rho_w),
                bulk_arr(i, j, k, BulkComp::rho_w), bulk_arr(i - di, j - dj, k - dk, BulkComp::gp_w), bulk_arr(i, j, k, BulkComp::gp_w),
                cleaning_energy_flux);
            fg.toCartesian(r.flux_B[BX_INDEX], r.flux_B[BY_INDEX], r.flux_B[BZ_INDEX]);
            fg.toCartesian(r.maxwell[0], r.maxwell[1], r.maxwell[2]);
            for (int c = 0; c < NUM_MAG_VARS; ++c) flux_arr(i, j, k, lay.mag() + c) = r.flux_B[c] * fg.area;
            for (int c = 0; c < 3; ++c) flux_arr(i, j, k, lay.maxwell() + c) = r.maxwell[c] * fg.area;
            flux_arr(i, j, k, lay.poynting()) = r.poynting * fg.area;
            aux_arr(i, j, k, 0) = r.cf_L;
            aux_arr(i, j, k, 1) = r.cf_R;
            return;
          }
          const int fidx = (d == 0) ? i : ((d == 1) ? j : k);
          boundaryAwareFaceStates(b, fidx, bdom_lo[d], bdom_hi[d], bslope[2 * d], bslope[2 * d + 1], d, bulk_right_L, bulk_left_R,
                                  limiter, p_plm_cnt);
          getMagneticFaceValues(m[0], m[1], m[2], dummy_m, mag_right_L, limiter);
          getMagneticFaceValues(m[1], m[2], m[3], mag_left_R, dummy_m, limiter);
          const Real xf = prob_lo[0] + (i + ((d == 0) ? 0.0 : 0.5)) * dx[0];
          const Real yf = cellCoord(prob_lo, dx, 1, j, (d == 1) ? 0.0 : 0.5);
          const Real zf = (AMREX_SPACEDIM == 3)
                              ? (prob_lo[2] + (k + ((d == 2) ? 0.0 : 0.5)) * dx[2])
                              : 0.0;
          Vector3 B0{0.0, 0.0, 0.0};
          if (enable_bg_field) {
            ProblemBackgroundField(xf, yf, zf, time, B0, prob_params);
          }
          const Real gamma_L = bulk_arr(i - di, j - dj, k - dk, BulkComp::gamma);
          const Real gamma_R = bulk_arr(i, j, k, BulkComp::gamma);
          // gamma_e p_e of the adjacent cells: the electron pressure enters the signal speed (ion-acoustic speed) only
          const Real ge_pe_L = gamma_e * bulk_arr(i - di, j - dj, k - dk, BulkComp::p_e);
          const Real ge_pe_R = gamma_e * bulk_arr(i, j, k, BulkComp::p_e);
          const PlasmaFaceResult r = PlasmaRiemann::solve(
              bulk_right_L, bulk_left_R, gamma_L, gamma_R, mag_right_L, mag_left_R, dir,
              ch_speed, B0, ge_pe_L, ge_pe_R,
              bulk_arr(i - di, j - dj, k - dk, BulkComp::rho_w), bulk_arr(i, j, k, BulkComp::rho_w),
              bulk_arr(i - di, j - dj, k - dk, BulkComp::gp_w), bulk_arr(i, j, k, BulkComp::gp_w), cleaning_energy_flux);
          for (int c = 0; c < NUM_MAG_VARS; ++c) flux_arr(i, j, k, lay.mag() + c) = r.flux_B[c];
          for (int c = 0; c < 3; ++c) flux_arr(i, j, k, lay.maxwell() + c) = r.maxwell[c];
          flux_arr(i, j, k, lay.poynting()) = r.poynting;
          aux_arr(i, j, k, 0) = r.cf_L;
          aux_arr(i, j, k, 1) = r.cf_R;
        });
      }

      // ---- Phase B: species fluxes ----
      // (coupled dissipation: per species and face, the dissipative mass flux D_s, the face densities rho_L, rho_R, the mean face
      // velocity (rho_L u_L + rho_R u_R) / (rho_L + rho_R) and specific total energy (E_L + E_R) / (rho_L + rho_R))
      constexpr int kCd = 8;
      amrex::FArrayBox cdfab;
      amrex::Elixir eli_cd;
      if (cdiss) {
        cdfab.resize(fbx, kCd * num_sp);
        eli_cd = cdfab.elixir();
      }
      auto cd_arr = cdiss ? cdfab.array() : amrex::Array4<Real>{};
      // trace species: the densities of every species on both sides of the face (Phase B3)
      auto tr_arr = face_rho ? face_rho_mf[d].array(mfi) : amrex::Array4<Real>{};
      for (int s = 0; s < num_sp; ++s) {
        auto cons_arr = cons_ptrs[s];
        const Real gamma_s = sp_gamma[s];
        // Lorentz split: the neutrals carry their share of the Lorentz force in the fluid step, so their fluxes take the
        // fast speed of the coupled gas as well
        const bool charged_s = (sp_charged[s] != 0) || (lsplit && num_charged > 0);
        const int base = lay.species(s);
        auto gas_arr = psplit ? gas_a2.const_array(mfi) : amrex::Array4<const Real>{};
        const int ips = psplit ? lay.pstress(s) : 0;
        auto rg_arr = balanced ? radial_g.const_array(mfi) : amrex::Array4<const Real>{};
        amrex::ParallelFor(fbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
          const int di = (d == 0), dj = (d == 1), dk = (d == 2);
          IdealGasEOS sp_eos(gamma_s);
          SpeciesPrimitiveState p[4];
          MagneticState m[4];
          for (int q = 0; q < 4; ++q) {
            const int ci = i + (q - 2) * di, cj = j + (q - 2) * dj, ck = k + (q - 2) * dk;
            getPrimAndMag(cons_arr, mag_arr, sp_eos, ci, cj, ck, p[q], m[q], dsel);
          }
          SpeciesPrimitiveState face_right_L, face_left_R;
          const FaceGeometry fg = shell ? mt.face(d, i, j, k) : FaceGeometry{};
          if (shell) {
            if (d == 0) shellBoundaryStencil(p, fg, i, redge);
            fg.states(p, face_right_L, face_left_R, limiter, p_plm_cnt);
            if (balanced && d == 0) {
              const Real rad[4] = {fg.r[0] - fg.hm[0], fg.r[0], fg.r[1], fg.r[1] + fg.hp[1]};
              const Real gr[2] = {rg_arr(i - 1, j, k, s), rg_arr(i, j, k, s)};
              fg.wellBalanced(p, rad, gr, face_right_L, face_left_R, limiter);
            }
            fg.toFace(face_right_L.vx, face_right_L.vy, face_right_L.vz);
            fg.toFace(face_left_R.vx, face_left_R.vy, face_left_R.vz);
            if (d == 0) shellWallStates(face_right_L, face_left_R, i, redge);
          } else {
            const int fidx = (d == 0) ? i : ((d == 1) ? j : k);
            boundaryAwareFaceStates(p, fidx, bdom_lo[d], bdom_hi[d], bslope[2 * d], bslope[2 * d + 1], d, face_right_L, face_left_R,
                                    limiter, p_plm_cnt);
          }
          Real gas_cL = 0.0, gas_cR = 0.0;
          if (psplit) {
            gas_cL = std::sqrt(amrex::max(gas_arr(i - di, j - dj, k - dk), Real(0.0)));
            gas_cR = std::sqrt(amrex::max(gas_arr(i, j, k), Real(0.0)));
          }
          SpeciesFlux sf = PlasmaRiemann::speciesFlux(
              gamma_s, charged_s, face_right_L, face_left_R, shell ? Direction::X : dir, aux_arr(i, j, k, 0),
              aux_arr(i, j, k, 1), gas_cL, gas_cR);
          if (psplit) {
            // the pressure leaves the momentum flux of the species and becomes its pressure stress (assembleRHS gives the sum of
            // the stresses to all species by mass; the stiff step adds the remainder)
            if (shell || d == 0) sf.mom_x_flux -= sf.face_pressure;
            else if (d == 1) sf.mom_y_flux -= sf.face_pressure;
            else sf.mom_z_flux -= sf.face_pressure;
            for (int c = 0; c < 3; ++c) flux_arr(i, j, k, ips + c) = (c == d) ? sf.face_pressure : Real(0.0);
            if (shell) {
              const Real pA = sf.face_pressure * fg.area;
              flux_arr(i, j, k, ips) = pA * fg.n.x;
              flux_arr(i, j, k, ips + 1) = pA * fg.n.y;
              flux_arr(i, j, k, ips + 2) = pA * fg.n.z;
            }
          }
          if (shell) {
            fg.toCartesian(sf.mom_x_flux, sf.mom_y_flux, sf.mom_z_flux);
            sf.mass_flux *= fg.area;
            sf.mom_x_flux *= fg.area;
            sf.mom_y_flux *= fg.area;
            sf.mom_z_flux *= fg.area;
            sf.energy_flux *= fg.area;
            sf.mass_diss *= fg.area;
          }
          if (face_rho) {
            tr_arr(i, j, k, 2 * s) = amrex::max(face_right_L.rho, Real(0.0));
            tr_arr(i, j, k, 2 * s + 1) = amrex::max(face_left_R.rho, Real(0.0));
          }
          flux_arr(i, j, k, base + D_INDEX) = sf.mass_flux;
          flux_arr(i, j, k, base + MX_INDEX) = sf.mom_x_flux;
          flux_arr(i, j, k, base + MY_INDEX) = sf.mom_y_flux;
          flux_arr(i, j, k, base + MZ_INDEX) = sf.mom_z_flux;
          flux_arr(i, j, k, base + ENG_INDEX) = sf.energy_flux;
          if (dual) {
            // internal energy: flux e u with the face velocity of the mass flux of the species (upwind density) and the PLM-limited
            // e on both sides of the face, upwind by that velocity; the work -p div u is added in assembleRHS from the face velocities
            const Real rho_up = (sf.mass_flux >= 0.0) ? face_right_L.rho : face_left_R.rho;
            const Real vnL = (shell || d == 0) ? face_right_L.vx * fg.area : ((d == 1) ? face_right_L.vy : face_right_L.vz);
            const Real vnR = (shell || d == 0) ? face_left_R.vx * fg.area : ((d == 1) ? face_left_R.vy : face_left_R.vz);
            const Real uf = (rho_up > 0.0) ? sf.mass_flux / rho_up : Real(0.5) * (vnL + vnR);
            Real ec[4];
            for (int q = 0; q < 4; ++q) ec[q] = cons_arr(i + (q - 2) * di, j + (q - 2) * dj, k + (q - 2) * dk, DUAL_INDEX);
            const Real eL = shell ? fg.value(0, ec[0], ec[1], ec[2], limiter)
                                  : ec[1] + 0.5 * SlopeLimiter::limit(ec[1] - ec[0], ec[2] - ec[1], limiter);
            const Real eR = shell ? fg.value(1, ec[1], ec[2], ec[3], limiter)
                                  : ec[2] - 0.5 * SlopeLimiter::limit(ec[2] - ec[1], ec[3] - ec[2], limiter);
            const Real e_up = amrex::max((uf >= 0.0) ? eL : eR, Real(0.0));
            flux_arr(i, j, k, base + DUAL_INDEX) = e_up * uf;
            flux_arr(i, j, k, lay.uface(s)) = uf;
          }
          if (cdiss) {
            SpeciesPrimitiveState qL = face_right_L, qR = face_left_R;
            if (shell) {
              fg.toCartesian(qL.vx, qL.vy, qL.vz);
              fg.toCartesian(qR.vx, qR.vy, qR.vz);
            }
            const Real rL = amrex::max(qL.rho, Real(0.0)), rR = amrex::max(qR.rho, Real(0.0));
            const Real inv = (rL + rR > 0.0) ? 1.0 / (rL + rR) : Real(0.0);
            const Real gm1 = gamma_s - 1.0;
            const Real EL = qL.pressure / gm1 + 0.5 * rL * (qL.vx * qL.vx + qL.vy * qL.vy + qL.vz * qL.vz);
            const Real ER = qR.pressure / gm1 + 0.5 * rR * (qR.vx * qR.vx + qR.vy * qR.vy + qR.vz * qR.vz);
            const int o = kCd * s;
            cd_arr(i, j, k, o + 0) = sf.mass_diss;
            cd_arr(i, j, k, o + 1) = rL;
            cd_arr(i, j, k, o + 2) = rR;
            cd_arr(i, j, k, o + 3) = (rL * qL.vx + rR * qR.vx) * inv;
            cd_arr(i, j, k, o + 4) = (rL * qL.vy + rR * qR.vy) * inv;
            cd_arr(i, j, k, o + 5) = (rL * qL.vz + rR * qR.vz) * inv;
            cd_arr(i, j, k, o + 6) = (EL + ER) * inv;
            cd_arr(i, j, k, o + 7) = (qL.pressure + qR.pressure) / gm1 * inv;   // specific internal energy (dual energy)
          }
        });
      }

      // ---- Phase B2: coupled dissipation (tulip.coupled_dissipation; user guide, chapter "Collisionally Coupled Species") ----
      // The dissipative mass flux D_s = S_L S_R (rho_R - rho_L) / (S_R - S_L) of each species interdiffuses coupled species at the
      // acoustic rate wherever the limiter leaves a first-order jump of their densities (boundary cells, extrema), whatever their
      // friction. The coupled part chi_s D_s of every species is pooled, D_c = sum_j chi_j D_j, and given back with the upwind mass
      // fractions of the coupled species, Y_s* = chi_s rho_s* / sum_j chi_j rho_j* (* = the face state upwind of D_c), as single-fluid
      // codes advect species with the mass flux (Larrouturou 1991, J. Comput. Phys. 95, 59): coupled species are then dissipated as
      // one gas, the total mass flux is unchanged, and decoupled species (chi_s -> 0) keep their own dissipation. The mass moved,
      // dm_s = Y_s* D_c - chi_s D_s (sum zero), carries the species' mean face velocity, specific energy and (dual energy) specific internal energy. chi_s is the smaller
      // of the two cells of the face.
      if (cdiss) {
        auto ch = chi_mf.const_array(mfi);
        auto inc_arr = cd_inc[d].array(mfi);
        amrex::ParallelFor(fbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
          const int di = (d == 0), dj = (d == 1), dk = (d == 2);
          Real chi[kMaxSpecies];
          Real Dc = 0.0;
          for (int s = 0; s < num_sp; ++s) {
            chi[s] = amrex::min(ch(i - di, j - dj, k - dk, s), ch(i, j, k, s));
            Dc += chi[s] * cd_arr(i, j, k, kCd * s);
          }
          const int side = (Dc > 0.0) ? 1 : 2;   // D_c > 0: mass moves along +d, the left state is upwind
          Real den = 0.0;
          for (int s = 0; s < num_sp; ++s) den += chi[s] * cd_arr(i, j, k, kCd * s + side);
          if (!(den > 0.0)) return;
          for (int s = 0; s < num_sp; ++s) {
            const int o = kCd * s;
            const Real dmass = chi[s] * cd_arr(i, j, k, o + side) / den * Dc - chi[s] * cd_arr(i, j, k, o);
            if (dmass == 0.0) continue;
            const int b = NUM_FLUID_VARS * s;
            inc_arr(i, j, k, b + D_INDEX) = dmass;
            inc_arr(i, j, k, b + MX_INDEX) = cd_arr(i, j, k, o + 3) * dmass;
            inc_arr(i, j, k, b + MY_INDEX) = cd_arr(i, j, k, o + 4) * dmass;
            inc_arr(i, j, k, b + MZ_INDEX) = cd_arr(i, j, k, o + 5) * dmass;
            inc_arr(i, j, k, b + ENG_INDEX) = cd_arr(i, j, k, o + 6) * dmass;
            if (dual) inc_arr(i, j, k, b + DUAL_INDEX) = cd_arr(i, j, k, o + 7) * dmass;   // its internal energy
          }
        });
      }

    }
  }

  // ---- Positivity limiter of the coupled dissipation (Phase B2) ----
  // The increments dm_s of Phase B2 replace a species' own dissipation by its share of the pooled one; the central part of its
  // HLL flux, (S_R F_L - S_L F_R) / (S_R - S_L), stays. Where the density of a species jumps by orders of magnitude between two
  // cells while the gas density does not (a composition front), that central part carries about half of the rich side's physical
  // flux, which only its own dissipation cancelled: the increment then takes more of the species out of the poor cell than it holds
  // (hydrogen-helium planet in a stellar wind: neutral H emptied below zero at the wind / planetary gas front, 1069 of 1069 cells measured).
  // The increments are limited as the antidiffusive fluxes of flux-corrected transport (Zalesak 1979, J. Comput. Phys. 31, 335):
  // with rho_s^B the density after the fluxes of Phase B alone and Q_s the mass the increments take out of the cell (outgoing
  // increments only), every cell has R_s = min(1, f rho_s^B / Q_s) (0 where rho_s^B <= 0; f = 1/2), and the increments of a face are scaled by
  // one factor theta = min over species of R_s of the cell each increment takes mass from. One factor for all species keeps the
  // pooled mass flux unchanged (the increments sum to zero at every face); every flux stays conservative. A cell then keeps
  // rho_s >= rho_s^B - R_s Q_s >= (1 - f) rho_s^B >= 0 for every species (incoming increments, also limited, are not counted). Generic: no species,
  // network or charge state is named. R of a ghost cell is that of its own box (FillBoundary); outside the level (physical and
  // coarse-fine boundaries) R = 1. dt is the step of the level (m_level_dt); a stage of the Runge-Kutta step adds dt times the flux
  // divergence to a state with the density of this one.
  amrex::MultiFab cd_ratio;
  if (cdiss) {
    const Real dt_l = (lev < static_cast<int>(m_level_dt.size())) ? m_level_dt[lev] : Real(0.0);
    // NUMERICAL: the increments may take at most this fraction of what the own fluxes leave in a cell (1 would let a cell be
    // emptied to round-off, which the floors then repair: 520 cells in the stage-3 test)
    constexpr Real keep = 0.5;
    cd_ratio.define(ba, dm, num_sp, 1);
    cd_ratio.setVal(1.0);
    for (amrex::MFIter mfi(cd_ratio); mfi.isValid(); ++mfi) {
      const amrex::Box &vbx = mfi.validbox();
      auto R = cd_ratio.array(mfi);
      SpeciesConsArrays cp{};
      for (int s = 0; s < num_sp; ++s) cp[s] = m_state.speciesConserved(lev, s).const_array(mfi);
      FaceFluxArrays F{}, I{};
      for (int d = 0; d < AMREX_SPACEDIM; ++d) { F[d] = ff.flux[d].const_array(mfi); I[d] = cd_inc[d].const_array(mfi); }
      amrex::ParallelFor(vbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
        for (int s = 0; s < num_sp; ++s) {
          const int cF = lay.species(s) + D_INDEX, cI = NUM_FLUID_VARS * s + D_INDEX;
          Real div = 0.0, out = 0.0;
          for (int d = 0; d < AMREX_SPACEDIM; ++d) {
            const int di = (d == 0), dj = (d == 1), dk = (d == 2);
            const Real h = shell ? Real(1.0) / mt.invVolume(i, j, k) : dx[d];   // shell: the fluxes contain the face area
            div += (F[d](i + di, j + dj, k + dk, cF) - F[d](i, j, k, cF)) / h;
            out += (amrex::max(I[d](i + di, j + dj, k + dk, cI), Real(0.0)) - amrex::min(I[d](i, j, k, cI), Real(0.0))) / h;
          }
          const Real rho_B = cp[s](i, j, k, D_INDEX) - dt_l * div;
          const Real Q = dt_l * out;
          R(i, j, k, s) = !(rho_B > 0.0) ? Real(0.0) : ((Q > keep * rho_B) ? keep * rho_B / Q : Real(1.0));
        }
      });
    }
    cd_ratio.FillBoundary(geom[lev].periodicity());
    fillShellPanels(cd_ratio, 0, num_sp, std::vector<int>(num_sp, 1));
  }

  // ---- Pass 2: limited Phase B2, Phases B2b, B3, C ----
  for (amrex::MFIter mfi(mag_mf); mfi.isValid(); ++mfi) {
    const amrex::Box &vbx = mfi.validbox();
    SpeciesConsArrays cons_ptrs{};
    for (int s = 0; s < num_sp; ++s) {
      cons_ptrs[s] = m_state.speciesConserved(lev, s).const_array(mfi);
    }
    auto bulk_arr = (num_charged > 0) ? ff.bulk.const_array(mfi)
                                      : amrex::Array4<const Real>{};

    for (int d = 0; d < AMREX_SPACEDIM; ++d) {
      const amrex::Box fbx = amrex::surroundingNodes(vbx, d);
      auto flux_arr = ff.flux[d].array(mfi);
      auto tr_arr = face_rho ? face_rho_mf[d].array(mfi) : amrex::Array4<Real>{};

      if (cdiss) {
        auto inc_arr = cd_inc[d].const_array(mfi);
        auto R = cd_ratio.const_array(mfi);
        amrex::ParallelFor(fbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
          const int di = (d == 0), dj = (d == 1), dk = (d == 2);
          Real theta = 1.0;
          for (int s = 0; s < num_sp; ++s) {
            const Real dmass = inc_arr(i, j, k, NUM_FLUID_VARS * s + D_INDEX);
            if (dmass > 0.0) theta = amrex::min(theta, R(i - di, j - dj, k - dk, s));
            else if (dmass < 0.0) theta = amrex::min(theta, R(i, j, k, s));
          }
          for (int s = 0; s < num_sp; ++s) {
            const int base = lay.species(s);
            for (int c = 0; c < NUM_FLUID_VARS; ++c) flux_arr(i, j, k, base + c) += theta * inc_arr(i, j, k, NUM_FLUID_VARS * s + c);
          }
        });
      }

      // ---- Phase B2b: traces of the cell (tulip.cell_trace; user guide, chapter "Trace Species and Dual Energy") ----
      // A species that is a trace of both cells of the face, with the same partner (cellTracePartners, decided with the cell
      // densities) is advected with the gas it follows: with S its partner set (the traces of that partner and
      // the rest R they follow), the fluxes of S (mass, momentum, energy) are shared by the face mass fractions upwind of the mass
      // flux of S, F_t = X_t F_S, X_t = rho_t / sum_S rho (consistent multi-species advection, Plewa & Mueller 1999); the rest takes
      // the remainder, F_S - sum_t F_t, among its members by their own upwind fractions. The sums over S, hence mass, momentum and
      // energy, are unchanged, and a trace cannot carry more out of a cell than its fraction of the gas that leaves it. Without this
      // a species at 1e-20 - 1e-35 of the gas, whose density changes by orders of magnitude from cell to cell, reconstructs its own
      // face density and flux and is emptied below zero (hydrogen-helium escape, 3D: He+ repaired in 4e4 cells per sub-step). Runs
      // before Phase B3, which shares the flux of a static group among its members. The pressure stresses (pstress) stay with each
      // species.
      if (cell_trace > 0.0) {
        amrex::ParallelFor(fbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
          const int di = (d == 0), dj = (d == 1), dk = (d == 2);
          // a trace of the face: a trace of both cells, with the same partner. Where a species is abundant on either side its own
          // flux is the physical one (it is the gas that flows); deciding on the upwind cell of the total mass flux alone took the
          // outflow of the abundant interior H at a boundary face where wind ions flowed in, with H a trace of the wind ghost cell,
          // and gave it to the ions, which emptied the boundary cell's H+ below zero energy (hydrogen-helium planet in a stellar wind).
          Real rc[kMaxSpecies];
          int code[kMaxSpecies], code_r[kMaxSpecies];
          for (int s = 0; s < num_sp; ++s) rc[s] = amrex::max(cons_ptrs[s](i - di, j - dj, k - dk, D_INDEX), Real(0.0));
          if (cellTracePartners(num_sp, rc, nullptr, trace_groups, cell_trace, code) == 0) return;
          for (int s = 0; s < num_sp; ++s) rc[s] = amrex::max(cons_ptrs[s](i, j, k, D_INDEX), Real(0.0));
          if (cellTracePartners(num_sp, rc, nullptr, trace_groups, cell_trace, code_r) == 0) return;
          int n_face = 0;
          for (int s = 0; s < num_sp; ++s) {
            if (code[s] != code_r[s]) code[s] = kCellTraceNone;
            n_face += (code[s] != kCellTraceNone);
          }
          if (n_face == 0) return;
          for (int p = kCellTraceNeutral; p <= kCellTraceWhole; ++p) {
            int n_t = 0;
            for (int s = 0; s < num_sp; ++s) n_t += (code[s] == p);
            if (n_t == 0) continue;
            Real FS[NUM_FLUID_VARS], FR[NUM_FLUID_VARS];
            for (int c = 0; c < NUM_FLUID_VARS; ++c) { FS[c] = 0.0; FR[c] = 0.0; }
            for (int s = 0; s < num_sp; ++s) {
              const bool inT = (code[s] == p), inR = inCellTraceRest(s, p, code, trace_groups);
              if (!inT && !inR) continue;
              for (int c = 0; c < NUM_FLUID_VARS; ++c) {
                FS[c] += flux_arr(i, j, k, lay.species(s) + c);
                if (inR) FR[c] += flux_arr(i, j, k, lay.species(s) + c);
              }
            }
            // face densities upwind of the mass flux of S (the mean of the two sides where it vanishes)
            auto face_rho_of = [&](int s) -> Real {
              const Real rl = tr_arr(i, j, k, 2 * s), rr = tr_arr(i, j, k, 2 * s + 1);
              return (FS[D_INDEX] > 0.0) ? rl : ((FS[D_INDEX] < 0.0) ? rr : Real(0.5) * (rl + rr));
            };
            Real rS = 0.0, rRf = 0.0;
            for (int s = 0; s < num_sp; ++s) {
              const bool inT = (code[s] == p), inR = inCellTraceRest(s, p, code, trace_groups);
              if (inT || inR) rS += face_rho_of(s);
              if (inR) rRf += face_rho_of(s);
            }
            if (!(rS > 0.0) || !(rRf > 0.0)) continue;
            Real FT[NUM_FLUID_VARS];
            for (int c = 0; c < NUM_FLUID_VARS; ++c) FT[c] = 0.0;
            for (int s = 0; s < num_sp; ++s) {
              if (code[s] != p) continue;
              const Real x = face_rho_of(s) / rS;
              for (int c = 0; c < NUM_FLUID_VARS; ++c) {
                const Real f = x * FS[c];
                flux_arr(i, j, k, lay.species(s) + c) = f;
                FT[c] += f;
              }
              if (dual) flux_arr(i, j, k, lay.uface(s)) = FS[D_INDEX] / rS;   // the face velocity of the gas it moves with
            }
            // the rest takes the remainder F_S - F_T: its change is shared among its members by their upwind face fractions
            for (int s = 0; s < num_sp; ++s) {
              if (!inCellTraceRest(s, p, code, trace_groups)) continue;
              const Real w = face_rho_of(s) / rRf;
              for (int c = 0; c < NUM_FLUID_VARS; ++c) flux_arr(i, j, k, lay.species(s) + c) += w * ((FS[c] - FT[c]) - FR[c]);
            }
          }
        });
      }

      // ---- Phase B3: trace species (user guide, chapter "Trace Species and Dual Energy") ----
      // The members of a group (a parent fluid and its traces) are one fluid. The fluxes of the group, the sums of the fluxes of its
      // members (mass, momentum, energy), are given back to the members with the mass fractions of the face state upwind of the mass
      // flux of the group, X_j = rho_j / sum_k rho_k (consistent multi-species advection, Plewa & Mueller 1999, A&A 342, 179): the
      // fractions stay between 0 and 1 and sum to 1, so a trace cannot take a velocity or a flux of its own. The sums, hence the
      // conservation of mass, momentum and energy of the group, are unchanged. Where the mass flux of the group vanishes the mean of
      // the two sides is used. The pressure stresses of the pressure split (pstress) stay with each member.
      if (trace_groups.any) {
        amrex::ParallelFor(fbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
          for (int f = 0; f < num_sp; ++f) {
            if (trace_groups.size[f] < 2) continue;
            Real F[NUM_FLUID_VARS] = {0.0, 0.0, 0.0, 0.0, 0.0};
            Real rL = 0.0, rR = 0.0;
            for (int j2 = 0; j2 < num_sp; ++j2) {
              if (trace_groups.root[j2] != f) continue;
              for (int c = 0; c < NUM_FLUID_VARS; ++c) F[c] += flux_arr(i, j, k, lay.species(j2) + c);
              rL += tr_arr(i, j, k, 2 * j2);
              rR += tr_arr(i, j, k, 2 * j2 + 1);
            }
            for (int j2 = 0; j2 < num_sp; ++j2) {
              if (trace_groups.root[j2] != f) continue;
              const Real xL = (rL > 0.0) ? tr_arr(i, j, k, 2 * j2) / rL : Real(0.0);
              const Real xR = (rR > 0.0) ? tr_arr(i, j, k, 2 * j2 + 1) / rR : Real(0.0);
              const Real x = (F[D_INDEX] > 0.0) ? xL : ((F[D_INDEX] < 0.0) ? xR : Real(0.5) * (xL + xR));
              for (int c = 0; c < NUM_FLUID_VARS; ++c) flux_arr(i, j, k, lay.species(j2) + c) = x * F[c];
              if (dual) {
                // the members move with the velocity of the mass flux of the group
                const Real rup = (F[D_INDEX] >= 0.0) ? rL : rR;
                if (rup > 0.0) flux_arr(i, j, k, lay.uface(j2)) = F[D_INDEX] / rup;
              }
            }
          }
        });
      }

      // ---- Phase C: electron fluxes (after the species mass fluxes, which define the electron number flux) ----
      if (electrons) {
        // face p_e: on the diagonal of the plasma stress (distributed with f_s), or, with the ambipolar split, of its own stress
        // p_e I (distributed by mass in the fluid step; refluxed and reflux-corrected like every flux)
        const int e_comp = lay.electron(), h_comp = lay.enthalpy(), m_comp = (split ? lay.pe() : lay.maxwell()) + d;
        const Real enth = gamma_e / (gamma_e - 1.0);
        amrex::ParallelFor(fbx, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
          const int di = (d == 0), dj = (d == 1), dk = (d == 2);
          // Electron number flux F_ne = sum_s (Z_s / m_s) F_rho,s
          Real F_ne = 0.0;
          for (int s = 0; s < num_sp; ++s) {
            if (sp_qm[s] > 0.0) F_ne += sp_qm[s] * flux_arr(i, j, k, lay.species(s) + D_INDEX);
          }
          // PLM-limited adiabat K_e and temperature T_e on both sides of the face (stencil i-2 .. i+1), upwind by F_ne
          const FaceGeometry fg = shell ? mt.face(d, i, j, k) : FaceGeometry{};
          Real Kc[4], Tc[4];
          for (int q = 0; q < 4; ++q) {
            const int ci = i + (q - 2) * di, cj = j + (q - 2) * dj, ck = k + (q - 2) * dk;
            Kc[q] = bulk_arr(ci, cj, ck, BulkComp::K_e);
            Tc[q] = bulk_arr(ci, cj, ck, BulkComp::T_e);
          }
          const Real K_L = shell ? fg.value(0, Kc[0], Kc[1], Kc[2], limiter)
                                 : Kc[1] + 0.5 * SlopeLimiter::limit(Kc[1] - Kc[0], Kc[2] - Kc[1], limiter);
          const Real K_R = shell ? fg.value(1, Kc[1], Kc[2], Kc[3], limiter)
                                 : Kc[2] - 0.5 * SlopeLimiter::limit(Kc[2] - Kc[1], Kc[3] - Kc[2], limiter);
          const Real T_L = shell ? fg.value(0, Tc[0], Tc[1], Tc[2], limiter)
                                 : Tc[1] + 0.5 * SlopeLimiter::limit(Tc[1] - Tc[0], Tc[2] - Tc[1], limiter);
          const Real T_R = shell ? fg.value(1, Tc[1], Tc[2], Tc[3], limiter)
                                 : Tc[2] - 0.5 * SlopeLimiter::limit(Tc[2] - Tc[1], Tc[3] - Tc[2], limiter);
          const Real K_up = (F_ne >= 0.0) ? K_L : K_R;
          const Real T_up = (F_ne >= 0.0) ? T_L : T_R;
          flux_arr(i, j, k, e_comp) = K_up * F_ne;          // entropy flux
          flux_arr(i, j, k, h_comp) = enth * T_up * F_ne;   // enthalpy flux (e_e + p_e) u_e
          // Ambipolar force: p_e,f = mean of the two adjacent cells on the diagonal of a momentum flux (at a physical boundary the
          // ghost cell holds the boundary condition)
          const Real pe_f = 0.5 * (bulk_arr(i - di, j - dj, k - dk, BulkComp::p_e) + bulk_arr(i, j, k, BulkComp::p_e));
          if (shell) {
            flux_arr(i, j, k, m_comp - d) += pe_f * fg.area * fg.n.x;
            flux_arr(i, j, k, m_comp - d + 1) += pe_f * fg.area * fg.n.y;
            flux_arr(i, j, k, m_comp - d + 2) += pe_f * fg.area * fg.n.z;
          } else {
            flux_arr(i, j, k, m_comp) += pe_f;
          }
        });
      }
    }
  }

  amrex::Gpu::streamSynchronize();
  matchShellFluxes(ff);   // shell: one flux through every face on the seam of two panels

  if (m_warnings) {
    int total_plm_fallback = 0;
    amrex::Gpu::copy(amrex::Gpu::deviceToHost, plm_fallback_cnt.begin(),
                     plm_fallback_cnt.end(), &total_plm_fallback);
    amrex::ParallelDescriptor::ReduceIntSum(total_plm_fallback);
    if (total_plm_fallback > 0) {
      amrex::Print(warningStream()) << "[TULIP WARNING] PLM PCM fallback triggered in "
                        "computeFaceFluxes on Level "
                     << lev << " (" << total_plm_fallback
                     << " face reconstructions) at t=" << time << "\n";
    }
  }
}

/**
 * @brief Conservative coarse-fine coupling ("refluxing").
 *
 * All levels advance with the same dt and the same Runge-Kutta stages (no subcycling), so the
 * AMReX flux-register bookkeeping reduces to replacing, in every stage and for every flux
 * component, the flux of each coarse face that coincides with fine faces by the area average of
 * those fine fluxes. Levels are processed from the finest down so corrections cascade through
 * three or more levels. After this step, each coarse cell adjacent to a refined region sees
 * exactly the flux the fine cells used, so the discrete update conserves mass, momentum and
 * energy across coarse-fine interfaces.
 */
void AmrMultifluidSolver::refluxFaceFluxes(amrex::Vector<FaceFluxData> &ffs) {
  for (int lev = finest_level; lev >= 1; --lev) {
    amrex::Array<const amrex::MultiFab *, AMREX_SPACEDIM> fine;
    amrex::Array<amrex::MultiFab *, AMREX_SPACEDIM> crse;
    for (int d = 0; d < AMREX_SPACEDIM; ++d) {
      fine[d] = &ffs[lev].flux[d];
      crse[d] = &ffs[lev - 1].flux[d];
    }
    amrex::average_down_faces(fine, crse, refRatio(lev - 1), geom[lev - 1]);
  }
}

// =============================================================================
// RHS assembly
// =============================================================================

/**
 * @brief Assembles RHS = -div(F) + S on level lev from the (refluxed) face fluxes.
 *
 * - species and field: -div of the stored fluxes
 * - rhs_etot (split build, if requested): d/dt of the total energy sum_s E_s + e_e + B^2/2 =
 *   sum_s -div F_E,s - div F_poynting - div F_enthalpy,e + (non-Lorentz energy sources)
 * - non-stiff sources (gravity, body forces, absorbing layer, ...)
 * - split build: Lorentz and ambipolar force of each ion f_s * (-div M_plasma), M_plasma = Maxwell stress + p_e I,
 *   and their work u_s . f_s (-div M_plasma)
 * - electron entropy density: -div(K_e F_ne) (adiabatic; the stiff step adds heating and exchange)
 */
void AmrMultifluidSolver::assembleRHS(int lev, Real time, Real dt, FaceFluxData &ff,
                                      amrex::Vector<amrex::MultiFab> &rhs_species,
                                      amrex::MultiFab &rhs_mag, amrex::MultiFab *rhs_ee,
                                      amrex::MultiFab *rhs_etot,
                                      amrex::MultiFab *shock_flag) {
  const auto dx = geom[lev].CellSizeArray();
  const auto prob_lo = geom[lev].ProbLoArray();
  const CellMetric mt = cellMetric(lev);
  const bool shell = mt.on;
  const int num_sp = m_state.registry().numSpecies();
  const FluxLayout lay = fluxLayout();
  const auto &mag_mf = m_state.magneticField(lev);
  const bool enable_bg_field = m_physics_config.enable_background_field;
  const ProblemParams prob_params = m_prob_params;

  for (int s = 0; s < num_sp; ++s) rhs_species[s].setVal(0.0);
  rhs_mag.setVal(0.0);
  if (rhs_ee) rhs_ee->setVal(0.0);
  if (rhs_etot) rhs_etot->setVal(0.0);

  amrex::GpuArray<Real, kMaxSpecies> sp_qm{};
  amrex::GpuArray<int, kMaxSpecies> sp_charged{};
  int num_charged = 0;
  for (int s = 0; s < num_sp; ++s) {
    const auto &sp = m_state.registry().getSpecies(s);
    sp_qm[s] = sp.q_over_m;
    sp_charged[s] = sp.is_charged ? 1 : 0;
    if (sp.is_charged) ++num_charged;
  }

  // ---- 1. Flux divergences ----
  for (amrex::MFIter mfi(mag_mf); mfi.isValid(); ++mfi) {
    const amrex::Box &box = mfi.validbox();
    FaceFluxArrays F{};
    for (int d = 0; d < AMREX_SPACEDIM; ++d) F[d] = ff.flux[d].const_array(mfi);

    for (int s = 0; s < num_sp; ++s) {
      auto rhs_arr = rhs_species[s].array(mfi);
      const int base = lay.species(s);
      amrex::ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
        for (int c = 0; c < NUM_FLUID_VARS; ++c) {
          rhs_arr(i, j, k, c) = -fluxDivergence(F, base + c, i, j, k, mt);
        }
      });
      if (m_dual_energy) {
        // dual energy: d_t e = -div(e u) - p div u; the first term is the flux divergence above, the work term uses the pressure
        // of the cell (thermalEnergy, Floors.H: from the advanced e where E - rho u^2 / 2 is round-off) and the divergence of
        // the face velocities of the species
        const auto cons_a = m_state.speciesConserved(lev, s).const_array(mfi);
        const int iuf = lay.uface(s);
        const Real gm1 = m_state.registry().getSpecies(s).eos->gamma() - 1.0;
        const Real dsel_w = m_dual_select;
        amrex::ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
          const Real r = cons_a(i, j, k, D_INDEX);
          if (!(r > 0.0)) return;
          const Real ke = 0.5 * (cons_a(i, j, k, MX_INDEX) * cons_a(i, j, k, MX_INDEX) + cons_a(i, j, k, MY_INDEX) * cons_a(i, j, k, MY_INDEX) +
                                 cons_a(i, j, k, MZ_INDEX) * cons_a(i, j, k, MZ_INDEX)) / r;
          const Real p = amrex::max(gm1 * thermalEnergy(cons_a(i, j, k, ENG_INDEX), ke, cons_a(i, j, k, DUAL_INDEX), dsel_w), Real(0.0));
          rhs_arr(i, j, k, DUAL_INDEX) -= p * fluxDivergence(F, iuf, i, j, k, mt);
        });
      }
    }

    auto rhs_mag_arr = rhs_mag.array(mfi);
    amrex::ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
      for (int c = 0; c < NUM_MAG_VARS; ++c) {
        rhs_mag_arr(i, j, k, c) = -fluxDivergence(F, lay.mag() + c, i, j, k, mt);
      }
    });

    // Electron entropy density: d_t S_e = -div(K_e F_ne) (adiabatic electrons; heating enters through the stiff step)
    if (rhs_ee) {
      auto rhs_ee_arr = rhs_ee->array(mfi);
      const int e_comp = lay.electron();
      amrex::ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
        rhs_ee_arr(i, j, k, 0) = -fluxDivergence(F, e_comp, i, j, k, mt);
      });
    }

    if (rhs_etot) {
      auto etot_arr = rhs_etot->array(mfi);
      const bool electrons = m_electrons_evolved;
      const bool glm_in_field = m_glm_energy_in_field;
      auto mag_cur = mag_mf.const_array(mfi);
      amrex::ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
        Real r = -fluxDivergence(F, lay.poynting(), i, j, k, mt);
        for (int s = 0; s < num_sp; ++s) {
          r -= fluxDivergence(F, lay.species(s) + ENG_INDEX, i, j, k, mt);
        }
        if (electrons) r -= fluxDivergence(F, lay.enthalpy(), i, j, k, mt); // electron enthalpy flux (e_e + p_e) u_e
        if (glm_in_field) {
          // tulip.glm_energy = field: the face flux of B1_d along d is psi alone (the induction flux u_d B_d - B_d u_d vanishes),
          // so B1_d (-d_d psi_face) is the change of B1^2/2 by the cleaning; in the target it is not returned as heat
          if (shell) {
            // psi A of every face from the normal component of the stored flux of B1 (flux of B1_n along n: psi)
            for (int d = 0; d < 3; ++d) {
              for (int side = 0; side < 2; ++side) {
                const int fi = i + (d == 0) * side, fj = j + (d == 1) * side, fk = k + (d == 2) * side;
                const FaceGeometry fg = mt.face(d, fi, fj, fk);
                const Real psiA = F[d](fi, fj, fk, lay.mag()) * fg.n.x + F[d](fi, fj, fk, lay.mag() + 1) * fg.n.y +
                                  F[d](fi, fj, fk, lay.mag() + 2) * fg.n.z;
                const Real Bn = mag_cur(i, j, k, BX_INDEX) * fg.n.x + mag_cur(i, j, k, BY_INDEX) * fg.n.y + mag_cur(i, j, k, BZ_INDEX) * fg.n.z;
                r -= (side ? 1.0 : -1.0) * psiA * Bn * mt.invVolume(i, j, k);
              }
            }
          }
          for (int d = 0; d < (shell ? 0 : AMREX_SPACEDIM); ++d) {
            const int di = (d == 0), dj = (d == 1), dk = (d == 2);
            r -= mag_cur(i, j, k, BX_INDEX + d) *
                 (F[d](i + di, j + dj, k + dk, lay.mag() + d) - F[d](i, j, k, lay.mag() + d)) / dx[d];
          }
        }
        etot_arr(i, j, k) = r;
      });
    }
  }

  // ---- 2. Non-stiff physical sources (gravity, body forces, absorbing layer, ...) ----
  // The sources are virtual host objects: this cell loop runs on the host (GPU builds: managed memory, after the kernels above)
  if (m_source_manager.numNonStiffSources() > 0) {
    amrex::Gpu::streamSynchronize();
    bool has_flags =
        (lev < static_cast<int>(m_cell_flags.size()) && m_cell_flags[lev].nComp() > 0 &&
         m_cell_flags[lev].boxArray() == mag_mf.boxArray() &&
         m_cell_flags[lev].DistributionMap() == mag_mf.DistributionMap());
    const bool check_obs = hasExcludedCells();
    for (amrex::MFIter mfi(mag_mf); mfi.isValid(); ++mfi) {
      const auto &box = mfi.validbox();
      const auto lo = box.smallEnd();
      const auto hi = box.bigEnd();

      std::vector<amrex::Array4<const Real>> cons_ptrs(num_sp);
      std::vector<amrex::Array4<Real>> rhs_ptrs(num_sp);
      for (int s = 0; s < num_sp; ++s) {
        cons_ptrs[s] = m_state.speciesConserved(lev, s).const_array(mfi);
        rhs_ptrs[s] = rhs_species[s].array(mfi);
      }
      auto mag_arr = mag_mf.const_array(mfi);
      auto flag_arr = has_flags ? m_cell_flags[lev].const_array(mfi)
                                : amrex::Array4<const int>{};
      amrex::Array4<Real> etot_arr = rhs_etot ? rhs_etot->array(mfi) : amrex::Array4<Real>{};
      auto mag_rhs = rhs_mag.array(mfi);
      const bool field_evolved = (num_charged > 0);
      amrex::Array4<const Real> ee_cur = rhs_ee ? m_state.electronEntropy(lev).const_array(mfi) : amrex::Array4<const Real>{};
      amrex::Array4<Real> ee_rhs = rhs_ee ? rhs_ee->array(mfi) : amrex::Array4<Real>{};

      std::vector<Real> sp_rho(num_sp);
      std::vector<Vector3> sp_vel(num_sp);
      std::vector<Real> sp_pres(num_sp);
      MultifluidSource total_source(num_sp);
      // generic force split (tulip.pressure_split, user guide, chapter "Collisionally Coupled Species"): the momentum sources of the species
      // forces are given by mass, w_s sum_j F_j, and the work of the remainder F_s - w_s sum_j F_j is withheld for the stiff steps
      const bool fsplit = m_pressure_split && m_source_manager.hasSpeciesForces();
      MultifluidSource force_source(num_sp);
      amrex::Array4<Real> wwork_src = fsplit ? m_ambipolar_work[lev].array(mfi) : amrex::Array4<Real>{};

      // spherical shell: the forces on the covered cells cut by the interface are needed (accumulateGapSource); their right-hand side is reset
      std::set<std::array<int, 3>> gap_cells;
#if (AMREX_SPACEDIM == 3)
      if (!m_is_shell && m_coupling.r_interface > 0.0) {
        refreshGap(lev);
        for (const auto &c : m_coupling.gap[lev].cells) if (c.box == mfi.index() && c.w > 0.0) gap_cells.insert({c.i, c.j, c.k});
      }
#endif

      const int k_lo = (AMREX_SPACEDIM == 3) ? lo[2] : 0;
      const int k_hi = (AMREX_SPACEDIM == 3) ? hi[2] : 0;

      for (int k = k_lo; k <= k_hi; ++k) {
        for (int j = (AMREX_SPACEDIM >= 2 ? lo[AMREX_SPACEDIM >= 2 ? 1 : 0] : 0); j <= (AMREX_SPACEDIM >= 2 ? hi[AMREX_SPACEDIM >= 2 ? 1 : 0] : 0); ++j) {
          for (int i = lo[0]; i <= hi[0]; ++i) {
            Real x, y, z;
            mt.center(i, j, k, x, y, z);

            const bool cut = !gap_cells.empty() && gap_cells.count({i, j, k}) > 0;
            if (!cut && has_flags && (flag_arr(i, j, k) & CellFlags::InternalBoundary)) continue;
            if (!cut && check_obs) {
              ObstacleState obs_chk;
              if (excludedCell(mt, x, y, z, time, 0, obs_chk, prob_params)) continue;
            }

            MagneticState mag_st = loadMagneticState(mag_arr, i, j, k);

            for (int s = 0; s < num_sp; ++s) {
              const auto &sp = m_state.registry().getSpecies(s);
              SpeciesConservedState c_st;
              c_st.rho = cons_ptrs[s](i, j, k, D_INDEX);
              c_st.mx = cons_ptrs[s](i, j, k, MX_INDEX);
              c_st.my = cons_ptrs[s](i, j, k, MY_INDEX);
              c_st.mz = cons_ptrs[s](i, j, k, MZ_INDEX);
              c_st.energy = cons_ptrs[s](i, j, k, ENG_INDEX);
              if (m_dual_energy) {   // dual energy (thermalEnergy, Floors.H)
                c_st.eint = cons_ptrs[s](i, j, k, DUAL_INDEX);
                c_st.dual_select = m_dual_select;
              }

              SpeciesPrimitiveState p_st = MultifluidState::conservedToPrimitive(c_st, *sp.eos);
              sp_rho[s] = p_st.rho;
              sp_vel[s] = Vector3{p_st.vx, p_st.vy, p_st.vz};
              sp_pres[s] = p_st.pressure;
            }

            total_source.electron_entropy = rhs_ee ? ee_cur(i, j, k, 0) : Real(0.0);
            m_source_manager.computeSourcesSpatial(
                m_state.registry(), sp_rho.data(), sp_vel.data(),
                sp_pres.data(), mag_st, total_source, x, y, z, time, dt);

            Real e_src_total = 0.0;
            for (int s = 0; s < num_sp; ++s) {
              rhs_ptrs[s](i, j, k, D_INDEX) += total_source.species[s].mass;
              rhs_ptrs[s](i, j, k, MX_INDEX) += total_source.species[s].momentum.x;
              rhs_ptrs[s](i, j, k, MY_INDEX) += total_source.species[s].momentum.y;
              rhs_ptrs[s](i, j, k, MZ_INDEX) += total_source.species[s].momentum.z;
              rhs_ptrs[s](i, j, k, ENG_INDEX) += total_source.species[s].energy;
              e_src_total += total_source.species[s].energy;
              if (m_dual_energy) {
                // dual energy: the rate of change of e = E - m^2 / (2 rho) that the sources cause,
                // S_E - u . S_m + (u^2 / 2) S_rho (zero for the work of a force, the heating of a source otherwise)
                const auto &src = total_source.species[s];
                const Vector3 &u = sp_vel[s];
                rhs_ptrs[s](i, j, k, DUAL_INDEX) += src.energy - (u.x * src.momentum.x + u.y * src.momentum.y + u.z * src.momentum.z) +
                                                    0.5 * (u.x * u.x + u.y * u.y + u.z * u.z) * src.mass;
              }
            }
            if (field_evolved) {
              // sources that act on the field (absorbing layer): B1 and psi, and the change of B1^2/2 in the total energy
              const MagneticState &fr = total_source.field_rate;
              mag_rhs(i, j, k, BX_INDEX) += fr.Bx;
              mag_rhs(i, j, k, BY_INDEX) += fr.By;
              mag_rhs(i, j, k, BZ_INDEX) += fr.Bz;
              mag_rhs(i, j, k, PSI_INDEX) += fr.psi;
              e_src_total += mag_st.Bx * fr.Bx + mag_st.By * fr.By + mag_st.Bz * fr.Bz;
            }
            if (rhs_ee) {
              // sources acting on the electrons: S_e rate, and the corresponding rate of e_e = S_e n_e^(gamma_e - 1)/(gamma_e - 1)
              // (including the change of n_e through the species mass sources) for the total energy
              const Real gamma_e = m_gamma_e;
              ee_rhs(i, j, k, 0) += total_source.electron_entropy_rate;
              Real n_e = 0.0, dn_e = 0.0;
              for (int s = 0; s < num_sp; ++s) {
                const auto &sp = m_state.registry().getSpecies(s);
                const Real rho = cons_ptrs[s](i, j, k, D_INDEX);
                if (sp.q_over_m > 0.0 && rho > 0.0) n_e += sp.q_over_m * rho;
                dn_e += sp.q_over_m * total_source.species[s].mass;
              }
              if (n_e > 0.0) {
                e_src_total += std::pow(n_e, gamma_e - 1.0) / (gamma_e - 1.0) * total_source.electron_entropy_rate +
                               ee_cur(i, j, k, 0) * std::pow(n_e, gamma_e - 2.0) * dn_e;
              }
            }
            if (rhs_etot) etot_arr(i, j, k) += e_src_total;
            if (fsplit) {
              force_source.electron_entropy = total_source.electron_entropy;
              m_source_manager.computeSourcesSpatial(m_state.registry(), sp_rho.data(), sp_vel.data(), sp_pres.data(), mag_st,
                                                     force_source, x, y, z, time, dt, /*forces_only=*/true);
              Real rho_all = 0.0, Ft[3] = {0.0, 0.0, 0.0};
              for (int s = 0; s < num_sp; ++s) {
                if (!(sp_rho[s] > 0.0)) continue;
                rho_all += sp_rho[s];
                Ft[0] += force_source.species[s].momentum.x;
                Ft[1] += force_source.species[s].momentum.y;
                Ft[2] += force_source.species[s].momentum.z;
              }
              if (rho_all > 0.0) {
                Real dwork = 0.0;
                for (int s = 0; s < num_sp; ++s) {
                  if (!(sp_rho[s] > 0.0)) continue;
                  const Real ws = sp_rho[s] / rho_all;
                  const Real G[3] = {force_source.species[s].momentum.x - ws * Ft[0], force_source.species[s].momentum.y - ws * Ft[1],
                                     force_source.species[s].momentum.z - ws * Ft[2]};
                  rhs_ptrs[s](i, j, k, MX_INDEX) -= G[0];
                  rhs_ptrs[s](i, j, k, MY_INDEX) -= G[1];
                  rhs_ptrs[s](i, j, k, MZ_INDEX) -= G[2];
                  const Real wrem = sp_vel[s].x * G[0] + sp_vel[s].y * G[1] + sp_vel[s].z * G[2];
                  rhs_ptrs[s](i, j, k, ENG_INDEX) -= wrem;
                  dwork += wrem;
                }
                if (rhs_etot) etot_arr(i, j, k) -= dwork;
                wwork_src(i, j, k, 0) += 0.5 * dt * dwork;
              }
            }
          }
        }
      }
    }
  }

  // ---- 2b. Spherical shell: well-balanced radial force (CellMetric.H) ----
  // The faces hold the hydrostatic pressure profile of the cell; the radial force that balances exactly its flux divergence,
  // f = ((p_b - p) b^2 - (p_a - p) a^2) 3 / (b^3 - a^3) (a, b: radii of the two radial faces), takes the place of rho g_r. The difference
  // delta_s goes to the momentum and its work to the energies; under the pressure split it is a part of the pressure force A_s (3b).
  amrex::MultiFab delta_g;
  if (shell && m_shell_well_balanced) {
    computeRadialAcceleration(lev, time, delta_g);
    const bool psplit = m_pressure_split;
    const Real dsel_g = dualSelect();
    for (amrex::MFIter mfi(mag_mf); mfi.isValid(); ++mfi) {
      auto dg = delta_g.array(mfi);
      auto etot_arr = rhs_etot ? rhs_etot->array(mfi) : amrex::Array4<Real>{};
      const bool has_etot = (rhs_etot != nullptr);
      for (int s = 0; s < num_sp; ++s) {
        auto c = m_state.speciesConserved(lev, s).const_array(mfi);
        auto rh = rhs_species[s].array(mfi);
        const Real gam = m_state.registry().getSpecies(s).eos->gamma();
        amrex::ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) {
          const Real gr = dg(i, j, k, s);
          dg(i, j, k, s) = 0.0;
          const SpeciesConservedState u = consAt(c, i, j, k, dsel_g);
          if (!(gr < 0.0) || !(u.rho > 0.0)) return;
          const SpeciesPrimitiveState q = MultifluidState::conservedToPrimitive(u, IdealGasEOS(gam));
          if (!(q.pressure > 0.0)) return;
          const Real f = mt.balancedForce(i, gr, q.rho, q.pressure) - q.rho * gr;
          dg(i, j, k, s) = f;
          const Vector3 er = mt.radial(i, j, k);
          const Real w = f * (q.vx * er.x + q.vy * er.y + q.vz * er.z);
          if (!psplit) {
            rh(i, j, k, MX_INDEX) += f * er.x;
            rh(i, j, k, MY_INDEX) += f * er.y;
            rh(i, j, k, MZ_INDEX) += f * er.z;
          }
          rh(i, j, k, ENG_INDEX) += w;
          if (has_etot) etot_arr(i, j, k) += w;
        });
      }
    }
  }
  const bool balanced = delta_g.ok();

  // ---- 3. Split formulation: Lorentz force and ambipolar force of every ion species ----
  // F_s = f_s (J x B - grad p_e) = f_s (-div M_plasma), with f_s = Z_s n_s / n_e = (q/m)_s rho_s / sum_j (q/m)_j rho_j.
  // M_plasma is the Maxwell stress plus, with evolved electrons, the electron pressure p_e on its diagonal (the face flux
  // stored by computeFaceFluxes). The (shared) stress divergence is evaluated once per cell and distributed with
  // sum_s f_s = 1, so total momentum is conserved exactly and no spurious -M . grad(f_s) force exists. The work
  // f_s u_s . (-div M_plasma) is added to the species energies.
  // Ambipolar split (evolved electrons, at least two species): the ambipolar part F_a = -grad p_e (the divergence of the face p_e of
  // its own stress components, the mean of the two adjacent cells: the central difference of the cell p_e, or, on a coarse face next
  // to a finer level, the refluxed fine value) is given here to ALL species by mass,
  // w_s = rho_s / rho (neutrals included), so that the whole gas receives the same, bounded acceleration F_a / rho; the remainder
  // (f_s - w_s) F_a (f_s = 0 for a neutral), which sums to zero over the species of the cell, is a stiff source integrated
  // together with the collisions (AmbipolarSplitSource). An explicit f_s F_a would accelerate an ion by Z_s grad(p_e) / (n_e m_s),
  // whatever its density and whatever the neutral gas it is collisionally locked to, far beyond what the collisions allow within a
  // step (a trace ion, or a weakly ionized plasma). Keeping p_e out of the Maxwell stress guarantees that no part of it, the refluxed
  // part included, reaches the ions with f_s here. The total energy that the energy correction compares with is reduced by the work
  // of the remainder, sum_s (f_s - w_s) u_s . F_a, and that work is withheld (m_ambipolar_work, weight dt / 2 per stage of the SSP-RK2
  // step) for the stiff half steps, which inject exactly this energy (prepareAmbipolarStiff).
  // Lorentz split (tulip.lorentz_split): the Lorentz force -div M is given by mass, w_s, in the same way; the remainder
  // (f_s - w_s) J x B and its work go to the stiff step with that of the ambipolar force (one force, one work balance).
  if (num_charged > 0) {
    // the same condition as in computeFaceFluxes, which put p_e into the split's own stress components
    const bool split = m_ambipolar_split;
    const bool lsplit = m_lorentz_split;
    const bool any_split = split || lsplit;
    if (any_split && !((lev < static_cast<int>(m_ambipolar_work.size())) && m_ambipolar_work[lev].ok())) {
      amrex::Abort("assembleRHS: the ambipolar or Lorentz split is active but its work balance of level " + std::to_string(lev) +
                   " is not allocated");
    }
    for (amrex::MFIter mfi(mag_mf); mfi.isValid(); ++mfi) {
      const amrex::Box &box = mfi.validbox();
      FaceFluxArrays F{};
      for (int d = 0; d < AMREX_SPACEDIM; ++d) F[d] = ff.flux[d].const_array(mfi);
      SpeciesConsArrays cons_ptrs{};
      SpeciesRhsArrays rhs_ptrs{};
      for (int s = 0; s < num_sp; ++s) {
        cons_ptrs[s] = m_state.speciesConserved(lev, s).const_array(mfi);
        rhs_ptrs[s] = rhs_species[s].array(mfi);
      }
      auto wwork = any_split ? m_ambipolar_work[lev].array(mfi) : amrex::Array4<Real>{};
      // ambipolar super time stepping: chi of each cell (the field of this step keeps the energy chi (u_+ - u_m) . J x B, which
      // the super time step removes; the total-energy target keeps it as well)
      const bool sts_e = m_ambipolar_sts;
      const Real dt_lev = (sts_e && lev < static_cast<int>(m_level_dt.size())) ? m_level_dt[lev] : Real(0.0);
      const IonNeutralConsts inc = ionNeutralConsts();
      const Real dsel = dualSelect();
      const ProblemParams prm = m_prob_params;
      const Real half_dt = 0.5 * dt;
      auto etot_arr = (any_split && rhs_etot) ? rhs_etot->array(mfi) : amrex::Array4<Real>{};
      const bool has_etot = any_split && (rhs_etot != nullptr);
      amrex::ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
        Real qtot = 0.0, rho_all = 0.0;
        for (int s = 0; s < num_sp; ++s) {
          const Real r = amrex::max(cons_ptrs[s](i, j, k, D_INDEX), Real(0.0));
          rho_all += r;
          if (sp_charged[s]) qtot += sp_qm[s] * r;
        }
        if (!(qtot > 0.0)) return;
        Real FL[3];
        for (int c = 0; c < 3; ++c) FL[c] = -fluxDivergence(F, lay.maxwell() + c, i, j, k, mt);
        // FL: Lorentz force (with p_e on the diagonal of the stress if there is no split); FA: ambipolar force of the split
        Real FA[3] = {0.0, 0.0, 0.0};
        if (split) {
          for (int c = 0; c < 3; ++c) FA[c] = -fluxDivergence(F, lay.pe() + c, i, j, k, mt);
        }
        // force of the split, given by mass here; its remainder (f_s - w_s) FS is added by the stiff step
        Real FS[3] = {FA[0], FA[1], FA[2]};
        if (lsplit) {
          for (int c = 0; c < 3; ++c) FS[c] += FL[c];
        }
        Real dwork = 0.0;                                     // work of the remainder (f_s - w_s) FS, added by the stiff step
        Real dwork_L = 0.0;                                   // its Lorentz part, (u_+ - u_m) . J x B
        for (int s = 0; s < num_sp; ++s) {
          if (!sp_charged[s] && !any_split) continue;
          const Real rho = cons_ptrs[s](i, j, k, D_INDEX);
          if (rho <= 0.0) continue;
          const Real fs = sp_charged[s] ? sp_qm[s] * rho / qtot : Real(0.0);
          const Real ws = any_split ? rho / rho_all : Real(0.0);
          const Real inv_rho = 1.0 / rho;
          const Real ux = cons_ptrs[s](i, j, k, MX_INDEX) * inv_rho;
          const Real uy = cons_ptrs[s](i, j, k, MY_INDEX) * inv_rho;
          const Real uz = cons_ptrs[s](i, j, k, MZ_INDEX) * inv_rho;
          Real Gx = 0.0, Gy = 0.0, Gz = 0.0;
          if (!lsplit) {
            Gx = fs * FL[0]; Gy = fs * FL[1]; Gz = fs * FL[2];
          }
          if (any_split) {
            Gx += ws * FS[0];
            Gy += ws * FS[1];
            Gz += ws * FS[2];
            dwork += (fs - ws) * (ux * FS[0] + uy * FS[1] + uz * FS[2]);
            if (lsplit) dwork_L += (fs - ws) * (ux * FL[0] + uy * FL[1] + uz * FL[2]);
          }
          rhs_ptrs[s](i, j, k, MX_INDEX) += Gx;
          rhs_ptrs[s](i, j, k, MY_INDEX) += Gy;
          rhs_ptrs[s](i, j, k, MZ_INDEX) += Gz;
          rhs_ptrs[s](i, j, k, ENG_INDEX) += ux * Gx + uy * Gy + uz * Gz;
        }
        if (any_split) {
          Real kept = 0.0;
          if (sts_e) kept = ambipolarStsFraction(ionNeutralCell(cons_ptrs, i, j, k, inc, prm, dsel).nuDrift(), dt_lev) * dwork_L;
          if (has_etot) etot_arr(i, j, k) -= dwork - kept;
          wwork(i, j, k, 0) += half_dt * dwork;
        }
      });
    }
  }

  // ---- 3b. Pressure split (tulip.pressure_split; user guide, chapter "Collisionally Coupled Species") ----
  // The species momentum fluxes carry no pressure here: each species has its face pressure as a stress of its own
  // (FluxLayout::pstress), A_s = -div P_s. The fluid step gives every species its mass share w_s A of the total A = sum_s A_s, so the
  // coupled species keep a common acceleration within the step; the remainder A_s - w_s A (sum zero) is added by the stiff half
  // steps together with the friction (AmbipolarSplitSource). The species energy flux still contains the whole pressure work of the
  // species; the work of the remainder, u_s . (A_s - w_s A), is taken out of the fluid step, withheld from the total-energy target
  // and booked in m_ambipolar_work (weight dt / 2 per stage), which the stiff half steps inject (as for the ambipolar split).
  if (m_pressure_split) {
    if (!((lev < static_cast<int>(m_ambipolar_work.size())) && m_ambipolar_work[lev].ok())) {
      amrex::Abort("assembleRHS: the pressure split is active but its work balance of level " + std::to_string(lev) + " is not allocated");
    }
    const Real half_dt = 0.5 * dt;
    for (amrex::MFIter mfi(mag_mf); mfi.isValid(); ++mfi) {
      const amrex::Box &box = mfi.validbox();
      FaceFluxArrays F{};
      for (int d = 0; d < AMREX_SPACEDIM; ++d) F[d] = ff.flux[d].const_array(mfi);
      SpeciesConsArrays cons_ptrs{};
      SpeciesRhsArrays rhs_ptrs{};
      for (int s = 0; s < num_sp; ++s) {
        cons_ptrs[s] = m_state.speciesConserved(lev, s).const_array(mfi);
        rhs_ptrs[s] = rhs_species[s].array(mfi);
      }
      auto wwork = m_ambipolar_work[lev].array(mfi);
      auto etot_arr = rhs_etot ? rhs_etot->array(mfi) : amrex::Array4<Real>{};
      const bool has_etot = (rhs_etot != nullptr);
      auto dg = balanced ? delta_g.const_array(mfi) : amrex::Array4<const Real>{};
      amrex::ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
        Real er[3] = {0.0, 0.0, 0.0};   // radial unit vector (well-balanced force of the shell)
        if (balanced) {
          const Vector3 e = mt.radial(i, j, k);
          er[0] = e.x; er[1] = e.y; er[2] = e.z;
        }
        Real rho_all = 0.0;
        Real At[3] = {0.0, 0.0, 0.0};
        for (int s = 0; s < num_sp; ++s) {
          rho_all += amrex::max(cons_ptrs[s](i, j, k, D_INDEX), Real(0.0));
          for (int c = 0; c < 3; ++c) At[c] -= fluxDivergence(F, lay.pstress(s) + c, i, j, k, mt);
          if (balanced) for (int c = 0; c < 3; ++c) At[c] += dg(i, j, k, s) * er[c];
        }
        if (!(rho_all > 0.0)) return;
        Real dwork = 0.0;
        for (int s = 0; s < num_sp; ++s) {
          const Real rho = cons_ptrs[s](i, j, k, D_INDEX);
          if (!(rho > 0.0)) continue;
          const Real ws = rho / rho_all;
          const Real inv_rho = 1.0 / rho;
          const Real u[3] = {cons_ptrs[s](i, j, k, MX_INDEX) * inv_rho, cons_ptrs[s](i, j, k, MY_INDEX) * inv_rho,
                             cons_ptrs[s](i, j, k, MZ_INDEX) * inv_rho};
          Real wrem = 0.0;   // u_s . (A_s - w_s A): the work of the remainder
          for (int c = 0; c < 3; ++c) {
            Real As = -fluxDivergence(F, lay.pstress(s) + c, i, j, k, mt);
            if (balanced) As += dg(i, j, k, s) * er[c];
            rhs_ptrs[s](i, j, k, MX_INDEX + c) += ws * At[c];
            wrem += u[c] * (As - ws * At[c]);
          }
          rhs_ptrs[s](i, j, k, ENG_INDEX) -= wrem;
          dwork += wrem;
        }
        if (has_etot) etot_arr(i, j, k) -= dwork;
        wwork(i, j, k, 0) += half_dt * dwork;
      });
    }
  }

  // ---- 4. Shock sensor for the energy correction (mode "shocks") ----
  if (shock_flag && num_charged > 0 && m_energy_correction == EnergyCorrection::Shocks) {
    const Real eps = m_energy_correction_eps;
    const Real gamma_e_sensor = m_gamma_e;
    for (amrex::MFIter mfi(mag_mf); mfi.isValid(); ++mfi) {
      const amrex::Box &box = mfi.validbox();
      auto bulk = ff.bulk.const_array(mfi);
      auto mag_arr = mag_mf.const_array(mfi);
      auto flag = shock_flag->array(mfi);
      amrex::ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
        const Real rho = bulk(i, j, k, 0);
        Real f = 0.0;
        if (rho > 0.0) {
          // compressive velocity change across the cell, half of u(i-1) - u(i+1), per direction
          Real jump = 0.5 * (bulk(i - 1, j, k, 1) - bulk(i + 1, j, k, 1));
#if (AMREX_SPACEDIM >= 2)
          jump = amrex::max(jump, Real(0.5) * (bulk(i, j - 1, k, 2) - bulk(i, j + 1, k, 2)));
#endif
#if (AMREX_SPACEDIM == 3)
          jump = amrex::max(jump, Real(0.5) * (bulk(i, j, k - 1, 3) - bulk(i, j, k + 1, 3)));
          if (shell) {
            // along the line between the two neighbours of each index direction
            Vector3 X[3];
            mt.centralBasis(i, j, k, X);
            jump = 0.0;
            for (int a = 0; a < 3; ++a) {
              const int di = (a == 0), dj = (a == 1), dk = (a == 2);
              const Real du[3] = {bulk(i - di, j - dj, k - dk, 1) - bulk(i + di, j + dj, k + dk, 1),
                                  bulk(i - di, j - dj, k - dk, 2) - bulk(i + di, j + dj, k + dk, 2),
                                  bulk(i - di, j - dj, k - dk, 3) - bulk(i + di, j + dj, k + dk, 3)};
              jump = amrex::max(jump, Real(0.5) * (du[0] * X[a].x + du[1] * X[a].y + du[2] * X[a].z) / X[a].norm());
            }
          }
#endif
          Real Bx = mag_arr(i, j, k, BX_INDEX), By = mag_arr(i, j, k, BY_INDEX),
               Bz = mag_arr(i, j, k, BZ_INDEX);
          if (enable_bg_field) {
            Real x, y, z;
            mt.center(i, j, k, x, y, z);
            Vector3 B0{0.0, 0.0, 0.0};
            ProblemBackgroundField(x, y, z, time, B0, prob_params);
            Bx += B0.x; By += B0.y; Bz += B0.z;
          }
          // ion-acoustic sound speed: gamma_b p_b + gamma_e p_e (the electron term vanishes without evolved electrons)
          const Real a2 = (bulk(i, j, k, BulkComp::gamma) * bulk(i, j, k, BulkComp::p) + gamma_e_sensor * bulk(i, j, k, BulkComp::p_e)) / rho;
          const Real cf = std::sqrt(a2 + (Bx * Bx + By * By + Bz * Bz) / rho);
          f = (jump > eps * cf) ? 1.0 : 0.0;
        }
        flag(i, j, k, 0) = f;
      });
    }
  }

#if (AMREX_SPACEDIM == 3)
  // spherical shell: the forces in the cells cut by the interface
  if (!m_is_shell && m_coupling.r_interface > 0.0) accumulateGapSource(lev, 0.5 * dt, ff, rhs_species, rhs_etot);
#endif

  // Enforce zero RHS in obstacle cells
  resetInternalBoundaryRHS(lev, time, rhs_species, rhs_mag, rhs_ee, rhs_etot);

  if (m_warnings) diagnoseExplicitDrift(lev, dt, rhs_species);
}

/**
 * @brief Diagnostic of the generic force split (tulip.warnings; user guide, chapter "Collisionally Coupled Species"): the relative acceleration
 * that the fluid step still gives a species against the mean of its cell, da_s = a_s - sum_j rho_j a_j / rho (a_s = (d_t m_s -
 * u_s d_t rho_s) / rho_s of the assembled RHS), acts explicitly over the step, a velocity kick |da_s| dt, while the friction lets
 * the species drift only by |da_s| / nu_s (nu_s: speciesCouplingRates). A cell is counted where nu_s dt > 2 (the kick exceeds the
 * terminal drift) and the kick exceeds 1e-3 of the sound speed of the species (no round-off counts). With every force of the
 * fluid step split by mass, da_s = 0 up to transport, and nothing is counted; a force added outside the mechanism shows up in the
 * first step. Once per level and coarse step; a warning when more than 1e-3 of the cells of the level are counted (the first one,
 * then every 100 coarse steps).
 */
void AmrMultifluidSolver::diagnoseExplicitDrift(int lev, Real dt, const amrex::Vector<amrex::MultiFab> &rhs_species) {
  const int num_sp = m_state.registry().numSpecies();
  if (num_sp < 2 || !m_physics_config.enable_collisional_coupling || !(dt > 0.0)) return;
  if (static_cast<int>(m_drift_diag_step.size()) < lev + 1) m_drift_diag_step.resize(lev + 1, -1);
  if (m_drift_diag_step[lev] == m_step_count) return;
  m_drift_diag_step[lev] = m_step_count;
  const IonNeutralConsts inc = ionNeutralConsts();
  const Real dsel = dualSelect();
  const ProblemParams prm = m_prob_params;
  const auto &mag_mf = m_state.magneticField(lev);
  amrex::ReduceOps<amrex::ReduceOpSum, amrex::ReduceOpMax> reduce_op;
  amrex::ReduceData<Real, Real> reduce_data(reduce_op);
  using ReduceTuple = typename decltype(reduce_data)::Type;
  for (amrex::MFIter mfi(mag_mf); mfi.isValid(); ++mfi) {
    const amrex::Box &box = mfi.validbox();
    SpeciesConsArrays cons{};
    amrex::GpuArray<amrex::Array4<const Real>, kMaxSpecies> rhs{};
    for (int s = 0; s < num_sp; ++s) {
      cons[s] = m_state.speciesConserved(lev, s).const_array(mfi);
      rhs[s] = rhs_species[s].const_array(mfi);
    }
    reduce_op.eval(box, reduce_data, [=] AMREX_GPU_DEVICE(int i, int j, int k) -> ReduceTuple {
      Real nu[kMaxSpecies];
      speciesCouplingRates(cons, i, j, k, inc, prm, nu, dsel);
      Real rho_all = 0.0, am[3] = {0.0, 0.0, 0.0};
      Real a[kMaxSpecies][3];
      for (int s = 0; s < num_sp; ++s) {
        const Real r = cons[s](i, j, k, D_INDEX);
        for (int c = 0; c < 3; ++c) a[s][c] = 0.0;
        if (!(r > 0.0)) continue;
        for (int c = 0; c < 3; ++c) {
          const Real u = cons[s](i, j, k, MX_INDEX + c) / r;
          a[s][c] = (rhs[s](i, j, k, MX_INDEX + c) - u * rhs[s](i, j, k, D_INDEX)) / r;
          am[c] += r * a[s][c];
        }
        rho_all += r;
      }
      if (!(rho_all > 0.0)) return {Real(0.0), Real(0.0)};
      Real flag = 0.0, worst = 0.0;
      for (int s = 0; s < num_sp; ++s) {
        const Real r = cons[s](i, j, k, D_INDEX);
        if (!(r > 0.0) || !(nu[s] * dt > 2.0)) continue;
        SpeciesConservedState q = consAt(cons[s], i, j, k, dsel);
        const SpeciesPrimitiveState pr = MultifluidState::conservedToPrimitive(q, IdealGasEOS(inc.gam[s]));
        const Real cs = std::sqrt(amrex::max(inc.gam[s] * pr.pressure / r, Real(0.0)));
        Real da2 = 0.0;
        for (int c = 0; c < 3; ++c) {
          const Real d = a[s][c] - am[c] / rho_all;
          da2 += d * d;
        }
        if (std::sqrt(da2) * dt > 1.0e-3 * cs) {
          flag = 1.0;
          worst = amrex::max(worst, nu[s] * dt);
        }
      }
      return {flag, worst};
    });
  }
  ReduceTuple hv = reduce_data.value(reduce_op);
  Real counted = amrex::get<0>(hv), worst = amrex::get<1>(hv);
  amrex::ParallelDescriptor::ReduceRealSum(counted);
  amrex::ParallelDescriptor::ReduceRealMax(worst);
  const Real ncell = static_cast<Real>(mag_mf.boxArray().numPts());
  if (counted > 1.0e-3 * ncell && (m_drift_warnings++ == 0 || m_step_count % 100 == 0)) {
    amrex::Print(warningStream()) << "[TULIP WARNING] explicit relative force between collisionally coupled species on level " << lev << ": "
                   << counted << " of " << ncell << " cells (largest nu dt = " << worst
                   << "); the fluid step accelerates them apart beyond what their friction allows (splitting error ~ nu dt / 2). "
                      "Switch on tulip.pressure_split (and tulip.lorentz_split with charged species), or move the force into "
                      "a SourceTerm (user guide, chapter \"Collisionally Coupled Species\")\n";
  }
}

/**
 * @brief Evaluates the hyperbolic RHS on every AMR level with conservative coarse-fine coupling:
 * all face fluxes of all levels -> refluxing (fine to coarse) -> divergences and sources.
 */
void AmrMultifluidSolver::computeRHSHierarchy(
    Real time, Real dt, amrex::Vector<amrex::Vector<amrex::MultiFab>> &rhs_species,
    amrex::Vector<amrex::MultiFab> &rhs_mag, amrex::Vector<amrex::MultiFab> *rhs_ee,
    amrex::Vector<amrex::MultiFab> *rhs_etot, amrex::Vector<amrex::MultiFab> *shock_flag) {
  amrex::Vector<FaceFluxData> ffs(finest_level + 1);
  for (int lev = 0; lev <= finest_level; ++lev) {
    computeFaceFluxes(lev, time, ffs[lev]);
  }
  refluxFaceFluxes(ffs);
  for (int lev = 0; lev <= finest_level; ++lev) {
    // both stages of the SSP-RK2 step weigh dt / 2, as in hydroStepLevel
    if (m_is_shell || m_coupling.r_interface > 0.0) accumulateInterfaceFlux(lev, 0.5 * dt, ffs[lev]);
    assembleRHS(lev, time, dt, ffs[lev], rhs_species[lev], rhs_mag[lev],
                rhs_ee ? &(*rhs_ee)[lev] : nullptr, rhs_etot ? &(*rhs_etot)[lev] : nullptr,
                shock_flag ? &(*shock_flag)[lev] : nullptr);
  }
  amrex::Gpu::streamSynchronize();
}

} // namespace Tulip
