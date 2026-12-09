/**
 * @file SolverFloorsEnergy.cpp
 * @brief AmrMultifluidSolver, part: positivity floors, total-energy bookkeeping and correction, gyro coupling.
 *        (The solver is split over the files src/Numerics/AmrMultifluidSolver.cpp and src/Numerics/Solver*.cpp; the class is declared
 *        in AmrMultifluidSolver.H and the device helpers they share are in SolverDetail.H.)
 *
 * References:
 *   Balsara & Spicer (1999), J. Comput. Phys. 149, 270: pressure positivity of total-energy MHD schemes at low beta.
 *   Bryan, Norman, Stone, Cen & Ostriker (1995), Comput. Phys. Commun. 89, 149: the dual-energy alternative (not used).
 *   Einfeldt, Munz, Roe & Sjogreen (1991), J. Comput. Phys. 92, 273: positivity of HLL, which the full step does not inherit.
 *   Glocer et al. (2009), J. Geophys. Res. 114, A12203; Toth, van der Holst, Sokolov, et al. (2012), J. Comput. Phys. 231, 870: multi-ion gyro coupling.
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
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include "src/Numerics/SolverDetail.H"

namespace Tulip {

/**
 * @brief Positivity repair of the species of a level (the only modification of a state variable that TULIP makes; the rule is
 * repairCellSpecies, Floors.H). All species of a cell are repaired together:
 *   - rho_s < 0:                 rho_s = POSITIVITY_FLOOR, at rest, at the gas temperature T_gas;
 *   - rho_s > 0 and e_int <= 0:  the species is given T_gas (momentum and density unchanged);
 *   - rho_s == 0 (vacuum):       untouched;
 * T_gas is the heat-capacity weighted temperature of the species of the cell that need no repair; without any, p_s = POSITIVITY_FLOOR.
 * The cells of an immersed body are skipped for the species that the body prescribes (ProblemObstacle); such a species does not
 * enter T_gas either.
 *
 * @param cons    cons[s]: conserved MultiFab (rho, mx, my, mz, E) of species s, all on the same BoxArray.
 * @param lev     AMR level index.
 * @param time    Time of the state (for ProblemObstacle).
 * @param nghost  Number of ghost cells included in the repair.
 * @param verbose If true (and tulip.warnings is set), prints a summary per species when cells were repaired.
 * @return Number of repaired (cell, species) pairs.
 */
int AmrMultifluidSolver::enforceSpeciesFloors(const std::vector<amrex::MultiFab *> &cons, int lev, Real time, int nghost,
                                              bool verbose, bool ghosts_only) {
  const int num_sp = static_cast<int>(cons.size());
  if (num_sp == 0) return 0;
  const auto &reg = m_state.registry();
  amrex::GpuArray<Real, kMaxSpecies> tp_m{}, gam{};
  amrex::GpuArray<int, kMaxSpecies> sp_id{};
  for (int s = 0; s < num_sp; ++s) {
    const Species &sp = reg.getSpecies(s);
    tp_m[s] = sp.thermal_particles / sp.mass;
    gam[s] = sp.eos->gamma();
    sp_id[s] = sp.id;
  }

  const amrex::MultiFab &ref = *cons[0];
  const bool has_flags =
      (lev < static_cast<int>(m_cell_flags.size()) && m_cell_flags[lev].nComp() > 0 &&
       m_cell_flags[lev].boxArray() == ref.boxArray() && m_cell_flags[lev].DistributionMap() == ref.DistributionMap());
  const bool check_obs = m_physics_config.has_obstacle || (m_internal_bc_type != InternalBoundaryType::None);
  const auto prob_lo = geom[lev].ProbLoArray();
  const auto dx = geom[lev].CellSizeArray();
  ProblemParams prob = m_prob_params;
  const bool print_cells = m_verbose_floors && !ghosts_only;
  const TraceGroups trace_groups = makeTraceGroups(m_state.registry());   // trace species: members share velocity and temperature
  const bool dual = m_dual_energy;
  const Real dual_select = m_dual_select, dual_sync = m_dual_sync;
  const Real cell_trace = m_cell_trace;   // tulip.cell_trace (traces of the cell)

  // per species: density repairs, pressure repairs to T_gas, pressure repairs to the floor
  amrex::Gpu::DeviceVector<int> d_count(3 * num_sp, 0);
  int *count = d_count.data();

  for (amrex::MFIter mfi(ref); mfi.isValid(); ++mfi) {
    const amrex::Box vbx = mfi.validbox();
    const amrex::Box bx = amrex::grow(vbx, nghost);
    SpeciesRhsArrays arr{};
    for (int s = 0; s < num_sp; ++s) arr[s] = cons[s]->array(mfi);
    auto flag_arr = has_flags ? m_cell_flags[lev].const_array(mfi) : amrex::Array4<const int>{};
    amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) noexcept {
      // ghosts_only: the ghost cells alone (fillGhostCells), the valid cells are left as they are
      if (ghosts_only && vbx.contains(i, j, k)) return;
      // Cells governed by the internal boundary condition are skipped for every species (the flags have 2 ghost cells; beyond
      // them the obstacle test below decides)
      if (has_flags && flag_arr.contains(i, j, k) && (flag_arr(i, j, k) & CellFlags::InternalBoundary)) return;
      Real u[kMaxSpecies][NUM_FLUID_VARS];
      int active[kMaxSpecies], outcome[kMaxSpecies];
      const Real x = prob_lo[0] + (i + 0.5) * dx[0];
      const Real y = (AMREX_SPACEDIM >= 2) ? (cellCoord(prob_lo, dx, 1, j)) : 0.0;
      const Real z = (AMREX_SPACEDIM == 3) ? (prob_lo[2] + (k + 0.5) * dx[2]) : 0.0;
      for (int s = 0; s < num_sp; ++s) {
        active[s] = 1;
        if (check_obs) {
          ObstacleState obs;
          if (ProblemObstacle(x, y, z, time, sp_id[s], obs, prob)) active[s] = 0;
        }
        for (int n = 0; n < NUM_FLUID_VARS; ++n) u[s][n] = arr[s](i, j, k, n);
      }
      // trace species, before the repair: the members of every group take the common velocity and temperature of the group (the
      // thermal energy of a member alone is not meaningful, that of the group is); with the dual energy the group's selection
      if (trace_groups.any) {
        slaveTraceGroups(num_sp, u, active, tp_m.data(), gam.data(), trace_groups, dual, dual_select, dual_sync);
      }
      // traces of the cell (tulip.cell_trace): a group below the fraction of the cell's mass follows the cell's gas
      int cell_traced = 0;
      if (cell_trace > 0.0) cell_traced = slaveCellTraces(num_sp, u, active, tp_m.data(), gam.data(), trace_groups, cell_trace, dual);
      // dual energy: synchronization of the advanced internal energy with E where E - rho u^2 / 2 is reliable (before the repair;
      // E is not changed); species outside a group (the groups made their selection above)
      if (dual) {
        int single[kMaxSpecies];
        for (int s = 0; s < num_sp; ++s) single[s] = active[s] && (trace_groups.size[trace_groups.root[s]] < 2);
        selectDualEnergy(num_sp, u, single, dual_sync);
      }
      // the repair: a species whose thermal energy (thermalEnergy, with the dual energy that of its advanced e where selected) is
      // not positive
      const Real T_gas = repairCellSpecies(num_sp, u, active, tp_m.data(), gam.data(), outcome, dual ? dual_select : Real(-1.0));
      if (dual) {
        // a repaired species: its internal energy is that of the repaired state
        for (int s = 0; s < num_sp; ++s) {
          if (outcome[s] == kRepairNone || !active[s] || !(u[s][D_INDEX] > 0.0)) continue;
          const Real ke = 0.5 * (u[s][MX_INDEX] * u[s][MX_INDEX] + u[s][MY_INDEX] * u[s][MY_INDEX] + u[s][MZ_INDEX] * u[s][MZ_INDEX]) / u[s][D_INDEX];
          u[s][DUAL_INDEX] = u[s][ENG_INDEX] - ke;
        }
      }
      if (trace_groups.any) {
        // a repaired member (its group had no positive thermal energy): the repaired group is unified again
        bool repaired = false;
        for (int s = 0; s < num_sp; ++s) repaired = repaired || (outcome[s] != kRepairNone && trace_groups.size[trace_groups.root[s]] > 1);
        if (repaired) slaveTraceGroups(num_sp, u, active, tp_m.data(), gam.data(), trace_groups, dual, dual_select, dual_sync);
      }
      if (cell_trace > 0.0) {
        bool repaired = false;
        for (int s = 0; s < num_sp; ++s) repaired = repaired || (outcome[s] != kRepairNone);
        if (repaired) cell_traced |= slaveCellTraces(num_sp, u, active, tp_m.data(), gam.data(), trace_groups, cell_trace, dual);
      }
      if (trace_groups.any || dual || cell_traced) {
        for (int s = 0; s < num_sp; ++s) {
          if (outcome[s] == kRepairNone && active[s]) for (int n = 0; n < NUM_FLUID_VARS; ++n) arr[s](i, j, k, n) = u[s][n];
        }
      }
      for (int s = 0; s < num_sp; ++s) {
        const int o = outcome[s];
        if (o == kRepairNone) continue;
        if (print_cells) {
          AMREX_DEVICE_PRINTF("[TULIP FLOOR] %s of species %d at (%d,%d,%d) lev %d -> %s (T_gas = %e)\n",
                              (o == kRepairDensity) ? "negative density" : "non-positive pressure", s, i, j, k, lev,
                              (o == kRepairPressureFloor || !(T_gas > 0.0)) ? "floor" : "gas temperature", T_gas);
        }
        for (int n = 0; n < NUM_FLUID_VARS; ++n) arr[s](i, j, k, n) = u[s][n];
        if (!ghosts_only) amrex::Gpu::Atomic::Add(count + 3 * s + (o - 1), 1);
      }
    });
  }

  amrex::Vector<int> h_count(3 * num_sp, 0);
  amrex::Gpu::copy(amrex::Gpu::deviceToHost, d_count.begin(), d_count.end(), h_count.begin());
  int num_floored = 0;
  for (int c : h_count) num_floored += c;   // this rank
  m_step_floors_triggered += num_floored;

  // every rank takes part in the reduction (the call sequence is the same on all ranks), so it cannot hang
  if (m_warnings && verbose) {
    amrex::ParallelDescriptor::ReduceIntSum(h_count.data(), 3 * num_sp);
    for (int s = 0; s < num_sp; ++s) {
      const int n_rho = h_count[3 * s], n_gas = h_count[3 * s + 1], n_floor = h_count[3 * s + 2];
      if (n_rho + n_gas + n_floor > 0) {
        amrex::Print(warningStream()) << "[TULIP WARNING] Positivity repair on Level " << lev << " (" << reg.getSpecies(s).name
                       << "): total=" << n_rho + n_gas + n_floor << " (rho=" << n_rho << ", pressure to the gas temperature="
                       << n_gas << ", pressure to the floor=" << n_floor << ") at t=" << time << "\n";
      }
    }
  }
  return num_floored;
}

/**
 * @brief Positivity repair of the electron entropy density: p_e <= 0 where n_e > 0 -> p_e = POSITIVITY_FLOOR.
 * n_e is evaluated from the species densities `cons`. Cells inside immersed bodies are repaired too (their S_e is
 * overwritten by the internal boundary condition afterwards).
 */
int AmrMultifluidSolver::enforceElectronFloors(amrex::MultiFab &ee, const std::vector<const amrex::MultiFab *> &cons, int nghost) {
  const int num_sp = static_cast<int>(cons.size());
  amrex::GpuArray<Real, kMaxSpecies> qm{};
  for (int s = 0; s < num_sp; ++s) qm[s] = m_state.registry().getSpecies(s).q_over_m;
  const Real gamma_e = m_gamma_e;
  int count = 0;
  for (amrex::MFIter mfi(ee); mfi.isValid(); ++mfi) {
    const amrex::Box bx = amrex::grow(mfi.validbox(), nghost);
    auto ee_arr = ee.array(mfi);
    amrex::GpuArray<amrex::Array4<const Real>, kMaxSpecies> cptr{};
    for (int s = 0; s < num_sp; ++s) cptr[s] = cons[s]->const_array(mfi);
    amrex::Gpu::DeviceScalar<int> n_rep(0);
    int *p_rep = n_rep.dataPtr();
    amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
      const Real n_e = electronDensityAt(cptr, num_sp, qm, i, j, k);
      bool repaired = false;
      const Real S = repairElectronEntropy(ee_arr(i, j, k, 0), n_e, gamma_e, repaired);
      if (repaired) {
        ee_arr(i, j, k, 0) = S;
        amrex::Gpu::Atomic::Add(p_rep, 1);
      } else if (!(n_e > 0.0)) {
        ee_arr(i, j, k, 0) = 0.0; // no electrons: the electron entropy density is zero by definition
      }
    });
    count += n_rep.dataValue();
  }
  m_step_floors_triggered += count;
  return count;
}

/**
 * @brief Positivity repair across all registered species of AMR level lev (and of the electron pressure if evolved).
 */
int AmrMultifluidSolver::enforceLevelFloors(int lev, Real time, int nghost, bool verbose) {
  int num_sp = m_state.registry().numSpecies();
  int total = 0;
  // All species of a cell together (no redundant FillBoundary here; ghost cells filled by caller)
  {
    std::vector<amrex::MultiFab *> cptr(num_sp);
    for (int s = 0; s < num_sp; ++s) cptr[s] = &m_state.speciesConserved(lev, s);
    total += enforceSpeciesFloors(cptr, lev, time, nghost, verbose);
  }
  if (m_electrons_evolved) {
    std::vector<const amrex::MultiFab *> cptr(num_sp);
    for (int s = 0; s < num_sp; ++s) cptr[s] = &m_state.speciesConserved(lev, s);
    total += enforceElectronFloors(m_state.electronEntropy(lev), cptr, nghost);
  }
  return total;
}

// =============================================================================
// Total-energy bookkeeping and correction (split formulation)
// =============================================================================

/// Total energy density of the plasma and field, sum_s E_s + e_e + B^2/2 (B = evolved field B1); e_e = p_e / (gamma_e - 1)
/// follows from the electron entropy density `ee` (nullptr without evolved electrons) and the n_e of the cell.
void AmrMultifluidSolver::computeTotalEnergy(
    const std::vector<const amrex::MultiFab *> &cons, const amrex::MultiFab &mag, const amrex::MultiFab *ee,
    amrex::MultiFab &etot) {
  const int num_sp = static_cast<int>(cons.size());
  amrex::GpuArray<Real, kMaxSpecies> qm{};
  for (int s = 0; s < num_sp; ++s) qm[s] = m_state.registry().getSpecies(s).q_over_m;
  const Real gamma_e = m_gamma_e;
  // tulip.glm_energy = conserved: the cleaning energy psi^2 / (2 c_h^2) is part of the total energy
  const Real inv_2ch2 = (m_glm_energy_conserved && m_ch_speed > 0.0) ? 0.5 / (m_ch_speed * m_ch_speed) : Real(0.0);
  for (amrex::MFIter mfi(mag); mfi.isValid(); ++mfi) {
    const amrex::Box &box = mfi.validbox();
    auto etot_arr = etot.array(mfi);
    auto mag_arr = mag.const_array(mfi);
    auto ee_arr = ee ? ee->const_array(mfi) : amrex::Array4<const Real>{};
    const bool has_ee = (ee != nullptr);
    SpeciesConsArrays cons_ptrs{};
    for (int s = 0; s < num_sp; ++s) cons_ptrs[s] = cons[s]->const_array(mfi);
    amrex::ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
      Real sum = 0.5 * (mag_arr(i, j, k, BX_INDEX) * mag_arr(i, j, k, BX_INDEX) +
                        mag_arr(i, j, k, BY_INDEX) * mag_arr(i, j, k, BY_INDEX) +
                        mag_arr(i, j, k, BZ_INDEX) * mag_arr(i, j, k, BZ_INDEX));
      for (int s = 0; s < num_sp; ++s) sum += cons_ptrs[s](i, j, k, ENG_INDEX);
      if (has_ee) {
        const Real n_e = electronDensityAt(cons_ptrs, num_sp, qm, i, j, k);
        sum += electronEnergyFromEntropy(ee_arr(i, j, k, 0), n_e, gamma_e);
      }
      if (inv_2ch2 > 0.0) sum += inv_2ch2 * mag_arr(i, j, k, PSI_INDEX) * mag_arr(i, j, k, PSI_INDEX);
      etot_arr(i, j, k) = sum;
    });
  }
}

/**
 * @brief Restores conservation of the total energy sum_s E_s + e_e + B^2/2.
 *
 * The species energies are advanced with hydrodynamic fluxes plus the Lorentz and ambipolar work (sources), and the electron
 * entropy S_e with its adiabatic advective flux, so the discrete sum of species, electron and field energy differs from the
 * conservatively advanced total energy `etot` (which carries the electron enthalpy flux) by
 * delta = etot - sum_s E_s - e_e - B^2/2: truncation error in smooth flow, and the energy dissipated at shocks and current
 * sheets. In particular, the electrons are adiabatic in the entropy equation: their shock heating is delta. delta is returned as
 * heat to the charged species and to the electrons with equal temperature increments, i.e. in proportion to their heat
 * capacities n_s / (gamma_s - 1) and n_e / (gamma_e - 1); without evolved electrons only the charged species receive it
 * (the classical single-temperature MHD correction). Modes: All (every cell), Shocks (cells flagged by the shock sensor),
 * Off (not called).
 */
void AmrMultifluidSolver::applyEnergyCorrection(
    const std::vector<amrex::MultiFab *> &cons, const amrex::MultiFab &mag, amrex::MultiFab *ee,
    const amrex::MultiFab &etot, const amrex::MultiFab *shock) {
  if (m_energy_correction == EnergyCorrection::Off) return;
  const int num_sp = static_cast<int>(cons.size());
  const bool use_flag = (m_energy_correction == EnergyCorrection::Shocks) && (shock != nullptr);

  amrex::GpuArray<Real, kMaxSpecies> sp_cap{}, qm{}; // 1 / (m_s (gamma_s - 1)) for charged species, else 0; Z_s / m_s
  for (int s = 0; s < num_sp; ++s) {
    const auto &sp = m_state.registry().getSpecies(s);
    const Real gamma = sp.eos->gamma();
    sp_cap[s] = sp.is_charged ? (sp.thermal_particles / (sp.mass * (gamma - 1.0))) : 0.0;
    qm[s] = sp.q_over_m;
  }
  const bool has_ee = (ee != nullptr);
  const Real gamma_e = m_gamma_e;
  const Real inv_2ch2 = (m_glm_energy_conserved && m_ch_speed > 0.0) ? 0.5 / (m_ch_speed * m_ch_speed) : Real(0.0);

  for (amrex::MFIter mfi(mag); mfi.isValid(); ++mfi) {
    const amrex::Box &box = mfi.validbox();
    auto etot_arr = etot.const_array(mfi);
    auto mag_arr = mag.const_array(mfi);
    auto ee_arr = has_ee ? ee->array(mfi) : amrex::Array4<Real>{};
    amrex::Array4<const Real> flag_arr = use_flag ? shock->const_array(mfi) : amrex::Array4<const Real>{};
    SpeciesRhsArrays cons_ptrs{};
    for (int s = 0; s < num_sp; ++s) cons_ptrs[s] = cons[s]->array(mfi);
    amrex::ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
      if (use_flag && flag_arr(i, j, k, 0) < 0.5) return;
      Real sum = 0.5 * (mag_arr(i, j, k, BX_INDEX) * mag_arr(i, j, k, BX_INDEX) +
                        mag_arr(i, j, k, BY_INDEX) * mag_arr(i, j, k, BY_INDEX) +
                        mag_arr(i, j, k, BZ_INDEX) * mag_arr(i, j, k, BZ_INDEX));
      if (inv_2ch2 > 0.0) sum += inv_2ch2 * mag_arr(i, j, k, PSI_INDEX) * mag_arr(i, j, k, PSI_INDEX);
      Real wsum = 0.0;
      Real n_e = 0.0;
      for (int s = 0; s < num_sp; ++s) {
        sum += cons_ptrs[s](i, j, k, ENG_INDEX);
        const Real rho = cons_ptrs[s](i, j, k, D_INDEX);
        if (rho > 0.0) {
          wsum += sp_cap[s] * rho;
          if (qm[s] > 0.0) n_e += qm[s] * rho;
        }
      }
      Real w_e = 0.0, e_e = 0.0;
      if (has_ee && n_e > 0.0) {
        e_e = electronEnergyFromEntropy(ee_arr(i, j, k, 0), n_e, gamma_e);
        sum += e_e;
        w_e = n_e / (gamma_e - 1.0);
        wsum += w_e;
      }
      if (!(wsum > 0.0)) return;
      const Real delta = etot_arr(i, j, k) - sum;
      for (int s = 0; s < num_sp; ++s) {
        const Real rho = cons_ptrs[s](i, j, k, D_INDEX);
        const Real w = (rho > 0.0) ? sp_cap[s] * rho : Real(0.0);
        if (w > 0.0) {
          cons_ptrs[s](i, j, k, ENG_INDEX) += delta * w / wsum;
          cons_ptrs[s](i, j, k, DUAL_INDEX) += delta * w / wsum;   // heat: the internal energy of the dual energy receives it too
        }
      }
      if (w_e > 0.0) {
        // the electrons receive their share of delta as thermal energy: S_e follows from the new e_e at the same n_e
        ee_arr(i, j, k, 0) = electronEntropyFromEnergy(e_e + delta * w_e / wsum, n_e, gamma_e);
      }
    });
  }
}

// =============================================================================
// Gyro coupling of the ion species (split formulation)
// =============================================================================

/**
 * @brief Strang-split gyro-coupling step of the ion species over dt_sub (split formulation, >= 2
 * charged species). Solves the cross-field term n_s q_s (u_s - u_+) x B of the exact ion momentum
 * equation implicitly (backward Euler, unconditionally stable and exact in the limit
 * Omega dt >> 1). Total momentum is conserved exactly. The relative perpendicular kinetic energy
 * removed by the implicit step is returned as heat to the species in proportion to
 * rho_s |u_s,perp - <u_perp>|^2 (their share of the dissipated relative motion), so the total
 * energy is conserved exactly. B = B1 + B0 is the total field.
 */
void AmrMultifluidSolver::applyGyroCoupling(int lev, Real time, Real dt_sub) {
  if (!m_gyro_coupling) return;
  const int num_sp = m_state.registry().numSpecies();
  if (m_state.registry().numChargedSpecies() < 2) return;

  const auto dx = geom[lev].CellSizeArray();
  const auto prob_lo = geom[lev].ProbLoArray();
  const bool enable_bg_field = m_physics_config.enable_background_field;
  const ProblemParams prob_params = m_prob_params;
  const bool kappa_inf = !(m_ion_inertial_length > 0.0);
  const Real kappa_dt = kappa_inf ? Real(0.0) : dt_sub / m_ion_inertial_length;
  const bool check_obs = m_physics_config.has_obstacle || (m_internal_bc_type != InternalBoundaryType::None);

  amrex::GpuArray<Real, kMaxSpecies> sp_qm{};
  amrex::GpuArray<int, kMaxSpecies> sp_charged{};
  for (int s = 0; s < num_sp; ++s) {
    const auto &sp = m_state.registry().getSpecies(s);
    sp_qm[s] = sp.q_over_m;
    sp_charged[s] = sp.is_charged ? 1 : 0;
  }

  bool has_flags =
      (lev < static_cast<int>(m_cell_flags.size()) && m_cell_flags[lev].nComp() > 0 &&
       m_cell_flags[lev].boxArray() == m_state.magneticField(lev).boxArray() &&
       m_cell_flags[lev].DistributionMap() == m_state.magneticField(lev).DistributionMap());

  const auto &mag_mf = m_state.magneticField(lev);
  for (amrex::MFIter mfi(mag_mf); mfi.isValid(); ++mfi) {
    const amrex::Box &box = mfi.validbox();
    auto mag_arr = mag_mf.const_array(mfi);
    auto flag_arr = has_flags ? m_cell_flags[lev].const_array(mfi) : amrex::Array4<const int>{};
    SpeciesRhsArrays cons_ptrs{};
    for (int s = 0; s < num_sp; ++s) cons_ptrs[s] = m_state.speciesConserved(lev, s).array(mfi);

    amrex::ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
      if (has_flags && (flag_arr(i, j, k) & CellFlags::InternalBoundary)) return;
      const Real x = prob_lo[0] + (i + 0.5) * dx[0];
      const Real y = cellCoord(prob_lo, dx, 1, j);
      const Real z = (AMREX_SPACEDIM == 3) ? (prob_lo[2] + (k + 0.5) * dx[2]) : 0.0;
      if (check_obs) {
        ObstacleState obs;
        if (ProblemObstacle(x, y, z, time, 0, obs, prob_params)) return;
      }

      Real B[3] = {mag_arr(i, j, k, BX_INDEX), mag_arr(i, j, k, BY_INDEX), mag_arr(i, j, k, BZ_INDEX)};
      if (enable_bg_field) {
        Vector3 B0{0.0, 0.0, 0.0};
        ProblemBackgroundField(x, y, z, time, B0, prob_params);
        B[0] += B0.x; B[1] += B0.y; B[2] += B0.z;
      }

      // Gather the charged species with non-vanishing density
      int idx[kMaxSpecies];
      Real rho[kMaxSpecies], qm[kMaxSpecies], u[kMaxSpecies][3], un[kMaxSpecies][3];
      int n = 0;
      for (int s = 0; s < num_sp; ++s) {
        if (!sp_charged[s]) continue;
        const Real r = cons_ptrs[s](i, j, k, D_INDEX);
        if (!(r > 0.0)) continue;
        idx[n] = s;
        rho[n] = r;
        qm[n] = sp_qm[s];
        u[n][0] = cons_ptrs[s](i, j, k, MX_INDEX) / r;
        u[n][1] = cons_ptrs[s](i, j, k, MY_INDEX) / r;
        u[n][2] = cons_ptrs[s](i, j, k, MZ_INDEX) / r;
        ++n;
      }
      if (n < 2) return;

      const Real Bmag = std::sqrt(B[0] * B[0] + B[1] * B[1] + B[2] * B[2]);
      if (!(Bmag > 0.0)) return;
      const Real bh[3] = {B[0] / Bmag, B[1] / Bmag, B[2] / Bmag};

      gyroBackwardEuler(n, rho, qm, u, B, kappa_dt, kappa_inf, un);

      // Energy bookkeeping: kinetic energy change of each species
      Real dKE_tot = 0.0;
      Real dKE[kMaxSpecies];
      for (int m = 0; m < n; ++m) {
        const Real k_old = u[m][0] * u[m][0] + u[m][1] * u[m][1] + u[m][2] * u[m][2];
        const Real k_new = un[m][0] * un[m][0] + un[m][1] * un[m][1] + un[m][2] * un[m][2];
        dKE[m] = 0.5 * rho[m] * (k_new - k_old);
        dKE_tot += dKE[m];
      }
      // Heat weights: each species' share of the relative PERPENDICULAR motion,
      // rho_s |u_s,perp - <u>_perp|^2, with <u> the mass-weighted mean of the charged species
      Real rho_sum = 0.0, ubar[3] = {0.0, 0.0, 0.0};
      for (int m = 0; m < n; ++m) {
        rho_sum += rho[m];
        for (int c = 0; c < 3; ++c) ubar[c] += rho[m] * u[m][c];
      }
      for (int c = 0; c < 3; ++c) ubar[c] /= rho_sum;
      Real g[kMaxSpecies], gsum = 0.0;
      for (int m = 0; m < n; ++m) {
        const Real d[3] = {u[m][0] - ubar[0], u[m][1] - ubar[1], u[m][2] - ubar[2]};
        const Real dpar = d[0] * bh[0] + d[1] * bh[1] + d[2] * bh[2];
        const Real p0 = d[0] - dpar * bh[0], p1 = d[1] - dpar * bh[1], p2 = d[2] - dpar * bh[2];
        g[m] = rho[m] * (p0 * p0 + p1 * p1 + p2 * p2);
        gsum += g[m];
      }
      for (int m = 0; m < n; ++m) g[m] = (gsum > 0.0) ? (g[m] / gsum) : (rho[m] / rho_sum);

      const Real heat = -dKE_tot; // total energy conserved: sum_s dE_s = 0
      for (int m = 0; m < n; ++m) {
        const int s = idx[m];
        cons_ptrs[s](i, j, k, MX_INDEX) = rho[m] * un[m][0];
        cons_ptrs[s](i, j, k, MY_INDEX) = rho[m] * un[m][1];
        cons_ptrs[s](i, j, k, MZ_INDEX) = rho[m] * un[m][2];
        cons_ptrs[s](i, j, k, ENG_INDEX) += dKE[m] + heat * g[m];
        cons_ptrs[s](i, j, k, DUAL_INDEX) += heat * g[m];   // the dissipated relative kinetic energy is heat (dual energy)
      }
    });
  }
}

/**
 * @brief Conservative repair of the overdraft the reflux can leave (called by syncLevelWithFiner before the floors).
 *
 * Why. The coarse cells next to the fine grids replace their coarse fluxes by the time-integrated fine ones. Where the density of a
 * species jumps by orders of magnitude across the edge of the fine grids (a composition front lying on it), the coarse flux brought
 * the coarse cell an inflow of that species which the fine grids did not deliver, and within the same step the cell passed that
 * inflow on through its other faces; the correction then takes out more than the cell holds (hydrogen-helium planet in a stellar wind: He(1S)
 * in the level-1 cells next to level 2, corrections of -1.00 to -1.04 times the density, 119 of 119 measured).
 *
 * The rule. A cell (valid, not covered by the finer level, not in an immersed body) in which species s is negative takes the
 * missing mass back from the face neighbours of the same level that may give (valid on this level, uncovered, not in a body, with
 * rho_s > 0): it is refilled to X_min rho_c, X_min the smallest mass fraction of s among those neighbours and rho_c the density of
 * its other species (no new local minimum of the mass fraction is created); each neighbour gives from its excess
 * rho_s,n - X_min rho_n, in proportion to it, at most 1 / (2 dim) of it to one cell (so that a neighbour of several cells cannot
 * be overdrawn). The mass moves with the velocity and the specific total (and internal) energy of the giving neighbour: mass,
 * momentum and energy of every species are conserved exactly; the momentum and energy the cell already had stay in it (the
 * traces of the cell then take the velocity and temperature of the gas, slaveCellTraces, conservatively). Where the neighbours
 * cannot cover the deficit the positivity repair (floor) is the safety net. Generic: no species is named. Counts and moved mass
 * are reported with tulip.warnings.
 */
void AmrMultifluidSolver::redistributeOverdraft(int lev, Real time) {
  const int num_sp = m_state.registry().numSpecies();
  if (num_sp == 0) return;
  const auto &ba = m_state.speciesConserved(lev, 0).boxArray();
  const auto &dm = m_state.speciesConserved(lev, 0).DistributionMap();
  const auto period = geom[lev].periodicity();
  constexpr int nd = 2 * AMREX_SPACEDIM;

  // cells that may take part: valid on this level (ghosts: valid cells of other boxes), not covered by the finer level
  amrex::iMultiFab ok(ba, dm, 1, 1);
  ok.setVal(0);
  ok.setVal(1, 0);
  ok.FillBoundary(period);
  if (lev < finest_level) {
    const amrex::iMultiFab fine = amrex::makeFineMask(ba, dm, amrex::IntVect(1), boxArray(lev + 1), refRatio(lev), period, 1, 0);
    for (amrex::MFIter mfi(ok); mfi.isValid(); ++mfi) {
      auto o = ok.array(mfi);
      auto f = fine.const_array(mfi);
      amrex::ParallelFor(amrex::grow(mfi.validbox(), 1), [=] AMREX_GPU_DEVICE(int i, int j, int k) { o(i, j, k) *= f(i, j, k); });
    }
  }
  const bool has_flags = (lev < static_cast<int>(m_cell_flags.size()) && m_cell_flags[lev].nComp() > 0 &&
                          m_cell_flags[lev].boxArray() == ba && m_cell_flags[lev].DistributionMap() == dm);
  if (has_flags) {
    for (amrex::MFIter mfi(ok); mfi.isValid(); ++mfi) {
      auto o = ok.array(mfi);
      auto fl = m_cell_flags[lev].const_array(mfi);
      amrex::ParallelFor(amrex::grow(mfi.validbox(), 1), [=] AMREX_GPU_DEVICE(int i, int j, int k) {
        if (fl.contains(i, j, k) && (fl(i, j, k) & CellFlags::InternalBoundary)) o(i, j, k) = 0;
      });
    }
  }

  // the state with one layer of the neighbouring boxes (the values before the repair, read by both sides)
  amrex::Vector<amrex::MultiFab> u(num_sp);
  for (int s = 0; s < num_sp; ++s) {
    u[s].define(ba, dm, NUM_FLUID_VARS, 1);
    amrex::MultiFab::Copy(u[s], m_state.speciesConserved(lev, s), 0, 0, NUM_FLUID_VARS, 0);
    u[s].FillBoundary(period);
  }
  amrex::MultiFab rho_all(ba, dm, 1, 1);
  rho_all.setVal(0.0);
  for (int s = 0; s < num_sp; ++s) {
    for (amrex::MFIter mfi(rho_all); mfi.isValid(); ++mfi) {
      auto ra = rho_all.array(mfi);
      auto us = u[s].const_array(mfi);
      amrex::ParallelFor(amrex::grow(mfi.validbox(), 1), [=] AMREX_GPU_DEVICE(int i, int j, int k) { ra(i, j, k) += amrex::max(us(i, j, k, D_INDEX), Real(0.0)); });
    }
  }

  // the mass each cell takes from each of its neighbours, per species (slot nd * s + 2 d + side; side 1 = the +d neighbour)
  amrex::MultiFab take(ba, dm, nd * num_sp, 1);
  take.setVal(0.0);
  amrex::Gpu::DeviceVector<int> d_cnt(2, 0);   // repaired (cell, species); of which not fully covered
  int *cnt = d_cnt.data();
  for (amrex::MFIter mfi(take); mfi.isValid(); ++mfi) {
    auto tk = take.array(mfi);
    auto o = ok.const_array(mfi);
    auto ra = rho_all.const_array(mfi);
    SpeciesConsArrays us{};
    for (int s = 0; s < num_sp; ++s) us[s] = u[s].const_array(mfi);
    amrex::ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) {
      if (!o(i, j, k)) return;
      for (int s = 0; s < num_sp; ++s) {
        const Real r = us[s](i, j, k, D_INDEX);
        if (!(r < 0.0)) continue;
        // the smallest mass fraction of s among the neighbours that may give
        Real xmin = 1.0;
        bool any = false;
        for (int q = 0; q < nd; ++q) {
          const int d = q / 2, side = q % 2, sg = side ? 1 : -1;
          const int a = i + (d == 0) * sg, b = j + (d == 1) * sg, c = k + (d == 2) * sg;
          const Real rn = us[s](a, b, c, D_INDEX);
          if (!o(a, b, c) || !(rn > 0.0) || !(ra(a, b, c) > 0.0)) continue;
          xmin = amrex::min(xmin, rn / ra(a, b, c));
          any = true;
        }
        amrex::Gpu::Atomic::Add(cnt, 1);
        if (!any) { amrex::Gpu::Atomic::Add(cnt + 1, 1); continue; }
        const Real need = xmin * ra(i, j, k) - r;   // ra excludes the negative r
        Real share[nd], avail = 0.0;
        for (int q = 0; q < nd; ++q) {
          share[q] = 0.0;
          const int d = q / 2, side = q % 2, sg = side ? 1 : -1;
          const int a = i + (d == 0) * sg, b = j + (d == 1) * sg, c = k + (d == 2) * sg;
          const Real rn = us[s](a, b, c, D_INDEX);
          if (!o(a, b, c) || !(rn > 0.0)) continue;
          share[q] = amrex::max(rn - xmin * ra(a, b, c), Real(0.0)) / nd;
          avail += share[q];
        }
        if (!(avail > 0.0)) { amrex::Gpu::Atomic::Add(cnt + 1, 1); continue; }
        const Real got = amrex::min(need, avail);
        if (got < -r) amrex::Gpu::Atomic::Add(cnt + 1, 1);   // still negative: the floor acts
        for (int q = 0; q < nd; ++q) tk(i, j, k, nd * s + q) = got * share[q] / avail;
      }
    });
  }
  take.FillBoundary(period);

  // the transfer: the cell gains what it takes, the neighbour loses it, with the neighbour's velocity and specific energies
  amrex::Gpu::DeviceVector<Real> d_moved(num_sp, 0.0);
  Real *moved = d_moved.data();
  const Real vol = AMREX_D_TERM(geom[lev].CellSize(0), *geom[lev].CellSize(1), *geom[lev].CellSize(2));
  for (amrex::MFIter mfi(take); mfi.isValid(); ++mfi) {
    auto tk = take.const_array(mfi);
    SpeciesConsArrays us{};
    SpeciesRhsArrays cs{};
    for (int s = 0; s < num_sp; ++s) { us[s] = u[s].const_array(mfi); cs[s] = m_state.speciesConserved(lev, s).array(mfi); }
    amrex::ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) {
      for (int s = 0; s < num_sp; ++s) {
        for (int q = 0; q < nd; ++q) {
          const int d = q / 2, side = q % 2, sg = side ? 1 : -1;
          const int a = i + (d == 0) * sg, b = j + (d == 1) * sg, c = k + (d == 2) * sg;
          // gained from neighbour (a,b,c): this cell's slot q
          const Real g = tk(i, j, k, nd * s + q);
          if (g > 0.0) {
            const Real rn = us[s](a, b, c, D_INDEX);
            for (int v = 0; v < NUM_FLUID_VARS; ++v) cs[s](i, j, k, v) += g * us[s](a, b, c, v) / rn;
            amrex::Gpu::Atomic::Add(moved + s, g * vol);
          }
          // given to neighbour (a,b,c): its slot pointing back to this cell (same direction, other side)
          const Real l = tk(a, b, c, nd * s + 2 * d + (1 - side));
          if (l > 0.0) {
            const Real r = us[s](i, j, k, D_INDEX);
            for (int v = 0; v < NUM_FLUID_VARS; ++v) cs[s](i, j, k, v) -= l * us[s](i, j, k, v) / r;
          }
        }
      }
    });
  }

  if (m_warnings) {
    int h_cnt[2] = {0, 0};
    amrex::Vector<Real> h_moved(num_sp);
    amrex::Gpu::copy(amrex::Gpu::deviceToHost, d_cnt.begin(), d_cnt.end(), h_cnt);
    amrex::Gpu::copy(amrex::Gpu::deviceToHost, d_moved.begin(), d_moved.end(), h_moved.begin());
    amrex::ParallelDescriptor::ReduceIntSum(h_cnt, 2);
    amrex::ParallelDescriptor::ReduceRealSum(h_moved.data(), num_sp);
    if (h_cnt[0] > 0) {
      amrex::Print(warningStream()) << "[TULIP WARNING] Reflux overdraft on Level " << lev << " at t=" << time << ": " << h_cnt[0]
                                    << " (cell, species) refilled from their neighbours (" << h_cnt[1]
                                    << " not fully: floor); mass moved:";
      for (int s = 0; s < num_sp; ++s)
        if (h_moved[s] > 0.0) amrex::Print(warningStream()) << " " << m_state.registry().getSpecies(s).name << " " << h_moved[s];
      amrex::Print(warningStream()) << "\n";
    }
  }
}

} // namespace Tulip
