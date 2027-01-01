/**
 * @file SolverBoundaries.cpp
 * @brief AmrMultifluidSolver, part: ghost cells (physical boundaries), internal boundaries (obstacle), absorbing layer.
 *        (The solver is split over the files src/Numerics/AmrMultifluidSolver.cpp and src/Numerics/Solver*.cpp; the class is declared
 *        in AmrMultifluidSolver.H and the device helpers they share are in SolverDetail.H.)
 *
 * References:
 *   Mittal & Iaccarino (2005), Annu. Rev. Fluid Mech. 37, 239: immersed boundaries (state-masked, staircase variant).
 *   Mignone, Bodo, Massaglia, et al. (2007), ApJS 170, 228: internal boundaries of PLUTO, the model of the obstacle cells.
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

namespace {
/**
 * @brief Ghost cells of a fine level are interpolated from the coarse gas in its own variables (density, velocity, specific internal
 *        energy), not component by component in the conserved ones: the pre-interpolation hook of amrex::FillPatchTwoLevels.
 *
 * Why. cell_cons_interp limits each conserved component (rho, m, E) of a species separately. Where the density of a species
 * changes by orders of magnitude over the coarse stencil (a composition front at the edge of a fine level), the interpolated
 * momentum and energy no longer belong to the interpolated density: the ghost cell has a velocity and a temperature the coarse gas
 * does not have. Measured (hydrogen-helium planet in a stellar wind, a level-3 cell at a level-2 face): neutral H at 1e-4 of the cell with a
 * ghost velocity ~ 75 times the flow and E - rho u^2 / 2 at -1.9e5 code units of temperature (its interpolated dual energy positive,
 * so no floor caught it); the HLL energy flux of that face then carried -1.5e5 times the specific energy of the flow into the cell
 * (H at T = 6e3 after one fluid stage; the neutrals at 8e6 K once H became a trace). Interpolating rho, u and e with the same
 * limited slopes keeps the velocity and the temperature of every ghost cell between those of the coarse cells it comes from.
 *
 * Conservation is not affected: ghost cells only give the fine fluxes their outer states; mass, momentum and energy across the
 * coarse/fine boundary are made consistent by the reflux. The cells of a new fine level (regrid) keep the conservative
 * interpolation. e is the thermal energy the solver uses (thermalEnergy: E - rho u^2 / 2, or the advanced internal energy where
 * that is round-off); the advanced internal energy is interpolated as its own specific value.
 */
struct GhostToPrimitive {
  Real dsel;
  void operator()(amrex::FArrayBox &fab, const amrex::Box &bx, int icomp, int ncomp) const {
    amrex::ignore_unused(ncomp);
    auto u = fab.array(icomp);
    const Real ds = dsel;
    amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
      const Real r = u(i, j, k, D_INDEX);
      if (!(r > 0.0)) {
        for (int c = MX_INDEX; c < NUM_FLUID_VARS; ++c) u(i, j, k, c) = 0.0;
        return;
      }
      const Real vx = u(i, j, k, MX_INDEX) / r, vy = u(i, j, k, MY_INDEX) / r, vz = u(i, j, k, MZ_INDEX) / r;
      const Real ke = Real(0.5) * r * (vx * vx + vy * vy + vz * vz);
      const Real eth = amrex::max(thermalEnergy(u(i, j, k, ENG_INDEX), ke, u(i, j, k, DUAL_INDEX), ds), Real(0.0));
      u(i, j, k, MX_INDEX) = vx;
      u(i, j, k, MY_INDEX) = vy;
      u(i, j, k, MZ_INDEX) = vz;
      u(i, j, k, ENG_INDEX) = eth / r;
      u(i, j, k, DUAL_INDEX) = amrex::max(u(i, j, k, DUAL_INDEX), Real(0.0)) / r;
    });
  }
};

/// Post-interpolation hook: the interpolated (rho, u, e, e_dual) of the ghost cells back to the conserved variables
struct GhostToConserved {
  void operator()(amrex::FArrayBox &fab, const amrex::Box &bx, int icomp, int ncomp) const {
    amrex::ignore_unused(ncomp);
    auto u = fab.array(icomp);
    amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
      const Real r = amrex::max(u(i, j, k, D_INDEX), Real(0.0));
      const Real vx = u(i, j, k, MX_INDEX), vy = u(i, j, k, MY_INDEX), vz = u(i, j, k, MZ_INDEX);
      u(i, j, k, D_INDEX) = r;
      u(i, j, k, MX_INDEX) = r * vx;
      u(i, j, k, MY_INDEX) = r * vy;
      u(i, j, k, MZ_INDEX) = r * vz;
      u(i, j, k, ENG_INDEX) = r * (u(i, j, k, ENG_INDEX) + Real(0.5) * (vx * vx + vy * vy + vz * vz));
      u(i, j, k, DUAL_INDEX) = r * u(i, j, k, DUAL_INDEX);
    });
  }
};

/**
 * @brief Index along direction d of the cell that a ghost cell behind a face of another direction copies from: its own index, and behind
 *        a non-periodic face of d the last cell of the domain. The cell it copies from may lie beyond the edge of the box: the ghost
 *        cells inside the domain and behind the periodic faces are filled before the physical boundaries. The tangential derivatives of
 *        the ambipolar terms (ambipolarRate) read these ghost cells, so they must not depend on how the grid is cut into boxes.
 */
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
int tangentialIndex(int i, int d, const amrex::IntVect &dom_lo, const amrex::IntVect &dom_hi,
                    const amrex::GpuArray<int, AMREX_SPACEDIM> &per) {
  if (d >= AMREX_SPACEDIM || per[d]) return i;
  return amrex::max(dom_lo[d], amrex::min(i, dom_hi[d]));
}
} // namespace

/**
 * @brief Flags mesh cells located inside solid obstacles or immersed bodies.
 * Calls ProblemObstacle on GPU for cell centroids and sets CellFlags::InternalBoundary bitmask.
 */
void AmrMultifluidSolver::tagInternalBoundaryCells(int lev, Real time) {
  if (lev >= static_cast<int>(m_cell_flags.size()) || m_cell_flags[lev].nComp() == 0)
    return;
  // Reset all cell bitflags to default unflagged state
  m_cell_flags[lev].setVal(CellFlags::None);
  if (!hasExcludedCells()) return;

  const auto dx = geom[lev].CellSizeArray();
  const auto prob_lo = geom[lev].ProbLoArray();
  const CellMetric mt = cellMetric(lev);
  ProblemParams prob = m_prob_params;

  // Check 2 ghost cell radius surrounding boxes to support stencil evaluations
  for (amrex::MFIter mfi(m_cell_flags[lev]); mfi.isValid(); ++mfi) {
    const auto &box = mfi.growntilebox(2);
    auto flag_arr = m_cell_flags[lev].array(mfi);
    amrex::ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
      Real x, y, z;
      mt.center(i, j, k, x, y, z);
      ObstacleState obs;
      // If cell centroid is inside the obstacle geometry, mark with InternalBoundary flag
      if (excludedCell(mt, x, y, z, time, 0, obs, prob)) {
        flag_arr(i, j, k) |= CellFlags::InternalBoundary;
      }
    });
  }
  m_cell_flags[lev].FillBoundary(geom[lev].periodicity());
}

/**
 * @brief Zeroes spatial RHS for cells flagged with CellFlags::InternalBoundary or inside ProblemObstacle.
 * Prevents numerical flux advection and source updates inside rigid solid obstacles.
 */
void AmrMultifluidSolver::resetInternalBoundaryRHS(
    int lev, Real time, amrex::Vector<amrex::MultiFab> &rhs_species,
    amrex::MultiFab &rhs_mag, amrex::MultiFab *rhs_ee, amrex::MultiFab *rhs_etot) {
  if (!hasExcludedCells()) return;

  bool has_flags =
      (lev < static_cast<int>(m_cell_flags.size()) && m_cell_flags[lev].nComp() > 0 &&
       m_cell_flags[lev].boxArray() == rhs_mag.boxArray() &&
       m_cell_flags[lev].DistributionMap() == rhs_mag.DistributionMap());
  bool check_obs = hasExcludedCells();
  const auto prob_lo = geom[lev].ProbLoArray();
  const CellMetric mt = cellMetric(lev);
  const auto dx = geom[lev].CellSizeArray();
  ProblemParams prob = m_prob_params;

  int num_sp = rhs_species.size();
  for (amrex::MFIter mfi(rhs_mag); mfi.isValid(); ++mfi) {
    const auto &box = mfi.validbox();
    auto flag_arr = has_flags ? m_cell_flags[lev].const_array(mfi)
                              : amrex::Array4<const int>{};
    auto mag_rhs_arr = rhs_mag.array(mfi);

    // Reset species conserved variable RHS to 0 for all species in obstacle
    for (int s = 0; s < num_sp; ++s) {
      auto sp_rhs_arr = rhs_species[s].array(mfi);
      amrex::ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
        bool is_ib_cell = (has_flags && (flag_arr(i, j, k) & CellFlags::InternalBoundary));
        if (!is_ib_cell && check_obs) {
          Real x, y, z;
          mt.center(i, j, k, x, y, z);
          ObstacleState obs;
          if (excludedCell(mt, x, y, z, time, s, obs, prob)) {
            is_ib_cell = true;
          }
        }
        if (is_ib_cell) {
          for (int c = 0; c < NUM_FLUID_VARS; ++c) {
            sp_rhs_arr(i, j, k, c) = 0.0;
          }
        }
      });
    }

    // Reset magnetic field and GLM scalar RHS to 0
    amrex::ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
      bool is_ib_cell = (has_flags && (flag_arr(i, j, k) & CellFlags::InternalBoundary));
      if (!is_ib_cell && check_obs) {
        Real x, y, z;
        mt.center(i, j, k, x, y, z);
        ObstacleState obs;
        if (excludedCell(mt, x, y, z, time, 0, obs, prob)) {
          is_ib_cell = true;
        }
      }
      if (is_ib_cell) {
        for (int c = 0; c < NUM_MAG_VARS; ++c) {
          mag_rhs_arr(i, j, k, c) = 0.0;
        }
      }
    });

    // Reset electron energy and total-energy RHS to 0 if enabled
    if (rhs_ee || rhs_etot) {
      amrex::Array4<Real> ee_rhs_arr = rhs_ee ? rhs_ee->array(mfi) : amrex::Array4<Real>{};
      amrex::Array4<Real> etot_rhs_arr = rhs_etot ? rhs_etot->array(mfi) : amrex::Array4<Real>{};
      const bool has_ee = (rhs_ee != nullptr);
      const bool has_etot = (rhs_etot != nullptr);
      amrex::ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
        bool is_ib_cell = (has_flags && (flag_arr(i, j, k) & CellFlags::InternalBoundary));
        if (!is_ib_cell && check_obs) {
          Real x, y, z;
          mt.center(i, j, k, x, y, z);
          ObstacleState obs;
          if (excludedCell(mt, x, y, z, time, 0, obs, prob)) {
            is_ib_cell = true;
          }
        }
        if (is_ib_cell) {
          if (has_ee) ee_rhs_arr(i, j, k, 0) = 0.0;
          if (has_etot) etot_rhs_arr(i, j, k) = 0.0;
        }
      });
    }
  }
}

/**
 * @brief Enforces prescribed fixed physical state for cells inside the internal
 * boundary obstacle: the user prescribes fixed physical variables inside the obstacle.
 */
void AmrMultifluidSolver::applyInternalBoundary(int lev, Real time) {
  if (!hasExcludedCells()) return;

  const auto dx = geom[lev].CellSizeArray();
  const auto prob_lo = geom[lev].ProbLoArray();
  const CellMetric mt = cellMetric(lev);
  auto &mag_mf = m_state.magneticField(lev);
  int num_sp = m_state.registry().numSpecies();
  ProblemParams prob = m_prob_params;

  // 1. Magnetic Field Pass: fix Bx, By, Bz, psi from ProblemObstacle
  for (amrex::MFIter mfi(mag_mf); mfi.isValid(); ++mfi) {
    const auto &box = mfi.validbox();
    auto mag_arr = mag_mf.array(mfi);

    amrex::ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
      Real x, y, z;
      mt.center(i, j, k, x, y, z);

      ObstacleState obs;
      if (excludedCell(mt, x, y, z, time, 0, obs, prob)) {
        mag_arr(i, j, k, BX_INDEX) = obs.mag.Bx;
        mag_arr(i, j, k, BY_INDEX) = obs.mag.By;
        mag_arr(i, j, k, BZ_INDEX) = obs.mag.Bz;
        mag_arr(i, j, k, PSI_INDEX) = obs.mag.psi;
      }
    });
  }

  // 2. Species Pass: for all species (ions, neutrals), fix rho, mom, energy
  for (int s = 0; s < num_sp; ++s) {
    const auto &sp = m_state.registry().getSpecies(s);
    Real gamma = sp.eos ? sp.eos->gamma() : (5.0 / 3.0);
    bool sp_is_charged = sp.is_charged;
    auto &cons_mf = m_state.speciesConserved(lev, s);

    for (amrex::MFIter mfi(cons_mf); mfi.isValid(); ++mfi) {
      const auto &box = mfi.validbox();
      auto cons_arr = cons_mf.array(mfi);

      amrex::ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
        Real x, y, z;
        mt.center(i, j, k, x, y, z);

        ObstacleState obs;
        if (excludedCell(mt, x, y, z, time, s, obs, prob)) {
          IdealGasEOS sp_eos(gamma);
          SpeciesConservedState cons = MultifluidState::primitiveToConserved(obs.prim, sp_eos);
          cons_arr(i, j, k, D_INDEX) = cons.rho;
          cons_arr(i, j, k, MX_INDEX) = cons.mx;
          cons_arr(i, j, k, MY_INDEX) = cons.my;
          cons_arr(i, j, k, MZ_INDEX) = cons.mz;
          cons_arr(i, j, k, ENG_INDEX) = cons.energy;
          cons_arr(i, j, k, DUAL_INDEX) = cons.eint;
        }
      });
    }
  }

  // 3. Electron pass: inside the body S_e follows from the prescribed species states (already set above) and the body electron
  // temperature: ObstacleState::T_e if the hook set `has_T_e`, otherwise the ion temperature of the body state
  if (m_state.hasElectrons()) {
    const Real gamma_e = m_gamma_e;
    amrex::GpuArray<Real, kMaxSpecies> gamma_arr{}, qm_arr{}, mass_arr{};
    for (int s = 0; s < num_sp; ++s) {
      const auto &sp = m_state.registry().getSpecies(s);
      gamma_arr[s] = sp.eos->gamma();
      qm_arr[s] = sp.q_over_m;
      mass_arr[s] = sp.mass;
    }
    auto &ee_mf = m_state.electronEntropy(lev);

    for (amrex::MFIter mfi(ee_mf); mfi.isValid(); ++mfi) {
      const auto &box = mfi.validbox();
      auto ee_arr = ee_mf.array(mfi);
      auto mag_arr = mag_mf.const_array(mfi);
      amrex::GpuArray<amrex::Array4<const Real>, kMaxSpecies> cons_ptrs{};
      for (int s = 0; s < num_sp; ++s) cons_ptrs[s] = m_state.speciesConserved(lev, s).const_array(mfi);

      amrex::ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
        Real x, y, z;
        mt.center(i, j, k, x, y, z);

        ObstacleState obs;
        if (excludedCell(mt, x, y, z, time, 0, obs, prob)) {
          Real n_e = 0.0;
          const Real T_ion = chargedTemperatureAt(cons_ptrs, mag_arr, num_sp, gamma_arr, qm_arr, mass_arr, i, j, k, n_e);
          const Real T_e = obs.has_T_e ? obs.T_e : T_ion;
          ee_arr(i, j, k, 0) = electronEntropyFromPressure(n_e * T_e, n_e, gamma_e);
        }
      });
    }
  }

  // Cells below the interface to the spherical shell: the solution of the shell
  if (m_coupling.r_interface > 0.0) applyShellState(lev, time);

  // Synchronize ghost cells across boxes/ranks after boundary assignment
  for (int s = 0; s < num_sp; ++s) {
    m_state.speciesConserved(lev, s).FillBoundary(geom[lev].periodicity());
  }
  mag_mf.FillBoundary(geom[lev].periodicity());
  if (m_state.hasElectrons()) {
    m_state.electronEntropy(lev).FillBoundary(geom[lev].periodicity());
  }
}

void AmrMultifluidSolver::fillGhostCells(int lev, Real time) {
  int num_sp = m_state.registry().numSpecies();
  if (m_is_shell) {
    fillShellGhosts(time);
    return;
  }

  if (lev == 0) {
    // Level 0: exchange ghost cells across parallel AMR boxes for periodic boundaries
    for (int s = 0; s < num_sp; ++s) {
      m_state.speciesConserved(lev, s).FillBoundary(geom[lev].periodicity());
    }
    m_state.magneticField(lev).FillBoundary(geom[lev].periodicity());
    if (m_electrons_evolved) {
      m_state.electronEntropy(lev).FillBoundary(geom[lev].periodicity());
    }
  } else {
    // Coarse-Fine FillPatching between level (lev-1) and level lev:
    // Interpolates fine ghost cells from coarser level data in space and time
    amrex::PhysBCFunctNoOp null_bc;
    // While the finer levels sub-cycle, the coarse data are interpolated linearly in time between the copy taken at the
    // start of the coarse hydrodynamic step and the post-hydro coarse state (see LevelOldState)
    const bool two_time = (lev - 1 < static_cast<int>(m_old.size()) && m_old[lev - 1].valid);
    for (int s = 0; s < num_sp; ++s) {
      amrex::Vector<amrex::MultiFab *> cmf;
      amrex::Vector<Real> ct;
      if (two_time) {
        cmf = {&m_old[lev - 1].cons[s], &m_state.speciesConserved(lev - 1, s)};
        ct = {m_old[lev - 1].t_old, m_old[lev - 1].t_new};
      } else {
        cmf = {&m_state.speciesConserved(lev - 1, s)};
        ct = {time};
      }
      amrex::Vector<amrex::MultiFab *> fmf = {
          &m_state.speciesConserved(lev, s)};
      amrex::Vector<Real> ft = {time};

      // cell_cons_interp in the variables of the gas (GhostToPrimitive / GhostToConserved): rho, u and e, limited slopes
      if (m_nesting_repair) {
        fillPatchAllLevels(lev, time, [&](int l) -> amrex::MultiFab & { return m_state.speciesConserved(l, s); },
                           NUM_FLUID_VARS, m_bcrec);
        continue;
      }
      amrex::FillPatchTwoLevels(
          m_state.speciesConserved(lev, s), time, cmf, ct, fmf, ft, 0, 0,
          NUM_FLUID_VARS, geom[lev - 1], geom[lev], null_bc, 0, null_bc, 0,
          refRatio(lev - 1), &amrex::cell_cons_interp, m_bcrec, 0, GhostToPrimitive{dualSelect()}, GhostToConserved{});
    }

    // Magnetic field boundary condition records: periodic or first-order extrapolation
    amrex::Vector<amrex::BCRec> mag_bcrec(NUM_MAG_VARS);
    for (int n = 0; n < NUM_MAG_VARS; ++n) {
      for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
        if (geom[0].isPeriodic(idim)) {
          mag_bcrec[n].setLo(idim, amrex::BCType::int_dir);
          mag_bcrec[n].setHi(idim, amrex::BCType::int_dir);
        } else {
          mag_bcrec[n].setLo(idim, amrex::BCType::foextrap);
          mag_bcrec[n].setHi(idim, amrex::BCType::foextrap);
        }
      }
    }

    amrex::Vector<amrex::MultiFab *> cmf_mag;
    amrex::Vector<Real> ct;
    if (two_time) {
      cmf_mag = {&m_old[lev - 1].mag, &m_state.magneticField(lev - 1)};
      ct = {m_old[lev - 1].t_old, m_old[lev - 1].t_new};
    } else {
      cmf_mag = {&m_state.magneticField(lev - 1)};
      ct = {time};
    }
    amrex::Vector<amrex::MultiFab *> fmf_mag = {&m_state.magneticField(lev)};
    amrex::Vector<Real> ft = {time};

    // Conservative interpolation of magnetic fields B and GLM psi across refinement boundaries
    if (m_nesting_repair) {
      fillPatchAllLevels(lev, time, [&](int l) -> amrex::MultiFab & { return m_state.magneticField(l); }, NUM_MAG_VARS,
                         mag_bcrec);
    } else {
      amrex::FillPatchTwoLevels(
          m_state.magneticField(lev), time, cmf_mag, ct, fmf_mag, ft, 0, 0,
          NUM_MAG_VARS, geom[lev - 1], geom[lev], null_bc, 0, null_bc, 0,
          refRatio(lev - 1), &amrex::cell_cons_interp, mag_bcrec, 0);
    }

    if (m_electrons_evolved) {
      amrex::Vector<amrex::BCRec> ee_bcrec(1);
      for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
        if (geom[0].isPeriodic(idim)) {
          ee_bcrec[0].setLo(idim, amrex::BCType::int_dir);
          ee_bcrec[0].setHi(idim, amrex::BCType::int_dir);
        } else {
          ee_bcrec[0].setLo(idim, amrex::BCType::foextrap);
          ee_bcrec[0].setHi(idim, amrex::BCType::foextrap);
        }
      }
      amrex::Vector<amrex::MultiFab *> cmf_ee;
      if (two_time) {
        cmf_ee = {&m_old[lev - 1].ee, &m_state.electronEntropy(lev - 1)};
      } else {
        cmf_ee = {&m_state.electronEntropy(lev - 1)};
      }
      amrex::Vector<amrex::MultiFab *> fmf_ee = {&m_state.electronEntropy(lev)};
      // Conservative interpolation of electron thermal energy
      if (m_nesting_repair) {
        fillPatchAllLevels(lev, time, [&](int l) -> amrex::MultiFab & { return m_state.electronEntropy(l); }, 1, ee_bcrec);
      } else {
        amrex::FillPatchTwoLevels(m_state.electronEntropy(lev), time, cmf_ee, ct,
                                  fmf_ee, ft, 0, 0, 1, geom[lev - 1], geom[lev],
                                  null_bc, 0, null_bc, 0, refRatio(lev - 1),
                                  &amrex::cell_cons_interp, ee_bcrec, 0);
      }
    }
  }

  // Apply physical boundary conditions to non-periodic boundaries
  const auto &domain = geom[lev].Domain();
  const auto dom_lo = domain.smallEnd();
  const auto dom_hi = domain.bigEnd();
  const auto is_per = geom[lev].isPeriodic();
  const auto per = geom[lev].isPeriodicArray();
  const auto dx = geom[lev].CellSizeArray();
  const auto prob_lo = geom[lev].ProbLoArray();
  const CellMetric mt = cellMetric(lev);
  ProblemParams prob = m_prob_params;
  // Field on an open_inflow face: where the plasma of the (already filled) species ghost cell flows in, the field ghost cell gets
  // the field of the problem's inflow state, as on a userdef face; elsewhere it is zero-gradient. Only if the field is evolved.
  const bool field_evolved = (m_state.registry().numChargedSpecies() > 0);
  amrex::GpuArray<Real, kMaxSpecies> sp_qm{};
  for (int s = 0; s < num_sp; ++s) sp_qm[s] = m_state.registry().getSpecies(s).q_over_m;

  // Generic lambda to populate ghost cells on physical domain boundaries for fluids or B-field
  auto fill_fab_bcs = [&](amrex::MultiFab &mf, int s_idx, bool is_mag = false) {
    const Species *sp_ptr = (!is_mag && s_idx >= 0)
                                ? &m_state.registry().getSpecies(s_idx)
                                : nullptr;
    int ncomp = is_mag ? NUM_MAG_VARS : NUM_FLUID_VARS;
    Real sp_gamma = (sp_ptr && sp_ptr->eos) ? sp_ptr->eos->gamma() : (5.0 / 3.0);
    bool sp_is_charged = sp_ptr ? sp_ptr->is_charged : false;
    const bool mag_inflow = is_mag && field_evolved;

    for (amrex::MFIter mfi(mf); mfi.isValid(); ++mfi) {
      const auto &bx = mfi.fabbox();
      auto arr = mf.array(mfi);
      // species ghost cells (filled before the field) for the inflow test of the field on an open_inflow face
      SpeciesConsArrays sp_arr{};
      if (mag_inflow) {
        for (int s = 0; s < num_sp; ++s) sp_arr[s] = m_state.speciesConserved(lev, s).const_array(mfi);
      }

      // Loop over spatial coordinate directions (x, y, z)
      for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
        if (!is_per[idim]) {
          int ilo = dom_lo[idim];
          int ihi = dom_hi[idim];
          BoundaryType bc_lo = m_bc_type[idim][0];
          BoundaryType bc_hi = m_bc_type[idim][1];

          amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
            int idx[3] = {i, j, k};
            // Indices along the face (tangentialIndex)
            const int ic = tangentialIndex(i, 0, dom_lo, dom_hi, per);
            const int jc = tangentialIndex(j, 1, dom_lo, dom_hi, per);
            const int kc = tangentialIndex(k, 2, dom_lo, dom_hi, per);

            // Case A: Lower boundary ghost cell in dimension idim
            if (idx[idim] < ilo) {
              if (bc_lo == BoundaryType::UserDef) {
                // User-defined boundary: query user callback hook for inflow/outflow state
                Real x, y, z;
                mt.center(i, j, k, x, y, z);
                SpeciesPrimitiveState prim;
                MagneticState mag;
                ProblemUserBoundary(idim, 0, x, y, z, time, s_idx, prim, mag,
                                    prob);
                if (is_mag) {
                  arr(i, j, k, BX_INDEX) = mag.Bx;
                  arr(i, j, k, BY_INDEX) = mag.By;
                  arr(i, j, k, BZ_INDEX) = mag.Bz;
                  arr(i, j, k, PSI_INDEX) = mag.psi;
                } else if (sp_ptr) {
                  if (prim.rho <= 0.0 || prim.pressure <= 0.0) {
                    // Species-decoupled fallback: zero-gradient outflow for
                    // non-injected species
                    for (int c = 0; c < NUM_FLUID_VARS; ++c) {
                      Real val_ilo =
                          arr((idim == 0 ? ilo : ic), (idim == 1 ? ilo : jc),
                              (idim == 2 ? ilo : kc), c);
                      arr(i, j, k, c) = val_ilo;
                    }
                  } else {
                    // Convert prescribed primitive state to conserved variables
                                    IdealGasEOS sp_eos(sp_gamma);
                    SpeciesConservedState cons =
                        MultifluidState::primitiveToConserved(prim, sp_eos);
                    arr(i, j, k, D_INDEX) = cons.rho;
                    arr(i, j, k, MX_INDEX) = cons.mx;
                    arr(i, j, k, MY_INDEX) = cons.my;
                    arr(i, j, k, MZ_INDEX) = cons.mz;
                    arr(i, j, k, ENG_INDEX) = cons.energy;
                    arr(i, j, k, DUAL_INDEX) = cons.eint;
                  }
                }
              } else if (bc_lo == BoundaryType::Reflective) {
                // Specular reflection across lower boundary plane: invert normal vector components
                int dist = ilo - idx[idim];
                int i_ref = (idim == 0) ? (ilo + dist - 1) : ic;
                int j_ref = (idim == 1) ? (ilo + dist - 1) : jc;
                int k_ref = (idim == 2) ? (ilo + dist - 1) : kc;
                for (int c = 0; c < ncomp; ++c) {
                  Real val = arr(i_ref, j_ref, k_ref, c);
                  if (!is_mag && c == (MX_INDEX + idim)) {
                    // Invert normal momentum component
                    arr(i, j, k, c) = -val;
                  } else if (is_mag && c == (BX_INDEX + idim)) {
                    // Invert normal magnetic field component
                    arr(i, j, k, c) = -val;
                  } else if (is_mag && c == PSI_INDEX) {
                    // Zero GLM divergence potential at wall
                    arr(i, j, k, c) = 0.0;
                  } else {
                    // Tangential velocity, tangential B, density, and energy remain symmetric
                    arr(i, j, k, c) = val;
                  }
                }
              } else {
                // ZeroGradient / Absorbing / Outflow: zero-gradient Neumann extrapolation
                for (int c = 0; c < ncomp; ++c) {
                  if (is_mag && c == PSI_INDEX) {
                    arr(i, j, k, c) = 0.0;
                  } else {
                    Real val_ilo =
                        arr((idim == 0 ? ilo : ic), (idim == 1 ? ilo : jc),
                            (idim == 2 ? ilo : kc), c);
                    arr(i, j, k, c) = val_ilo;
                  }
                }
                if (bc_lo == BoundaryType::Diode && !is_mag) diodeVelocity(arr, i, j, k, idim, +1);
                if (bc_lo == BoundaryType::OpenInflow && mag_inflow && plasmaFlowsIn(sp_arr, num_sp, sp_qm, i, j, k, idim, +1)) {
                  // the plasma flows in: it brings the field of the inflow state (ProblemUserBoundary, as for userdef)
                  Real x, y, z;
                  mt.center(i, j, k, x, y, z);
                  SpeciesPrimitiveState prim;
                  MagneticState mag;
                  ProblemUserBoundary(idim, 0, x, y, z, time, s_idx, prim, mag, prob);
                  arr(i, j, k, BX_INDEX) = mag.Bx;
                  arr(i, j, k, BY_INDEX) = mag.By;
                  arr(i, j, k, BZ_INDEX) = mag.Bz;
                  arr(i, j, k, PSI_INDEX) = mag.psi;
                }
                if (bc_lo == BoundaryType::OpenInflow && !is_mag && sp_ptr) {
                  // zero-gradient copy; where the copied state flows into the domain, the state of the problem (e.g. an
                  // incoming wind) is prescribed instead (primitive -> conserved as for userdef); if the problem gives none
                  // for this species (rho or p <= 0) the inflow is stopped as at a diode
                  const Real mn = arr(i, j, k, MX_INDEX + idim);
                  if (mn * (+1) > 0.0) {
                    Real x, y, z;
                    mt.center(i, j, k, x, y, z);
                    SpeciesPrimitiveState prim;
                    MagneticState mag;
                    ProblemUserBoundary(idim, 0, x, y, z, time, s_idx, prim, mag, prob);
                    if (prim.rho > 0.0 && prim.pressure > 0.0) {
                                        IdealGasEOS sp_eos(sp_gamma);
                      SpeciesConservedState cons = MultifluidState::primitiveToConserved(prim, sp_eos);
                      arr(i, j, k, D_INDEX) = cons.rho;
                      arr(i, j, k, MX_INDEX) = cons.mx;
                      arr(i, j, k, MY_INDEX) = cons.my;
                      arr(i, j, k, MZ_INDEX) = cons.mz;
                      arr(i, j, k, ENG_INDEX) = cons.energy;
                      arr(i, j, k, DUAL_INDEX) = cons.eint;
                    } else {
                      diodeVelocity(arr, i, j, k, idim, +1);
                    }
                  }
                }
              }
            // Case B: Upper boundary ghost cell in dimension idim
            } else if (idx[idim] > ihi) {
              if (bc_hi == BoundaryType::UserDef) {
                // User-defined boundary: query user callback hook for high boundary
                Real x, y, z;
                mt.center(i, j, k, x, y, z);
                SpeciesPrimitiveState prim;
                MagneticState mag;
                ProblemUserBoundary(idim, 1, x, y, z, time, s_idx, prim, mag,
                                    prob);
                if (is_mag) {
                  arr(i, j, k, BX_INDEX) = mag.Bx;
                  arr(i, j, k, BY_INDEX) = mag.By;
                  arr(i, j, k, BZ_INDEX) = mag.Bz;
                  arr(i, j, k, PSI_INDEX) = mag.psi;
                } else if (sp_ptr) {
                  if (prim.rho <= 0.0 || prim.pressure <= 0.0) {
                    // Species-decoupled fallback: zero-gradient outflow for
                    // non-injected species
                    for (int c = 0; c < NUM_FLUID_VARS; ++c) {
                      Real val_ihi =
                          arr((idim == 0 ? ihi : ic), (idim == 1 ? ihi : jc),
                              (idim == 2 ? ihi : kc), c);
                      arr(i, j, k, c) = val_ihi;
                    }
                  } else {
                    // Convert prescribed primitive state to conserved variables
                                    IdealGasEOS sp_eos(sp_gamma);
                    SpeciesConservedState cons =
                        MultifluidState::primitiveToConserved(prim, sp_eos);
                    arr(i, j, k, D_INDEX) = cons.rho;
                    arr(i, j, k, MX_INDEX) = cons.mx;
                    arr(i, j, k, MY_INDEX) = cons.my;
                    arr(i, j, k, MZ_INDEX) = cons.mz;
                    arr(i, j, k, ENG_INDEX) = cons.energy;
                    arr(i, j, k, DUAL_INDEX) = cons.eint;
                  }
                }
              } else if (bc_hi == BoundaryType::Reflective) {
                // Specular reflection across upper boundary plane: invert normal vector components
                int dist = idx[idim] - ihi;
                int i_ref = (idim == 0) ? (ihi - dist + 1) : ic;
                int j_ref = (idim == 1) ? (ihi - dist + 1) : jc;
                int k_ref = (idim == 2) ? (ihi - dist + 1) : kc;
                for (int c = 0; c < ncomp; ++c) {
                  Real val = arr(i_ref, j_ref, k_ref, c);
                  if (!is_mag && c == (MX_INDEX + idim)) {
                    // Invert normal momentum component
                    arr(i, j, k, c) = -val;
                  } else if (is_mag && c == (BX_INDEX + idim)) {
                    // Invert normal magnetic field component
                    arr(i, j, k, c) = -val;
                  } else if (is_mag && c == PSI_INDEX) {
                    // Zero GLM divergence potential at wall
                    arr(i, j, k, c) = 0.0;
                  } else {
                    // Tangential velocity, tangential B, density, and energy remain symmetric
                    arr(i, j, k, c) = val;
                  }
                }
              } else {
                // ZeroGradient / Absorbing / Outflow: zero-gradient Neumann extrapolation
                for (int c = 0; c < ncomp; ++c) {
                  if (is_mag && c == PSI_INDEX) {
                    arr(i, j, k, c) = 0.0;
                  } else {
                    Real val_ihi =
                        arr((idim == 0 ? ihi : ic), (idim == 1 ? ihi : jc),
                            (idim == 2 ? ihi : kc), c);
                    arr(i, j, k, c) = val_ihi;
                  }
                }
                if (bc_hi == BoundaryType::Diode && !is_mag) diodeVelocity(arr, i, j, k, idim, -1);
                if (bc_hi == BoundaryType::OpenInflow && mag_inflow && plasmaFlowsIn(sp_arr, num_sp, sp_qm, i, j, k, idim, -1)) {
                  // the plasma flows in: it brings the field of the inflow state (ProblemUserBoundary, as for userdef)
                  Real x, y, z;
                  mt.center(i, j, k, x, y, z);
                  SpeciesPrimitiveState prim;
                  MagneticState mag;
                  ProblemUserBoundary(idim, 1, x, y, z, time, s_idx, prim, mag, prob);
                  arr(i, j, k, BX_INDEX) = mag.Bx;
                  arr(i, j, k, BY_INDEX) = mag.By;
                  arr(i, j, k, BZ_INDEX) = mag.Bz;
                  arr(i, j, k, PSI_INDEX) = mag.psi;
                }
                if (bc_hi == BoundaryType::OpenInflow && !is_mag && sp_ptr) {
                  // zero-gradient copy; where the copied state flows into the domain, the state of the problem (e.g. an
                  // incoming wind) is prescribed instead (primitive -> conserved as for userdef); if the problem gives none
                  // for this species (rho or p <= 0) the inflow is stopped as at a diode
                  const Real mn = arr(i, j, k, MX_INDEX + idim);
                  if (mn * (-1) > 0.0) {
                    Real x, y, z;
                    mt.center(i, j, k, x, y, z);
                    SpeciesPrimitiveState prim;
                    MagneticState mag;
                    ProblemUserBoundary(idim, 1, x, y, z, time, s_idx, prim, mag, prob);
                    if (prim.rho > 0.0 && prim.pressure > 0.0) {
                                        IdealGasEOS sp_eos(sp_gamma);
                      SpeciesConservedState cons = MultifluidState::primitiveToConserved(prim, sp_eos);
                      arr(i, j, k, D_INDEX) = cons.rho;
                      arr(i, j, k, MX_INDEX) = cons.mx;
                      arr(i, j, k, MY_INDEX) = cons.my;
                      arr(i, j, k, MZ_INDEX) = cons.mz;
                      arr(i, j, k, ENG_INDEX) = cons.energy;
                      arr(i, j, k, DUAL_INDEX) = cons.eint;
                    } else {
                      diodeVelocity(arr, i, j, k, idim, -1);
                    }
                  }
                }
              }
            }
          });
        }
      }
    }
  };

  // Populate physical boundary conditions across all fluid species and magnetic fields
  for (int s = 0; s < num_sp; ++s) {
    fill_fab_bcs(m_state.speciesConserved(lev, s), s, false);
  }
  // field ghost cells of a userdef face, and of an open_inflow face where the plasma flows in: the `mag` of the call for species 0
  // (as for ProblemInitCell)
  fill_fab_bcs(m_state.magneticField(lev), 0, true);

  // Physical boundary conditions of the electron entropy density S_e = K_e n_e. The species and field ghost cells are
  // complete at this point. userdef, and an open_inflow ghost cell into which the plasma flows (plasmaFlowsIn): T_e from
  // ProblemUserBoundaryElectronTemperature (default: the ion temperature of the prescribed ghost state), S_e from the ghost n_e;
  // reflective: mirror image; zero-gradient/absorbing/outflow/diode and the outflowing part of open_inflow: copy of the nearest
  // interior cell (the same rule as the species densities, so the adiabat K_e is continued). A copy at an inflow would let the
  // incoming electrons keep the interior's entropy, a value that the boundary would then never correct.
  if (m_electrons_evolved) {
    auto &ee_mf = m_state.electronEntropy(lev);
    const Real gamma_e = m_gamma_e;
    amrex::GpuArray<Real, kMaxSpecies> gamma_arr{}, qm_arr{}, mass_arr{};
    for (int s = 0; s < num_sp; ++s) {
      const auto &sp = m_state.registry().getSpecies(s);
      gamma_arr[s] = sp.eos->gamma();
      qm_arr[s] = sp.q_over_m;
      mass_arr[s] = sp.mass;
    }
    for (amrex::MFIter mfi(ee_mf); mfi.isValid(); ++mfi) {
      const auto &bx = mfi.fabbox();
      auto arr = ee_mf.array(mfi);
      auto mag_arr = m_state.magneticField(lev).const_array(mfi);
      amrex::GpuArray<amrex::Array4<const Real>, kMaxSpecies> cons_ptrs{};
      for (int s = 0; s < num_sp; ++s) cons_ptrs[s] = m_state.speciesConserved(lev, s).const_array(mfi);
      for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
        if (!is_per[idim]) {
          int ilo = dom_lo[idim];
          int ihi = dom_hi[idim];
          BoundaryType bc_lo = m_bc_type[idim][0];
          BoundaryType bc_hi = m_bc_type[idim][1];
          amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
            int idx[3] = {i, j, k};
            const int ic = tangentialIndex(i, 0, dom_lo, dom_hi, per);
            const int jc = tangentialIndex(j, 1, dom_lo, dom_hi, per);
            const int kc = tangentialIndex(k, 2, dom_lo, dom_hi, per);
            const bool lo = (idx[idim] < ilo);
            const bool hi = (idx[idim] > ihi);
            if (!lo && !hi) return;
            const BoundaryType bc = lo ? bc_lo : bc_hi;
            const bool prescribed =
                (bc == BoundaryType::UserDef) ||
                (bc == BoundaryType::OpenInflow && plasmaFlowsIn(cons_ptrs, num_sp, qm_arr, i, j, k, idim, lo ? 1 : -1));
            if (prescribed) {
              Real x, y, z;
              mt.center(i, j, k, x, y, z);
              Real n_e = 0.0;
              const Real T_ion = chargedTemperatureAt(cons_ptrs, mag_arr, num_sp, gamma_arr, qm_arr, mass_arr, i, j, k, n_e);
              const Real T_e = ProblemUserBoundaryElectronTemperature(idim, lo ? 0 : 1, x, y, z, time, T_ion, prob);
              arr(i, j, k, 0) = electronEntropyFromPressure(n_e * T_e, n_e, gamma_e);
            } else if (bc == BoundaryType::Reflective) {
              const int dist = lo ? (ilo - idx[idim]) : (idx[idim] - ihi);
              const int ref = lo ? (ilo + dist - 1) : (ihi - dist + 1);
              arr(i, j, k, 0) = arr((idim == 0) ? ref : ic, (idim == 1) ? ref : jc, (idim == 2) ? ref : kc, 0);
            } else {
              const int edge = lo ? ilo : ihi;
              arr(i, j, k, 0) = arr((idim == 0) ? edge : ic, (idim == 1) ? edge : jc, (idim == 2) ? edge : kc, 0);
            }
          });
        }
      }
    }
  }

  // Ghost cells: the same repair as the valid cells (floors, trace groups, traces of the cell, dual-energy selection), without
  // counting or printing. The fine ghost cells interpolated from the coarser level (cell_cons_interp, each conserved component on
  // its own) can hold a trace species with E < rho u^2 / 2; the face fluxes and the pressure-split forces of the fine cells next
  // to the coarse/fine face read them. hydrogen-helium escape, 3D: 3e4-5e4 interpolated sub-cells of He3S, He+ and He++ had a
  // negative thermal energy at t = 4.6, and the fine cells at a level-3/4 face blew up (jobs 47776, 47779).
  {
    std::vector<amrex::MultiFab *> cptr(num_sp);
    for (int s = 0; s < num_sp; ++s) cptr[s] = &m_state.speciesConserved(lev, s);
    enforceSpeciesFloors(cptr, lev, time, m_state.speciesConserved(lev, 0).nGrow(), false, true);
  }
}

/**
 * @brief Absorbing layer (AbsorbingLayerSource.H) of level lev over dt_sub: U -> U_ref + (U - U_ref) exp(-nu dt_sub) in the cells of
 *        the layer, for the species, B1 and psi, and the electron entropy. A step calls it twice, over dt/2 before and after the
 *        fluid step (next to the damping of psi), so the deviation from the target decays by exp(-nu dt).
 *
 * The new state lies between two states of positive density and pressure, so it is one. Its internal energy (the advanced one of the
 * dual energy) follows from the changes dr, dm, dE of density, momentum and energy without a difference of large numbers:
 *   e_new = e + dE - u . dm + u^2 dr / 2 - |dm - u dr|^2 / (2 (rho + dr)).
 * Cells inside a body are skipped, and with skip_covered the cells below the next finer level (the second half step of the sub-cycled
 * step, in which they hold the average of the finished fine state). The layer calls hooks through a virtual host object, so this loop
 * runs on the host, like the explicit sources (GPU builds: managed memory).
 */
void AmrMultifluidSolver::applyAbsorbingLayer(int lev, Real time, Real dt_sub, bool skip_covered) {
  if (!m_absorbing_layer || !(dt_sub > 0.0)) return;
  const auto &reg = m_state.registry();
  const int num_sp = reg.numSpecies();
  auto &mag_mf = m_state.magneticField(lev);
  const bool has_flags =
      (lev < static_cast<int>(m_cell_flags.size()) && m_cell_flags[lev].nComp() > 0 &&
       m_cell_flags[lev].boxArray() == mag_mf.boxArray() && m_cell_flags[lev].DistributionMap() == mag_mf.DistributionMap());
  const bool check_obs = hasExcludedCells();
  const bool field_evolved = (reg.numChargedSpecies() > 0);
  const Real dsel = dualSelect();
  const CellMetric mt = cellMetric(lev);

  amrex::iMultiFab covered;
  if (skip_covered && lev < finest_level) {
    covered = amrex::makeFineMask(mag_mf.boxArray(), mag_mf.DistributionMap(), boxArray(lev + 1), refRatio(lev), 0, 1);
  }

  m_absorbing_layer->prepareStep(m_state, lev, geom[lev], time, dt_sub);
  amrex::Gpu::streamSynchronize();
  std::vector<Real> rho(num_sp), pres(num_sp);
  std::vector<Vector3> vel(num_sp);
  MultifluidSource src(num_sp);
  for (amrex::MFIter mfi(mag_mf); mfi.isValid(); ++mfi) {
    std::vector<amrex::Array4<Real>> cons(num_sp);
    for (int s = 0; s < num_sp; ++s) cons[s] = m_state.speciesConserved(lev, s).array(mfi);
    auto mag = mag_mf.array(mfi);
    auto ee = m_electrons_evolved ? m_state.electronEntropy(lev).array(mfi) : amrex::Array4<Real>{};
    auto flag = has_flags ? m_cell_flags[lev].const_array(mfi) : amrex::Array4<const int>{};
    auto fine = covered.empty() ? amrex::Array4<const int>{} : covered.const_array(mfi);
    amrex::LoopOnCpu(mfi.validbox(), [&](int i, int j, int k) {
      if (fine && fine(i, j, k) != 0) return;
      Real x, y, z;
      mt.center(i, j, k, x, y, z);
      if (!(m_absorbing_layer->dampingRate(x, y, z) > 0.0)) return;
      if (has_flags && (flag(i, j, k) & CellFlags::InternalBoundary)) return;
      if (check_obs) {
        ObstacleState obs;
        if (excludedCell(mt, x, y, z, time, 0, obs, m_prob_params)) return;
      }
      for (int s = 0; s < num_sp; ++s) {
        const SpeciesPrimitiveState q = MultifluidState::conservedToPrimitive(consAt(cons[s], i, j, k, dsel), *reg.getSpecies(s).eos);
        rho[s] = q.rho;
        vel[s] = Vector3{q.vx, q.vy, q.vz};
        pres[s] = q.pressure;
      }
      src.zero();
      src.electron_entropy = m_electrons_evolved ? ee(i, j, k, 0) : Real(0.0);
      m_absorbing_layer->computeSpatial(reg, rho.data(), vel.data(), pres.data(), loadMagneticState(mag, i, j, k), src, x, y, z, time, dt_sub);
      for (int s = 0; s < num_sp; ++s) {
        const SpeciesSource &q = src.species[s];
        const Real dr = dt_sub * q.mass, dE = dt_sub * q.energy;
        const Vector3 dm{dt_sub * q.momentum.x, dt_sub * q.momentum.y, dt_sub * q.momentum.z};
        const Vector3 &u = vel[s];
        const Real rn = cons[s](i, j, k, D_INDEX) + dr;
        cons[s](i, j, k, D_INDEX) = rn;
        cons[s](i, j, k, MX_INDEX) += dm.x;
        cons[s](i, j, k, MY_INDEX) += dm.y;
        cons[s](i, j, k, MZ_INDEX) += dm.z;
        cons[s](i, j, k, ENG_INDEX) += dE;
        if (!m_dual_energy) continue;
        const Vector3 w{dm.x - u.x * dr, dm.y - u.y * dr, dm.z - u.z * dr};
        cons[s](i, j, k, DUAL_INDEX) += dE - (u.x * dm.x + u.y * dm.y + u.z * dm.z) + 0.5 * (u.x * u.x + u.y * u.y + u.z * u.z) * dr -
                                        ((rn > 0.0) ? 0.5 * (w.x * w.x + w.y * w.y + w.z * w.z) / rn : Real(0.0));
      }
      if (field_evolved) {
        mag(i, j, k, BX_INDEX) += dt_sub * src.field_rate.Bx;
        mag(i, j, k, BY_INDEX) += dt_sub * src.field_rate.By;
        mag(i, j, k, BZ_INDEX) += dt_sub * src.field_rate.Bz;
        mag(i, j, k, PSI_INDEX) += dt_sub * src.field_rate.psi;
      }
      if (m_electrons_evolved) ee(i, j, k, 0) += dt_sub * src.electron_entropy_rate;
    });
  }

  // as after the other operators of the step: trace species and the dual energy made consistent, ghost cells of the boxes
  enforceLevelFloors(lev, time, 0, false);
  for (int s = 0; s < num_sp; ++s) m_state.speciesConserved(lev, s).FillBoundary(geom[lev].periodicity());
  mag_mf.FillBoundary(geom[lev].periodicity());
  if (m_electrons_evolved) m_state.electronEntropy(lev).FillBoundary(geom[lev].periodicity());
}

} // namespace Tulip

namespace Tulip {

/**
 * @brief Outflow through faces of type userdef: for every userdef face of the domain, the number of level-0 cells next to the
 * face whose gas (all species, the mass-weighted normal velocity sum_s m_n,s / sum_s rho_s) flows out of the domain faster
 * than 1e-3 of its sound speed (c^2 = sum_s gamma_s p_s / rho), and the
 * number of level-0 cells of that face. A userdef face imposes the ProblemUserBoundary state whatever the interior flow; where
 * gas leaves through it, the imposed (typically inflowing) state meets the outgoing gas head-on at the face. This is a setup
 * error that can end in a CVODE failure many steps later (hydrogen-helium escape: a stream of planetary gas toward the
 * star through the -x wind face; the wind's He++ pushed into it). open_inflow is the type for a face where gas may also leave.
 * Returns a short tag for the step line (empty if no userdef face has outflow); prints an explanation once per run.
 */
std::string AmrMultifluidSolver::userdefOutflowTag() {
  const char *names[3][2] = {{"xlo", "xhi"}, {"ylo", "yhi"}, {"zlo", "zhi"}};
  const int num_sp = m_state.registry().numSpecies();
  const amrex::Box &domain = geom[0].Domain();
  amrex::GpuArray<Real, kMaxSpecies> gam{};
  for (int s = 0; s < num_sp; ++s) {
    const auto &sp = m_state.registry().getSpecies(s);
    gam[s] = sp.eos ? sp.eos->gamma() : Real(5.0 / 3.0);
  }
  std::string tag;
  for (int d = 0; d < AMREX_SPACEDIM; ++d) {
    for (int side = 0; side < 2; ++side) {
      if (m_bc_type[d][side] != BoundaryType::UserDef || geom[0].isPeriodic(d)) continue;
      // the layer of level-0 cells next to the face
      amrex::Box layer = domain;
      if (side == 0) layer.setBig(d, domain.smallEnd(d)); else layer.setSmall(d, domain.bigEnd(d));
      const Real sgn = (side == 0) ? Real(-1.0) : Real(1.0);   // outward normal
      amrex::ReduceOps<amrex::ReduceOpSum> reduce_op;
      amrex::ReduceData<Real> reduce_data(reduce_op);
      for (amrex::MFIter mfi(m_state.speciesConserved(0, 0)); mfi.isValid(); ++mfi) {
        const amrex::Box bx = mfi.validbox() & layer;
        if (!bx.ok()) continue;
        amrex::GpuArray<amrex::Array4<const Real>, kMaxSpecies> cons{};
        for (int s = 0; s < num_sp; ++s) cons[s] = m_state.speciesConserved(0, s).const_array(mfi);
        reduce_op.eval(bx, reduce_data, [=] AMREX_GPU_DEVICE(int i, int j, int k) -> amrex::GpuTuple<Real> {
          // outgoing: the mass-weighted normal velocity points out of the domain by more than 1e-3 of the sound speed of the
          // gas, c^2 = sum_s gamma_s p_s / rho (not round-off of a gas at rest)
          Real mn = 0.0, rho = 0.0, gp = 0.0;
          for (int s = 0; s < num_sp; ++s) {
            const Real r = cons[s](i, j, k, D_INDEX);
            if (!(r > 0.0)) continue;
            const Real m2 = cons[s](i, j, k, MX_INDEX) * cons[s](i, j, k, MX_INDEX) + cons[s](i, j, k, MY_INDEX) * cons[s](i, j, k, MY_INDEX) +
                            cons[s](i, j, k, MZ_INDEX) * cons[s](i, j, k, MZ_INDEX);
            const Real p = (gam[s] - 1.0) * (cons[s](i, j, k, ENG_INDEX) - 0.5 * m2 / r);
            rho += r;
            mn += cons[s](i, j, k, MX_INDEX + d);
            gp += gam[s] * amrex::max(p, Real(0.0));
          }
          if (!(rho > 0.0)) return {Real(0.0)};
          const Real un = sgn * mn / rho, c = std::sqrt(gp / rho);
          return {(un > 1.0e-3 * c && un > 0.0) ? Real(1.0) : Real(0.0)};
        });
      }
      Real n_out = amrex::get<0>(reduce_data.value());
      amrex::ParallelDescriptor::ReduceRealSum(n_out);
      if (n_out > 0.0) {
        tag += " | userdef outflow " + std::string(names[d][side]) + " " + std::to_string(static_cast<long>(n_out)) + "/" +
               std::to_string(layer.numPts());
      }
    }
  }
  if (!tag.empty() && !m_userdef_outflow_warned) {
    m_userdef_outflow_warned = true;
    amrex::Print() << "WARNING: gas flows out of the domain through a boundary face of type userdef (cells of level 0 next to the "
                      "face whose mass-weighted normal velocity points outward / cells of the face, shown on the step line as "
                      "'userdef outflow <face> n/N' while it lasts). A userdef face imposes the ProblemUserBoundary state whatever "
                      "the interior flow, so that state meets the outgoing gas head-on at the face; this can end in a CVODE failure "
                      "near the face. For a face through which gas may also leave, use open_inflow (the ProblemUserBoundary state "
                      "where gas enters, zero-gradient where it leaves).\n";
  }
  return tag;
}
} // namespace Tulip
