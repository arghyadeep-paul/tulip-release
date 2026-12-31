/**
 * @file SolverLevels.cpp
 * @brief AmrMultifluidSolver, part: AMR levels: creation, regrid, proper nesting, flux registers, fill-patch, tagging.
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
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include "src/Numerics/SolverDetail.H"

namespace Tulip {

/**
 * @brief Coarse cells that the ghost-cell interpolation of level lev needs (FillPatchTwoLevels, InterpFromCoarseLevel with
 * cell_cons_interp) but that no grid of level lev-1 covers; 0 if level lev is properly nested. Cells outside a
 * non-periodic domain boundary are not needed (they are set by the boundary conditions).
 */
long AmrMultifluidSolver::uncoveredCoarseCells(int lev) const {
  const amrex::BoxArray &fba = m_state.speciesConserved(lev, 0).boxArray();
  const amrex::BoxArray &cba = m_state.speciesConserved(lev - 1, 0).boxArray();
  const amrex::IntVect ng = m_state.speciesConserved(lev, 0).nGrowVect();
  amrex::Box cdom = geom[lev - 1].Domain();
  for (int d = 0; d < AMREX_SPACEDIM; ++d) {
    if (geom[lev - 1].isPeriodic(d)) cdom.grow(d, cdom.length(d));   // periodic: the images are covered by the grids
  }
  amrex::BoxList need;
  for (int b = 0; b < static_cast<int>(fba.size()); ++b) {
    const amrex::Box cb = amrex::cell_cons_interp.CoarseBox(amrex::grow(fba[b], ng), refRatio(lev - 1)) & cdom;
    if (cb.ok()) need.push_back(cb);
  }
  if (need.isEmpty()) return 0;
  const amrex::BoxArray need_ba(need);
  if (cba.contains(need_ba, geom[lev - 1].periodicity())) return 0;
  long missing = 0;
  for (int b = 0; b < static_cast<int>(need_ba.size()); ++b) {
    missing += amrex::complementIn(need_ba[b], cba).numPts();
  }
  return std::max(missing, 1L);
}

/**
 * @brief True if every level is properly nested in the next coarser one (uncoveredCoarseCells == 0). With `report`, every
 * violation is printed.
 */
bool AmrMultifluidSolver::gridsProperlyNested(bool report) const {
  bool ok = true;
  for (int lev = 1; lev <= finest_level; ++lev) {
    const long n = uncoveredCoarseCells(lev);
    if (n > 0) {
      ok = false;
      if (report) {
        amrex::Print() << "[TULIP] level " << lev << " is not properly nested in level " << lev - 1 << ": the interpolation of its "
                       << "ghost cells needs " << n << " cell(s) of level " << lev - 1 << " that no grid of that level covers\n";
      }
    }
  }
  return ok;
}

/**
 * @brief Raises amr.n_proper to the nesting that the ghost-cell interpolation of the finer levels needs.
 *
 * The ghost cells of a fine level are interpolated (cell_cons_interp) from the next coarser level, which must therefore
 * cover every coarse cell of the interpolation stencil; AMReX copies only the valid cells of the coarse level and leaves
 * the others uninitialized. AMReX nests a fine level by n_proper x (blocking_factor / ref_ratio) coarse cells; with small
 * blocking factors the default n_proper = 1 can be less than the stencil needs (e.g. blocking_factor 2, ratio 2: 1 coarse
 * cell, while 2 ghost cells need 2), and the fine ghost cells were then interpolated from uninitialized memory. A larger
 * amr.n_proper given by the user is kept.
 */
void AmrMultifluidSolver::ensureProperNesting() {
  const int ng = 2;   // ghost cells of the level data (allocateLevelData in MakeNewLevelFromScratch / RemakeLevel)
  int required = nProper();
  for (int lev = 0; lev < max_level; ++lev) {
    const amrex::IntVect r = refRatio(lev);
    // coarse cells beyond a fine box that its grown, interpolated region reaches
    const amrex::Box fb(amrex::IntVect(0), amrex::IntVect(r * 8 - 1));
    const amrex::Box cb = amrex::cell_cons_interp.CoarseBox(amrex::grow(fb, ng), r);
    const amrex::Box cf = amrex::coarsen(fb, r);
    for (int d = 0; d < AMREX_SPACEDIM; ++d) {
      const int need = std::max(cf.smallEnd(d) - cb.smallEnd(d), cb.bigEnd(d) - cf.bigEnd(d));
      const int bf = std::max(1, blockingFactor(lev + 1)[d] / r[d]);   // AMReX nests by n_proper x bf coarse cells
      required = std::max(required, (need + bf - 1) / bf);
    }
  }
  if (required > nProper()) {
    amrex::Print() << "Tulip: amr.n_proper raised from " << nProper() << " to " << required
                   << " so that the ghost cells of every fine level are interpolated from covered coarse cells "
                      "(blocking factor / refinement ratio too small for n_proper = " << nProper() << ")\n";
    SetNProper(required);
  }
}

/**
 * @brief AMReX callback constructing a new AMR level from scratch.
 * Evaluates inlined ProblemInitCell from icbc.cpp directly on device.
 */
void AmrMultifluidSolver::MakeNewLevelFromScratch(
    int lev, Real time, const amrex::BoxArray &ba,
    const amrex::DistributionMapping &dm) {
  ++m_grid_generation;

  amrex::ignore_unused(time);
  // Allocate level MultiFabs with 2 ghost cells
  m_state.allocateLevelData(lev, ba, dm, 2);

  // Allocate and reset cell flags on level lev
  if (lev >= m_cell_flags.size()) {
    m_cell_flags.resize(lev + 1);
  }
  m_cell_flags[lev].define(ba, dm, 1, 2);
  m_cell_flags[lev].setVal(CellFlags::None);
  defineAmbipolarForce(lev, ba, dm);
  tagInternalBoundaryCells(lev, 0.0);

  // Grid geometric metrics
  const auto dx = geom[lev].CellSizeArray();
  const auto prob_lo = geom[lev].ProbLoArray();
  const CellMetric mt = cellMetric(lev);
  const auto prob_hi = geom[lev].ProbHiArray();

  Real Lx = prob_hi[0] - prob_lo[0];
  Real Ly = (AMREX_SPACEDIM >= 2) ? (prob_hi[AMREX_SPACEDIM >= 2 ? 1 : 0] - prob_lo[AMREX_SPACEDIM >= 2 ? 1 : 0]) : 0.0;
  Real Lz = (AMREX_SPACEDIM == 3) ? (prob_hi[2] - prob_lo[2]) : 0.0;

  auto &mag_mf = m_state.magneticField(lev);
  int num_sp = m_state.registry().numSpecies();
  ProblemParams prob = m_prob_params;

  // Iterate over FAB boxes on the level and evaluate cell initial states on GPU
  for (amrex::MFIter mfi(mag_mf); mfi.isValid(); ++mfi) {
    const auto &box = mfi.validbox();
    auto mag_arr = mag_mf.array(mfi);

    // Initialize every physical species across all grid cells
    for (int s = 0; s < num_sp; ++s) {
      auto cons_arr = m_state.speciesConserved(lev, s).array(mfi);
      const auto &sp = m_state.registry().getSpecies(s);
      bool is_charged_s = sp.is_charged;
      Real gamma_s = sp.eos ? sp.eos->gamma() : (5.0 / 3.0);

      amrex::ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
        // Physical coordinates at cell centroid
        Real x, y, z;
        mt.center(i, j, k, x, y, z);

        SpeciesPrimitiveState prim;
        MagneticState mag;
        // User initial condition hook
        ProblemInitCell(x, y, z, s, prim, mag, prob);

        // Store shared magnetic field state from primary species (s = 0)
        if (s == 0) {
          mag_arr(i, j, k, BX_INDEX) = mag.Bx;
          mag_arr(i, j, k, BY_INDEX) = mag.By;
          mag_arr(i, j, k, BZ_INDEX) = mag.Bz;
          mag_arr(i, j, k, PSI_INDEX) = mag.psi;
        }

        // Species energies are hydrodynamic (split formulation)
        IdealGasEOS sp_eos(gamma_s);
        SpeciesConservedState cons = MultifluidState::primitiveToConserved(prim, sp_eos);

        // Store conserved state variables: mass, momentum vector, and total energy
        cons_arr(i, j, k, D_INDEX) = cons.rho;
        cons_arr(i, j, k, MX_INDEX) = cons.mx;
        cons_arr(i, j, k, MY_INDEX) = cons.my;
        cons_arr(i, j, k, MZ_INDEX) = cons.mz;
        cons_arr(i, j, k, ENG_INDEX) = cons.energy;
        cons_arr(i, j, k, DUAL_INDEX) = cons.eint;
      });
    }
  }

  // Initial electron entropy density: T_e from the hook ProblemInitElectronTemperature (default: T_e = T_ion, the number-weighted
  // temperature of the charged species), p_e = n_e T_e, S_e = p_e n_e^(1 - gamma_e). ProblemInitCell gives the ION pressures only.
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
    const auto &mag_mf = m_state.magneticField(lev);
    for (amrex::MFIter mfi(ee_mf); mfi.isValid(); ++mfi) {
      const auto &box = mfi.validbox();
      auto ee_arr = ee_mf.array(mfi);
      auto mag_arr = mag_mf.const_array(mfi);

      amrex::GpuArray<amrex::Array4<const Real>, kMaxSpecies> cons_ptrs{};
      for (int s = 0; s < num_sp; ++s) {
        cons_ptrs[s] = m_state.speciesConserved(lev, s).const_array(mfi);
      }

      amrex::ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
        Real x, y, z;
        mt.center(i, j, k, x, y, z);
        Real n_e = 0.0;
        const Real T_ion = chargedTemperatureAt(cons_ptrs, mag_arr, num_sp, gamma_arr, qm_arr, mass_arr, i, j, k, n_e);
        const Real T_e = ProblemInitElectronTemperature(x, y, z, T_ion, prob);
        ee_arr(i, j, k, 0) = electronEntropyFromPressure(n_e * T_e, n_e, gamma_e);
      });
    }
    ee_mf.FillBoundary(geom[lev].periodicity());
  }

  // Enforce internal boundary values if present
  applyInternalBoundary(lev, 0.0);
  enforceLevelFloors(lev, 0.0, 0, false);
}

/**
 * @brief AMReX callback constructing a new AMR level by interpolating from a
 * coarser level.
 * Performs conservative spatial interpolation (cell_cons_interp) for all fluid species,
 * magnetic fields, and electron entropy density from level lev - 1 to level lev.
 */
void AmrMultifluidSolver::MakeNewLevelFromCoarse(
    int lev, Real time, const amrex::BoxArray &ba,
    const amrex::DistributionMapping &dm) {
  ++m_grid_generation;

  // Ensure coarse level ghost cells are fully up to date before interpolating to new level
  if (lev > 0) {
    fillGhostCells(lev - 1, time);
  }

  // Allocate MultiFab memory on refined level with 2 ghost cells
  m_state.allocateLevelData(lev, ba, dm, 2);
  if (lev >= m_cell_flags.size()) {
    m_cell_flags.resize(lev + 1);
  }
  m_cell_flags[lev].define(ba, dm, 1, 2);
  m_cell_flags[lev].setVal(CellFlags::None);
  defineAmbipolarForce(lev, ba, dm);
  tagInternalBoundaryCells(lev, time);

  int num_sp = m_state.registry().numSpecies();
  amrex::PhysBCFunctNoOp null_bc;
  // Conservatively interpolate species conserved state vectors (rho, mx, my, mz, energy)
  for (int s = 0; s < num_sp; ++s) {
    amrex::InterpFromCoarseLevel(m_state.speciesConserved(lev, s), time,
                                 m_state.speciesConserved(lev - 1, s), 0, 0,
                                 NUM_FLUID_VARS, geom[lev - 1], geom[lev],
                                 null_bc, 0, null_bc, 0, refRatio(lev - 1),
                                 &amrex::cell_cons_interp, m_bcrec, 0);
  }

  // Conservatively interpolate magnetic field components (Bx, By, Bz, psi)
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
  amrex::InterpFromCoarseLevel(
      m_state.magneticField(lev), time, m_state.magneticField(lev - 1), 0, 0,
      NUM_MAG_VARS, geom[lev - 1], geom[lev], null_bc, 0, null_bc, 0,
      refRatio(lev - 1), &amrex::cell_cons_interp, mag_bcrec, 0);

  // Conservatively interpolate electron thermal energy if enabled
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
    amrex::InterpFromCoarseLevel(
        m_state.electronEntropy(lev), time, m_state.electronEntropy(lev - 1), 0,
        0, 1, geom[lev - 1], geom[lev], null_bc, 0, null_bc, 0,
        refRatio(lev - 1), &amrex::cell_cons_interp, ee_bcrec, 0);
  }

  // Complete ghost cells exchange, apply obstacle BCs, and enforce physical floors
  fillGhostCells(lev, time);
  applyInternalBoundary(lev, time);
  enforceLevelFloors(lev, time, 0, false);
}

/**
 * @brief AMReX callback remaking an existing AMR level during regrid.
 * Reallocates MultiFabs according to new BoxArray/DistributionMapping.
 * Overlapping valid data are copied from previous grids, while newly exposed refined cells
 * are interpolated from the coarser level using conservative cell interpolation (cell_cons_interp).
 */
void AmrMultifluidSolver::RemakeLevel(int lev, Real time,
                                      const amrex::BoxArray &ba,
                                      const amrex::DistributionMapping &dm) {
  ++m_grid_generation;

  // Ghost cells of the coarse level (already on its new grids) for the interpolation of the new fine regions. The old
  // grids of level lev are not filled: only their valid cells are copied below (ParallelCopy without source ghost cells),
  // and they need not be nested in the new coarse grids, whose interpolation would read uninitialized coarse cells.
  if (lev > 0) {
    fillGhostCells(lev - 1, time);
  }

  int num_sp = m_state.registry().numSpecies();
  // Cache existing level data in temporary MultiFabs
  amrex::Vector<amrex::MultiFab> old_species(num_sp);
  for (int s = 0; s < num_sp; ++s) {
    old_species[s].define(m_state.speciesConserved(lev, s).boxArray(),
                          m_state.speciesConserved(lev, s).DistributionMap(),
                          NUM_FLUID_VARS, 2);
    old_species[s].setVal(0.0);
    amrex::MultiFab::Copy(old_species[s], m_state.speciesConserved(lev, s), 0,
                          0, NUM_FLUID_VARS, 2);
  }
  amrex::MultiFab old_mag(m_state.magneticField(lev).boxArray(),
                          m_state.magneticField(lev).DistributionMap(),
                          NUM_MAG_VARS, 2);
  old_mag.setVal(0.0);
  amrex::MultiFab::Copy(old_mag, m_state.magneticField(lev), 0, 0, NUM_MAG_VARS,
                        2);

  amrex::MultiFab old_ee;
  if (m_electrons_evolved) {
    old_ee.define(m_state.electronEntropy(lev).boxArray(),
                  m_state.electronEntropy(lev).DistributionMap(), 1, 2);
    old_ee.setVal(0.0);
    amrex::MultiFab::Copy(old_ee, m_state.electronEntropy(lev), 0, 0, 1, 2);
  }

  // Allocate new MultiFabs on level lev with revised BoxArray and DistributionMapping
  m_state.allocateLevelData(lev, ba, dm, 2);
  if (lev >= m_cell_flags.size()) {
    m_cell_flags.resize(lev + 1);
  }
  m_cell_flags[lev].define(ba, dm, 1, 2);
  m_cell_flags[lev].setVal(CellFlags::None);
  defineAmbipolarForce(lev, ba, dm);
  tagInternalBoundaryCells(lev, time);

  if (lev == 0) {
    // Level 0 has no coarser level; copy overlapping valid data directly via ParallelCopy
    for (int s = 0; s < num_sp; ++s) {
      m_state.speciesConserved(lev, s).ParallelCopy(old_species[s], 0, 0,
                                                    NUM_FLUID_VARS, 0, 2);
    }
    m_state.magneticField(lev).ParallelCopy(old_mag, 0, 0, NUM_MAG_VARS, 0, 2);
    if (m_electrons_evolved) {
      m_state.electronEntropy(lev).ParallelCopy(old_ee, 0, 0, 1, 0, 2);
    }
  } else {
    // Refined levels: interpolate from coarse level to fill newly created boxes,
    // then overwrite overlapping regions from the old level MultiFab via ParallelCopy
    amrex::PhysBCFunctNoOp null_bc;
    for (int s = 0; s < num_sp; ++s) {
      amrex::InterpFromCoarseLevel(
          m_state.speciesConserved(lev, s), time,
          m_state.speciesConserved(lev - 1, s), 0, 0, NUM_FLUID_VARS,
          geom[lev - 1], geom[lev], null_bc, 0, null_bc, 0, refRatio(lev - 1),
          &amrex::cell_cons_interp, m_bcrec, 0);
      m_state.speciesConserved(lev, s).ParallelCopy(old_species[s], 0, 0,
                                                    NUM_FLUID_VARS, 0, 2);
    }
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
    amrex::InterpFromCoarseLevel(
        m_state.magneticField(lev), time, m_state.magneticField(lev - 1), 0, 0,
        NUM_MAG_VARS, geom[lev - 1], geom[lev], null_bc, 0, null_bc, 0,
        refRatio(lev - 1), &amrex::cell_cons_interp, mag_bcrec, 0);
    m_state.magneticField(lev).ParallelCopy(old_mag, 0, 0, NUM_MAG_VARS, 0, 2);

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
      amrex::InterpFromCoarseLevel(
          m_state.electronEntropy(lev), time, m_state.electronEntropy(lev - 1), 0,
          0, 1, geom[lev - 1], geom[lev], null_bc, 0, null_bc, 0,
          refRatio(lev - 1), &amrex::cell_cons_interp, ee_bcrec, 0);
      m_state.electronEntropy(lev).ParallelCopy(old_ee, 0, 0, 1, 0, 2);
    }
  }

  // Update boundary ghost cells, obstacle cells, and enforce physical floors
  fillGhostCells(lev, time);
  applyInternalBoundary(lev, time);
  enforceLevelFloors(lev, time, 0, false);
}

/**
 * @brief AMReX callback clearing memory associated with a removed AMR level.
 */
void AmrMultifluidSolver::ClearLevel(int lev) {
  ++m_grid_generation;
  // Clear fluid species, magnetic field, and electron entropy MultiFabs
  m_state.clearLevelData(lev);
  // Clear level obstacle bitflag MultiFab
  if (lev < static_cast<int>(m_cell_flags.size())) {
    m_cell_flags[lev].clear();
  }
  if (lev < static_cast<int>(m_ambipolar_force.size())) {
    m_ambipolar_force[lev].clear();
    m_ambipolar_work[lev].clear();
  }
}

/**
 * @brief (Re)allocates the ambipolar-split data of level lev (ambipolar split only). The force is recomputed before every stiff
 * half step (zero here). The withheld work is kept where the new grids overlap the old ones; cells that are new to the level start
 * without withheld work (their state is interpolated from the coarser level), so the total energy is exact between regrids.
 */
void AmrMultifluidSolver::defineAmbipolarForce(int lev, const amrex::BoxArray &ba, const amrex::DistributionMapping &dm) {
  if (!forceSplit()) return;
  if (lev >= static_cast<int>(m_ambipolar_force.size())) {
    m_ambipolar_force.resize(lev + 1);
    m_ambipolar_work.resize(lev + 1);
  }
  // 0..2 the shared force (ambipolar, Lorentz), 3 the energy rate; with the pressure split 4 + 3 s .. 6 + 3 s the pressure force
  // of species s (its remainder against the mass share is added by the stiff source)
  m_ambipolar_force[lev].define(ba, dm, 4 + (m_pressure_split ? 3 * m_state.registry().numSpecies() : 0), 0);
  m_ambipolar_force[lev].setVal(0.0);
  amrex::MultiFab work(ba, dm, 1, 0);
  work.setVal(0.0);
  if (m_ambipolar_work[lev].ok()) work.ParallelCopy(m_ambipolar_work[lev], 0, 0, 1);
  m_ambipolar_work[lev] = std::move(work);
}

/**
 * @brief Input of AmbipolarSplitSource for one stiff half step of level lev starting at `time` (see m_ambipolar_force).
 * -grad(p_e) is the central difference of the cell electron pressure p_e = S_e n_e^(gamma_e - 1), as in the hydrodynamic step away
 * from coarse-fine interfaces (there the hydrodynamic step uses the refluxed face p_e; the remainder of a half step uses the cell
 * values of its own level), of the state at the start of the half step (so the force of the two half steps of a step is that of
 * t^n and t^(n+1): second order).
 * Energy rate: a first half step injects the estimate of its own work (state at its start) and books it as a debt; the hydrodynamic
 * step adds the work it withheld; the second half step injects the whole balance. The balance is zero at the end of every step,
 * so the total energy of the state is exact at every step (between regrids), and the difference between estimated and actual
 * work of a half step goes to heat (AmbipolarSplitSource::computeRHS).
 * Lorentz split: the force is the sum of -grad(p_e) (ambipolar split) and the Lorentz force J x B, J = curl B1 (B0 is curl free)
 * by central differences of the cell field and B = B0 + B1 at the cell centre, of the same state; the hydrodynamic step gives
 * -div M by mass (the two differ by B div B, of the order of the divergence error).
 */
void AmrMultifluidSolver::prepareAmbipolarStiff(int lev, Real time, Real dt_half, bool second_half) {
  if (!forceSplit() || lev >= static_cast<int>(m_ambipolar_force.size())) return;
  fillGhostCells(lev, time);
  const bool with_pe = m_ambipolar_split, with_jxb = m_lorentz_split, with_p = m_pressure_split;
  const Real dsel = dualSelect();   // dual energy: pressures from the advanced internal energy where E - rho u^2 / 2 is round-off
  const bool enable_bg_field = m_physics_config.enable_background_field;
  const ProblemParams prob_params = m_prob_params;
  const auto prob_lo = geom[lev].ProbLoArray();
  const CellMetric mt = cellMetric(lev);
  const int num_sp = m_state.registry().numSpecies();
  amrex::GpuArray<Real, kMaxSpecies> qm{}, gam{};
  for (int s = 0; s < num_sp; ++s) {
    const auto &sp = m_state.registry().getSpecies(s);
    qm[s] = sp.is_charged ? sp.q_over_m : Real(0.0);
    gam[s] = sp.eos ? sp.eos->gamma() : Real(5.0 / 3.0);
  }
  const Real gamma_e = m_gamma_e;
  const bool shell = mt.on;
  const Real trace_frac = m_pressure_split_trace;
  const Real cell_trace = m_cell_trace;            // tulip.cell_trace (traces of the cell follow the gas)   // tulip.pressure_split_trace (the pressure force of trace species below)
  const Real inv_dt = (dt_half > 0.0) ? 1.0 / dt_half : Real(0.0);
  const TraceGroups trace_groups = makeTraceGroups(m_state.registry());   // trace species: the groups move as one fluid
  const auto dx = geom[lev].CellSizeArray();
  // generic force split (user guide, chapter "Collisionally Coupled Species"): the momentum sources F_s of the non-stiff species forces join the
  // pressure forces of the species (components 4 + 3 s ..), so that the stiff step adds their remainder F_s - w_s sum_j F_j as well
  const bool with_src = with_p && m_source_manager.hasSpeciesForces();
  for (amrex::MFIter mfi(m_ambipolar_force[lev]); mfi.isValid(); ++mfi) {
    const amrex::Box &box = mfi.validbox();
    auto fa = m_ambipolar_force[lev].array(mfi);
    amrex::GpuArray<amrex::Array4<const Real>, kMaxSpecies> cons{};
    for (int s = 0; s < num_sp; ++s) cons[s] = m_state.speciesConserved(lev, s).const_array(mfi);
    if (with_p) {
      m_ambipolar_force[lev][mfi].template setVal<amrex::RunOn::Device>(0.0, box, 4, 3 * num_sp);
    }
    if (with_src) {
      // the sources are virtual host objects (as in assembleRHS): host loop
      amrex::Gpu::streamSynchronize();
      const auto plo = geom[lev].ProbLoArray();
      const CellMetric mt = cellMetric(lev);
      const auto mag_h = m_state.magneticField(lev).const_array(mfi);
      const bool ee_on = m_electrons_evolved;
      const auto ee_h = ee_on ? m_state.electronEntropy(lev).const_array(mfi) : amrex::Array4<const Real>{};
      std::vector<Real> sp_rho(num_sp), sp_pres(num_sp);
      std::vector<Vector3> sp_vel(num_sp);
      MultifluidSource fsrc(num_sp);
      const auto lo = box.smallEnd();
      const auto hi = box.bigEnd();
      const int k_lo = (AMREX_SPACEDIM == 3) ? lo[2] : 0;
      const int k_hi = (AMREX_SPACEDIM == 3) ? hi[2] : 0;
      for (int k = k_lo; k <= k_hi; ++k) {
        for (int j = (AMREX_SPACEDIM >= 2 ? lo[AMREX_SPACEDIM >= 2 ? 1 : 0] : 0); j <= (AMREX_SPACEDIM >= 2 ? hi[AMREX_SPACEDIM >= 2 ? 1 : 0] : 0); ++j) {
          for (int i = lo[0]; i <= hi[0]; ++i) {
            Real x, y, z;
            mt.center(i, j, k, x, y, z);
            for (int s = 0; s < num_sp; ++s) {
              SpeciesConservedState u = consAt(cons[s], i, j, k, dsel);
              const SpeciesPrimitiveState pr = MultifluidState::conservedToPrimitive(u, IdealGasEOS(gam[s]));
              sp_rho[s] = pr.rho;
              sp_vel[s] = Vector3{pr.vx, pr.vy, pr.vz};
              sp_pres[s] = pr.pressure;
            }
            fsrc.electron_entropy = ee_on ? ee_h(i, j, k, 0) : Real(0.0);
            m_source_manager.computeSourcesSpatial(m_state.registry(), sp_rho.data(), sp_vel.data(), sp_pres.data(),
                                                   loadMagneticState(mag_h, i, j, k), fsrc, x, y, z, time, 2.0 * dt_half,
                                                   /*forces_only=*/true);
            for (int s = 0; s < num_sp; ++s) {
              fa(i, j, k, 4 + 3 * s + 0) = fsrc.species[s].momentum.x;
              fa(i, j, k, 4 + 3 * s + 1) = fsrc.species[s].momentum.y;
              fa(i, j, k, 4 + 3 * s + 2) = fsrc.species[s].momentum.z;
            }
          }
        }
      }
    }
    auto wk = m_ambipolar_work[lev].array(mfi);
    auto ee = with_pe ? m_state.electronEntropy(lev).const_array(mfi) : amrex::Array4<const Real>{};
    auto mg = m_state.magneticField(lev).const_array(mfi);
    amrex::ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
      auto pe = [&](int a, int b, int c) {
        Real n_e = 0.0;
        for (int s = 0; s < num_sp; ++s) n_e += qm[s] * amrex::max(cons[s](a, b, c, D_INDEX), Real(0.0));
        return electronPressureFromEntropy(ee(a, b, c, 0), n_e, gamma_e);
      };
      Real F[3] = {0.0, 0.0, 0.0};
      Vector3 Xb[3];   // shell: half differences of the positions of the neighbours, for the gradients
      if (shell) mt.centralBasis(i, j, k, Xb);
      if (with_pe && shell) {
        const Real D[3] = {Real(-0.5) * (pe(i + 1, j, k) - pe(i - 1, j, k)), Real(-0.5) * (pe(i, j + 1, k) - pe(i, j - 1, k)),
                           Real(-0.5) * (pe(i, j, k + 1) - pe(i, j, k - 1))};
        CellMetric::gradient(Xb, D, F);
      } else if (with_pe) {
        F[0] = -0.5 * (pe(i + 1, j, k) - pe(i - 1, j, k)) / dx[0];
#if (AMREX_SPACEDIM >= 2)
        F[1] = -0.5 * (pe(i, j + 1, k) - pe(i, j - 1, k)) / dx[1];
#endif
#if (AMREX_SPACEDIM == 3)
        F[2] = -0.5 * (pe(i, j, k + 1) - pe(i, j, k - 1)) / dx[2];
#endif
      }
      if (with_jxb) {
        // d_a B1_c by central differences (zero along an absent direction)
        auto d = [&](int a, int c) -> Real {
          if (a >= AMREX_SPACEDIM) return 0.0;
          const int di = (a == 0), dj = (a == 1), dk = (a == 2);
          return 0.5 * (mg(i + di, j + dj, k + dk, BX_INDEX + c) - mg(i - di, j - dj, k - dk, BX_INDEX + c)) / dx[a];
        };
        Real J[3];
        if (shell) {
          Real G[3][3];   // G[c][a] = d_a B1_c
          for (int c = 0; c < 3; ++c) {
            Real D[3];
            for (int a = 0; a < 3; ++a) {
              const int di = (a == 0), dj = (a == 1), dk = (a == 2);
              D[a] = 0.5 * (mg(i + di, j + dj, k + dk, BX_INDEX + c) - mg(i - di, j - dj, k - dk, BX_INDEX + c));
            }
            CellMetric::gradient(Xb, D, G[c]);
          }
          J[0] = G[2][1] - G[1][2]; J[1] = G[0][2] - G[2][0]; J[2] = G[1][0] - G[0][1];
        } else {
          J[0] = d(1, 2) - d(2, 1); J[1] = d(2, 0) - d(0, 2); J[2] = d(0, 1) - d(1, 0);
        }
        Real B[3] = {mg(i, j, k, BX_INDEX), mg(i, j, k, BY_INDEX), mg(i, j, k, BZ_INDEX)};
        if (enable_bg_field) {
          Real x, y, z;
          mt.center(i, j, k, x, y, z);
          Vector3 B0{0.0, 0.0, 0.0};
          ProblemBackgroundField(x, y, z, time, B0, prob_params);
          B[0] += B0.x; B[1] += B0.y; B[2] += B0.z;
        }
        F[0] += J[1] * B[2] - J[2] * B[1];
        F[1] += J[2] * B[0] - J[0] * B[2];
        F[2] += J[0] * B[1] - J[1] * B[0];
      }
      for (int c = 0; c < 3; ++c) fa(i, j, k, c) = F[c];
      // pressure split: the pressure force A_s = -grad p_s of every species (of the state at the start of the half step); the
      // stiff source adds its remainder A_s - w_s sum_j A_j (AmbipolarSplitSource).
      //
      // Per direction, A_s is the central difference (p_+ - p_-) / 2dx, except where species s is a trace of the cell
      // (rho_s < trace_frac * rho, tulip.pressure_split_trace, a numerical threshold): there it is the smaller in magnitude of
      // that difference and of p_0 (ln p_+ - ln p_-) / 2dx (grad p = p grad ln p), when all three pressures are positive.
      //
      // Why. Where a species is a trace next to cells in which it is abundant (an ion at the contact of two gases of different
      // composition), the central difference is set by the neighbours' pressure and acts on the cell's tiny mass: the drift
      // A_s / (rho_s nu) of the stiff step is unbounded and CVODE fails whatever its tolerances (hydrogen-helium escape on the
      // cluster, step 19: He++ of the planetary gas at the density floor, 1e-35 of the code density, next to the He++ of the
      // wind; a second cell with He++ at 3.5e-4 of the cell mass and an He++ velocity of 200 code units). The logarithmic form is
      // proportional to the cell's own p_s: the acceleration is (p_s / rho_s) times the log ratio of the neighbours over 2 dx,
      // a sound speed squared over a length. Trace species (groups) do not remove the need: a full fluid can be a trace of the
      // cell too (hydrogen-helium escape, 3D: He+ at 2e-34 of the mass in the shadowed atmosphere behind the planet, next to the lit
      // gas; CVODE failed in the first coarse step without this bound).
      //
      // Why only in trace cells. On a smooth profile the two forms agree to O(dx^2) (the logarithmic one is exact for an
      // exponential profile, the linear one overestimates it by sinh(dx/H) H / dx), but at a jump of p_s the logarithmic one is
      // the smaller on the low side and weakens the own pressure force of a species that is not a trace. Applied in every
      // cell (commit b9c4db7) it made the partially ionized shock tube of test V5 (E7, two abundant fluids) leave the
      // collisionless limit faster at nu t = 0.01 than the unsplit scheme (L1 distance 4.2e-3 against 3.1e-3) and lose the
      // monotonic approach to the coupled limit. A trace species has nothing of the gas's inertia to lose: its force is bounded
      // where the unbounded drift arises and nowhere else.
      //
      // Conservation. Any A_s keeps sum_s (A_s - w_s sum_j A_j) = 0: the momentum and energy of the cell are exact whatever the
      // choice (the work of the remainder is booked below and injected by the stiff step as before).
      if (with_p) {
        auto pres = [&](int s, int a, int b, int c) -> Real {
          SpeciesConservedState u = consAt(cons[s], a, b, c, dsel);
          if (!(u.rho > 0.0)) return Real(0.0);
          return MultifluidState::conservedToPrimitive(u, IdealGasEOS(gam[s])).pressure;
        };
        // grad(pm, p0, pp, h, bounded): the central difference; with bounded, the smaller in magnitude of it and of the
        // logarithmic difference (all three pressures positive; otherwise the central difference)
        auto grad = [](Real pm, Real p0, Real pp, Real h, bool bounded) -> Real {
          const Real lin = 0.5 * (pp - pm) / h;
          if (!bounded || !(pm > 0.0 && p0 > 0.0 && pp > 0.0)) return lin;
          const Real lg = 0.5 * p0 * std::log(pp / pm) / h;
          return (std::abs(lg) < std::abs(lin)) ? lg : lin;
        };
        Real rho_cell = 0.0;
        for (int s = 0; s < num_sp; ++s) rho_cell += amrex::max(cons[s](i, j, k, D_INDEX), Real(0.0));
        for (int s = 0; s < num_sp; ++s) {
          const Real p0 = pres(s, i, j, k);
          // trace of the cell: rho_s < trace_frac * rho (trace_frac <= 0: never, the plain central difference everywhere)
          const bool trace = cons[s](i, j, k, D_INDEX) < trace_frac * rho_cell;
          Real A[3] = {0.0, 0.0, 0.0};
          if (shell) {
            const Real D[3] = {-grad(pres(s, i - 1, j, k), p0, pres(s, i + 1, j, k), 1.0, trace),
                               -grad(pres(s, i, j - 1, k), p0, pres(s, i, j + 1, k), 1.0, trace),
                               -grad(pres(s, i, j, k - 1), p0, pres(s, i, j, k + 1), 1.0, trace)};
            CellMetric::gradient(Xb, D, A);
            for (int c = 0; c < 3; ++c) fa(i, j, k, 4 + 3 * s + c) += A[c];
            continue;
          }
          A[0] = -grad(pres(s, i - 1, j, k), p0, pres(s, i + 1, j, k), dx[0], trace);
#if (AMREX_SPACEDIM >= 2)
          A[1] = -grad(pres(s, i, j - 1, k), p0, pres(s, i, j + 1, k), dx[1], trace);
#endif
#if (AMREX_SPACEDIM == 3)
          A[2] = -grad(pres(s, i, j, k - 1), p0, pres(s, i, j, k + 1), dx[2], trace);
#endif
          for (int c = 0; c < 3; ++c) fa(i, j, k, 4 + 3 * s + c) += A[c];
        }
        // Trace species (user guide, chapter "Trace Species and Dual Energy"): the force on a group of species that move as one fluid is the sum of the
        // forces of its members, shared by mass. The force of a trace on its own tiny mass would be an unbounded acceleration
        // (A_s / rho_s) of the species relative to its group, which the group does not have.
        if (trace_groups.any) {
          for (int f = 0; f < num_sp; ++f) {
            if (trace_groups.size[f] < 2) continue;
            Real rg = 0.0, Ag[3] = {0.0, 0.0, 0.0};
            for (int s = 0; s < num_sp; ++s) {
              if (trace_groups.root[s] != f) continue;
              rg += amrex::max(cons[s](i, j, k, D_INDEX), Real(0.0));
              for (int c = 0; c < 3; ++c) Ag[c] += fa(i, j, k, 4 + 3 * s + c);
            }
            if (!(rg > 0.0)) continue;
            for (int s = 0; s < num_sp; ++s) {
              if (trace_groups.root[s] != f) continue;
              const Real w = amrex::max(cons[s](i, j, k, D_INDEX), Real(0.0)) / rg;
              for (int c = 0; c < 3; ++c) fa(i, j, k, 4 + 3 * s + c) = w * Ag[c];
            }
          }
        }
        // Traces of the cell (tulip.cell_trace, cellTracePartners): a group below that fraction of the cell's mass follows the rest
        // of its charge class (or the whole gas where its class has no abundant member), so its force is its mass share of the force
        // of that rest, A_T = rho_T sum_R A_R / rho_R. Its remainder against that gas is then zero, and the remainders of all species
        // still sum to zero. Without this the remainder of an ion at 1e-5 of the cell does work against its drift that exceeds its
        // thermal energy within the stiff step (hydrogen-helium escape, 3D: H+ cooled to 17 K, CVODE failed).
        if (cell_trace > 0.0) {
          Real rs[kMaxSpecies];
          int code[kMaxSpecies];
          for (int s = 0; s < num_sp; ++s) rs[s] = amrex::max(cons[s](i, j, k, D_INDEX), Real(0.0));
          if (cellTracePartners(num_sp, rs, nullptr, trace_groups, cell_trace, code) > 0) {
            for (int p = kCellTraceNeutral; p <= kCellTraceWhole; ++p) {
              Real rR = 0.0, AR[3] = {0.0, 0.0, 0.0};
              int n_t = 0;
              for (int s = 0; s < num_sp; ++s) {
                if (code[s] == p) { ++n_t; continue; }
                if (!inCellTraceRest(s, p, code, trace_groups)) continue;
                rR += rs[s];
                for (int c = 0; c < 3; ++c) AR[c] += fa(i, j, k, 4 + 3 * s + c);
              }
              if (n_t == 0 || !(rR > 0.0)) continue;
              for (int s = 0; s < num_sp; ++s) {
                if (code[s] != p) continue;
                const Real w = rs[s] / rR;
                for (int c = 0; c < 3; ++c) fa(i, j, k, 4 + 3 * s + c) = w * AR[c];
              }
            }
          }
        }
      }
      Real inject;
      if (second_half) {
        inject = wk(i, j, k, 0);                 // the whole balance: the books of the step close here
      } else {
        // first half step (before the hydrodynamic step that will fund it): its own work, estimated with the state at its start,
        // sum_s (f_s - w_s) u_s . F_a dt_half, is injected and booked as a debt of the coming hydrodynamic step
        Real qtot = 0.0, rho_all = 0.0;
        for (int s = 0; s < num_sp; ++s) {
          const Real r = amrex::max(cons[s](i, j, k, D_INDEX), Real(0.0));
          rho_all += r;
          qtot += qm[s] * r;
        }
        Real est = 0.0;
        if (qtot > 0.0 && rho_all > 0.0) {
          for (int s = 0; s < num_sp; ++s) {
            const Real r = cons[s](i, j, k, D_INDEX);
            if (!(r > 0.0)) continue;
            const Real g = qm[s] * r / qtot - r / rho_all;
            est += g * (cons[s](i, j, k, MX_INDEX) * fa(i, j, k, 0) + cons[s](i, j, k, MY_INDEX) * fa(i, j, k, 1) +
                        cons[s](i, j, k, MZ_INDEX) * fa(i, j, k, 2)) / r;
          }
        }
        if (with_p && rho_all > 0.0) {
          // the work of the pressure remainder, sum_s u_s . (A_s - w_s sum_j A_j)
          Real At[3] = {0.0, 0.0, 0.0};
          for (int s = 0; s < num_sp; ++s) for (int c = 0; c < 3; ++c) At[c] += fa(i, j, k, 4 + 3 * s + c);
          for (int s = 0; s < num_sp; ++s) {
            const Real r = cons[s](i, j, k, D_INDEX);
            if (!(r > 0.0)) continue;
            const Real ws = r / rho_all;
            Real e = 0.0;
            for (int c = 0; c < 3; ++c) e += cons[s](i, j, k, MX_INDEX + c) * (fa(i, j, k, 4 + 3 * s + c) - ws * At[c]);
            est += e / r;
          }
        }
        inject = wk(i, j, k, 0) + est * dt_half;   // (a balance left by a regrid or a restart is injected as well)
      }
      fa(i, j, k, 3) = inject * inv_dt;
      wk(i, j, k, 0) -= inject;
    });
  }
}

/**
 * @brief Ghost cells of level lev from all coarser levels at one time (amrex::FillPatchNLevels: where level lev-1 does not
 * cover the interpolation stencil, the coarse data come from the next coarser level, and so on). Used only while a
 * restored hierarchy that is not properly nested is repaired (m_nesting_repair: restart of a plotfile written before the
 * nesting was enforced, until its first regrid); FillPatchTwoLevels would read uninitialized coarse cells there.
 */
void AmrMultifluidSolver::fillPatchAllLevels(int lev, Real time, const std::function<amrex::MultiFab &(int)> &level_mf, int ncomp,
                                             const amrex::Vector<amrex::BCRec> &bcrec) {
  amrex::Vector<amrex::Vector<amrex::MultiFab *>> smf(lev + 1);
  amrex::Vector<amrex::Vector<Real>> st(lev + 1);
  amrex::Vector<amrex::PhysBCFunctNoOp> bc(lev + 1);
  for (int l = 0; l <= lev; ++l) {
    smf[l] = {&level_mf(l)};
    st[l] = {time};
  }
  amrex::MultiFab &mf = level_mf(lev);
  amrex::FillPatchNLevels(mf, lev, mf.nGrowVect(), time, smf, st, 0, 0, ncomp, geom, bc, 0, ref_ratio,
                          &amrex::cell_cons_interp, bcrec, 0);
}

/**
 * @brief Error estimation function tagging cells for adaptive mesh refinement
 * (AMR). Delegates problem-specific tagging to ProblemTagCell defined in
 * icbc.cpp.
 */
void AmrMultifluidSolver::ErrorEst(int lev, amrex::TagBoxArray &tags, Real time,
                                   int ngrow) {
  amrex::ignore_unused(ngrow);
  // tulip.level_schedule: no level beyond the finest allowed one is created yet
  if (lev >= allowedFinestLevel(time)) return;
  // Ensure ghost cells are current before computing gradients / curvature tags
  fillGhostCells(lev, time);

  const auto prob_lo = geom[lev].ProbLoArray();
  const CellMetric mt = cellMetric(lev);
  const auto dx = geom[lev].CellSizeArray();
  // The tagging hook has no time argument; the time of the regrid is handed to it as the parameter "tulip_time" (code units)
  ProblemParams prob = m_prob_params;
  prob.set("tulip_time", time);
  const int interface_level = m_coupling.interface_level;
  int num_sp = m_state.registry().numSpecies();

  // Refinement criterion of every species: ProblemTagCell sees the 5 conserved components of one species per call (it is not
  // told which); a cell is tagged if any call returns true
  for (int s = 0; s < num_sp; ++s) {
    const auto &cons_mf = m_state.speciesConserved(lev, s);
    for (amrex::MFIter mfi(tags); mfi.isValid(); ++mfi) {
      const auto &box = mfi.validbox();
      auto tag_arr = tags.array(mfi);
      auto cons_arr = cons_mf.const_array(mfi);
      auto mag_arr = m_state.magneticField(lev).const_array(mfi);

      // Dispatch GPU kernel evaluating user-defined refinement criteria (e.g. density gradient, current sheets)
      amrex::ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
        Real x, y, z;
        mt.center(i, j, k, x, y, z);

        // ProblemTagCell returns true if local flow features require spatial refinement
        if (mt.r_cover > 0.0) {
          // spherical shell: nothing to refine well below the interface; the finest level all along it (stencils: two cells diagonally)
          const Real r = std::sqrt(x * x + y * y + z * z), h = 3.5 * mt.dx[0];
          if (r < mt.r_cover - h) return;
          if (r < mt.r_cover + h && lev < interface_level) {
            tag_arr(i, j, k) = amrex::TagBox::SET;
            return;
          }
        }
        if (ProblemTagCell(lev, x, y, z, cons_arr, mag_arr, i, j, k, prob)) {
          tag_arr(i, j, k) = amrex::TagBox::SET;
        }
      });
    }
  }
}

/**
 * @brief (Re)defines the flux registers of the fine levels (YAFluxRegister) when the grids changed.
 * m_flux_reg[lev] stores, for the coarse cells next to level lev, the time integral of the coarse flux and of the
 * fine fluxes (all components of the face-flux layout), so that the reflux correction is the exact difference.
 */
void AmrMultifluidSolver::defineFluxRegisters() {
  if (m_reg_generation == m_grid_generation && static_cast<int>(m_flux_reg.size()) == finest_level + 1) return;
  const FluxLayout lay = fluxLayout();
  m_flux_reg.clear();
  m_flux_reg.resize(finest_level + 1);
  for (int lev = 1; lev <= finest_level; ++lev) {
    m_flux_reg[lev] = std::make_unique<amrex::YAFluxRegister>(
        boxArray(lev), boxArray(lev - 1), DistributionMap(lev), DistributionMap(lev - 1), geom[lev],
        geom[lev - 1], refRatio(lev - 1), lev, lay.ncomp());
  }
  m_reg_generation = m_grid_generation;
}

/**
 * @brief Regrid of the whole hierarchy at the current time, with the synchronization that follows it: tags from the
 * current state, new grids (RemakeLevel / MakeNewLevelFromCoarse), restriction of the fine data, boundaries, floors and the
 * radiation hierarchy. The new grids must be properly nested (gridsProperlyNested), otherwise the run stops.
 */
void AmrMultifluidSolver::regridHierarchy() {
  // Synchronize ghost cells before tagging
  for (int lev = 0; lev <= finest_level; ++lev) {
    fillGhostCells(lev, m_cum_time);
  }
  // Re-generate grid hierarchy from base level 0 up to max_level
  regrid(0, m_cum_time);
  if (!gridsProperlyNested(true)) {
    amrex::Abort("Tulip: the regridded hierarchy is not properly nested (see the message above); raise amr.n_proper");
  }
  m_nesting_repair = false;
  for (int lev = 0; lev <= finest_level; ++lev) {
    tagInternalBoundaryCells(lev, m_cum_time);
  }
  int num_sp = m_state.registry().numSpecies();
  // Ensure conservative consistency across newly formed AMR levels
  for (int lev = finest_level; lev > 0; --lev) {
    for (int s = 0; s < num_sp; ++s) {
      amrex::average_down(m_state.speciesConserved(lev, s),
                          m_state.speciesConserved(lev - 1, s), geom[lev],
                          geom[lev - 1], 0, NUM_FLUID_VARS,
                          refRatio(lev - 1));
    }
    amrex::average_down(m_state.magneticField(lev),
                        m_state.magneticField(lev - 1), geom[lev],
                        geom[lev - 1], 0, 3, refRatio(lev - 1));
    if (m_electrons_evolved) {
      amrex::average_down(m_state.electronEntropy(lev),
                          m_state.electronEntropy(lev - 1), geom[lev],
                          geom[lev - 1], 0, 1, refRatio(lev - 1));
    }
    enforceLevelFloors(lev - 1, m_cum_time, 0, false);
  }
  // Re-apply boundaries and floors on the modified hierarchy
  for (int lev = 0; lev <= finest_level; ++lev) {
    fillGhostCells(lev, m_cum_time);
    applyInternalBoundary(lev, m_cum_time);
    enforceLevelFloors(lev, m_cum_time, 0, false);
  }
  // Re-initialize radiation columns and optical depths for updated hierarchy
  m_source_manager.prepareHierarchy(m_state, geom, finest_level, m_cum_time, 0.0);
}

} // namespace Tulip
