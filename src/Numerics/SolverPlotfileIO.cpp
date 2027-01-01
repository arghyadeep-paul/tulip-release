/**
 * @file SolverPlotfileIO.cpp
 * @brief AmrMultifluidSolver, part: plotfiles, restart, VisIt file.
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
#include <AMReX_MultiFabUtil.H>
#include <AMReX_ParReduce.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>
#include <algorithm>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include "src/Numerics/SolverDetail.H"

namespace Tulip {

namespace {
/**
 * @brief The plotfiles <prefix><number> on disk, in the order of their numbers. The prefix (tulip.plot_file) may contain a directory,
 *        which the names returned here keep. Names with anything but digits after the prefix are left out: AMReX's backup copies
 *        (<name>.old.<n>) and the plotfiles of the spherical shell.
 */
std::vector<std::pair<long, std::string>> listPlotfiles(const std::string &prefix) {
  namespace fs = std::filesystem;
  const fs::path dir = fs::path(prefix).parent_path();
  const std::string stem = fs::path(prefix).filename().string();
  std::vector<std::pair<long, std::string>> files;
  std::error_code ec;
  for (fs::directory_iterator it(dir.empty() ? fs::path(".") : dir, ec), end; !ec && it != end; it.increment(ec)) {
    const std::string name = it->path().filename().string();
    if (name.rfind(stem, 0) != 0) continue;
    const std::string digits = name.substr(stem.size());
    if (digits.empty() || digits.size() > 18 || !std::all_of(digits.begin(), digits.end(), [](unsigned char c) { return std::isdigit(c); })) continue;
    std::error_code ignored;
    if (fs::exists(it->path() / "Header", ignored)) files.emplace_back(std::stol(digits), (dir / name).string());
  }
  std::sort(files.begin(), files.end());
  return files;
}

/// Simulation time of a plotfile, from its Header (format, number of variables, their names, dimensions, time); -1 if it cannot be read
Real plotfileTime(const std::string &name) {
  std::ifstream is(name + "/Header");
  std::string line;
  int ncomp = 0, dim = 0;
  Real time = -1.0;
  std::getline(is, line);
  is >> ncomp;
  std::getline(is, line);
  for (int n = 0; n < ncomp; ++n) std::getline(is, line);
  return (is >> dim >> time) ? time : Real(-1.0);
}
} // namespace

/**
 * @brief The plotfile with the largest simulation time among those with the given prefix (tulip.restart = last). Not the one with the
 * largest number: in the time-interval mode the number counts the output intervals, so a run continued with a larger interval (the
 * default interval follows stop_time) writes later states under smaller numbers than the files it started from. Rank 0 looks at the
 * files and tells the others.
 */
std::string AmrMultifluidSolver::findLatestPlotfile(const std::string &prefix) {
  std::string latest;
  if (amrex::ParallelDescriptor::IOProcessor()) {
    Real latest_time = -1.0;
    for (const auto &file : listPlotfiles(prefix)) {   // ascending numbers: of two files of the same time the one with the larger number
      const Real time = plotfileTime(file.second);
      if (time >= 0.0 && time >= latest_time) {
        latest_time = time;
        latest = file.second;
      }
    }
  }
  int length = static_cast<int>(latest.size());
  amrex::ParallelDescriptor::Bcast(&length, 1, amrex::ParallelDescriptor::IOProcessorNumber());
  latest.resize(length);
  if (length > 0) amrex::ParallelDescriptor::Bcast(latest.data(), length, amrex::ParallelDescriptor::IOProcessorNumber());
  if (latest.empty()) amrex::Abort("Tulip: restart from the last plotfile: there is no plotfile '" + prefix + "<number>' (tulip.plot_file)");
  return latest;
}

/**
 * @brief Restores the full simulation AMR hierarchy and conserved states from
 * an existing plotfile.
 */
void AmrMultifluidSolver::restart(const std::string &restart_file) {
  if (!amrex::FileExists(restart_file + "/Header")) {
    amrex::Abort(
        "AmrMultifluidSolver::restart: Plotfile directory or Header missing: " +
        restart_file);
  }

  amrex::Print()
      << "========================================================\n"
      << " Restarting simulation from: " << restart_file << "\n"
      << "========================================================\n";

  // Open AMReX plotfile metadata and multi-level data container
  amrex::PlotFileData pf(restart_file);

  // Restore global simulation physical time and time-step index counter
  m_cum_time = pf.time();
  m_step_count = pf.levelStep(0);

  // Embedded restart (tulip.restart_embed): the deck's domain may be larger than the plotfile's. Level L of the plotfile becomes
  // level L + shift of the run, shift being the level of the deck whose cell size is that of the plotfile's level 0, so the
  // added domain lies on coarser (or the same) cells only. Conditions: the same cell size and refinement ratios above shift; the
  // plotfile's domain inside the deck's, on whole blocks of level shift (amr.blocking_factor) and on whole cells of level 0. The
  // levels below shift and the added part of level shift are filled from the plotfile's level 0 by the nearest cell of its
  // domain (each cell takes the state of the plotfile's boundary cell nearest to it: inflow faces continue the inflow, outflow
  // faces the outflow); the hierarchy is regridded before the first step.
  int shift = 0;
  amrex::IntVect embed_off(0);   // index of the plotfile's level-0 domain corner on level shift of the deck
  if (m_restart_embed) {
    shift = -1;
    for (int lev = 0; lev <= max_level && shift < 0; ++lev) {
      bool same = true;
      for (int d = 0; d < AMREX_SPACEDIM; ++d)
        same = same && std::abs(geom[lev].CellSize(d) - pf.cellSize(0)[d]) <= 1.0e-10 * pf.cellSize(0)[d];
      if (same) shift = lev;
    }
    if (shift < 0) amrex::Abort("AmrMultifluidSolver::restart: tulip.restart_embed: no level of the deck has the cell size of level 0 of " + restart_file);
    if (shift == 0) amrex::Abort("AmrMultifluidSolver::restart: tulip.restart_embed: level 0 of the deck has the cell size of level 0 of " +
                                 restart_file + "; the added domain needs a coarser level 0 (amr.n_cell, amr.max_level + 1, amr.ref_ratio)");
    const amrex::Box dom_old = pf.probDomain(0);
    for (int d = 0; d < AMREX_SPACEDIM; ++d) {
      const Real o = (pf.probLo()[d] - geom[shift].ProbLo(d)) / geom[shift].CellSize(d);
      embed_off[d] = static_cast<int>(std::lround(o));
      int coarse = 1;
      for (int l = 0; l < shift; ++l) coarse *= refRatio(l)[d];
      const int bf = amrex::max(blockingFactor(shift)[d], coarse);
      if (std::abs(o - embed_off[d]) > 1.0e-6 || embed_off[d] < 0 ||
          embed_off[d] + dom_old.length(d) > geom[shift].Domain().length(d) || embed_off[d] % bf != 0 || dom_old.length(d) % bf != 0) {
        std::ostringstream msg;
        msg << "AmrMultifluidSolver::restart: tulip.restart_embed: the domain of " << restart_file << " (direction " << d << ", offset "
            << o << " cells of level " << shift << ", length " << dom_old.length(d) << ") must lie inside the deck's domain on whole "
            << "multiples of " << bf << " cells (amr.blocking_factor of level " << shift << " and the cells of level 0)";
        amrex::Abort(msg.str());
      }
    }
    for (int l = 0; l < pf.finestLevel() && shift + l < max_level; ++l) {
      if (pf.refRatio(l) != refRatio(shift + l)[0]) {
        amrex::Abort("AmrMultifluidSolver::restart: tulip.restart_embed: the refinement ratio between levels " + std::to_string(l) + " and " +
                     std::to_string(l + 1) + " of " + restart_file + " differs from that between levels " + std::to_string(shift + l) +
                     " and " + std::to_string(shift + l + 1) + " of the deck (amr.ref_ratio)");
      }
    }
    amrex::Print() << " Embedded restart: level 0 of " << restart_file << " is level " << shift << " of this run, its domain starts at cell "
                   << embed_off << " of that level\n";
  }

  int r_finest_level = std::min(pf.finestLevel() + shift, max_level);
  // The grids of the plotfile are used with the geometry of the deck: both must describe the same mesh
  for (int lev = 0; lev <= r_finest_level && !m_restart_embed; ++lev) {
    if (pf.probDomain(lev) != geom[lev].Domain()) {
      std::ostringstream msg;
      msg << "AmrMultifluidSolver::restart: level " << lev << " of " << restart_file << " has the index domain "
          << pf.probDomain(lev) << " but the deck gives " << geom[lev].Domain()
          << " (amr.n_cell and amr.ref_ratio must be those of the run that wrote the plotfile)";
      amrex::Abort(msg.str());
    }
  }
  for (int d = 0; d < AMREX_SPACEDIM && !m_restart_embed; ++d) {
    const Real len = geom[0].ProbHi(d) - geom[0].ProbLo(d);
    if (std::abs(pf.probLo()[d] - geom[0].ProbLo(d)) > 1.0e-10 * len || std::abs(pf.probHi()[d] - geom[0].ProbHi(d)) > 1.0e-10 * len) {
      amrex::Abort("AmrMultifluidSolver::restart: geometry.prob_lo / prob_hi of the deck differ from those of " + restart_file);
    }
  }
  SetFinestLevel(r_finest_level);

  const auto &var_names = pf.varNames();
  int num_sp = m_state.registry().numSpecies();

  // Determine whether plotfile contains primitive variables (_vx, _vy, _vz, _pres)
  // or conserved variables (_mx, _my, _mz, _energy)
  bool is_primitive_format = false;
  const std::string &first_sp_name = m_state.registry().getSpecies(0).name;
  if (std::find(var_names.begin(), var_names.end(), first_sp_name + "_vx") !=
      var_names.end()) {
    is_primitive_format = true;
    amrex::Print() << " Detected primitive-only plotfile format. "
                      "Reconstructing conserved state vectors.\n";
  } else {
    amrex::Print() << " Detected conserved plotfile format.\n";
  }

  // Map species variable indices in plotfile to internal state indices
  amrex::Vector<std::array<int, NUM_ODE_VARS>> sp_indices(num_sp);
  amrex::Vector<std::array<int, 5>> sp_prim_indices(num_sp);
  // dual energy: <species>_eint, the advanced internal energy, if the plotfile has it (-1: not there, e = E - KE of the state)
  amrex::Vector<int> sp_eint_index(num_sp, -1);
  for (int s = 0; s < num_sp; ++s) {
    auto it = std::find(var_names.begin(), var_names.end(), m_state.registry().getSpecies(s).name + "_eint");
    if (it != var_names.end()) sp_eint_index[s] = static_cast<int>(std::distance(var_names.begin(), it));
  }

  if (is_primitive_format) {
    // Locate column indices for primitive variables: rho, vx, vy, vz, pres
    for (int s = 0; s < num_sp; ++s) {
      const std::string &sp_name = m_state.registry().getSpecies(s).name;
      std::vector<std::string> req_names = {sp_name + "_rho", sp_name + "_vx",
                                            sp_name + "_vy", sp_name + "_vz",
                                            sp_name + "_pres"};
      for (int c = 0; c < 5; ++c) {
        auto it = std::find(var_names.begin(), var_names.end(), req_names[c]);
        if (it != var_names.end()) {
          sp_prim_indices[s][c] =
              static_cast<int>(std::distance(var_names.begin(), it));
        } else {
          amrex::Abort("AmrMultifluidSolver::restart: primitive variable not "
                       "found in plotfile: " +
                       req_names[c]);
        }
      }
    }
  } else {
    // Locate column indices for conserved variables: rho, mx, my, mz, energy
    for (int s = 0; s < num_sp; ++s) {
      const std::string &sp_name = m_state.registry().getSpecies(s).name;
      // The energy variable name encodes the energy representation (hydrodynamic-only in the
      // split formulation), so conserved plotfiles of the other representation are rejected.
      std::vector<std::string> req_names = {sp_name + "_rho", sp_name + "_mx",
                                            sp_name + "_my", sp_name + "_mz",
                                            sp_name + "_energy_hydro"};
      for (int c = 0; c < NUM_ODE_VARS; ++c) {
        auto it = std::find(var_names.begin(), var_names.end(), req_names[c]);
        if (it != var_names.end()) {
          sp_indices[s][c] =
              static_cast<int>(std::distance(var_names.begin(), it));
        } else {
          amrex::Abort(
              "AmrMultifluidSolver::restart: variable not found in plotfile: " +
              req_names[c]);
        }
      }
    }
  }

  // Map magnetic field variable indices: Bx, By, Bz, psi
  std::array<int, NUM_MAG_VARS> mag_indices;
  std::vector<std::string> mag_names = {"Bx", "By", "Bz", "psi"};
  for (int c = 0; c < NUM_MAG_VARS; ++c) {
    auto it = std::find(var_names.begin(), var_names.end(), mag_names[c]);
    if (it != var_names.end()) {
      mag_indices[c] = static_cast<int>(std::distance(var_names.begin(), it));
    } else {
      amrex::Abort("AmrMultifluidSolver::restart: magnetic variable not found "
                   "in plotfile: " +
                   mag_names[c]);
    }
  }

  // With evolved electrons the plotfile must contain the electron pressure p_e (there is no safe default for it)
  int pe_idx = -1;
  if (m_electrons_evolved) {
    auto it = std::find(var_names.begin(), var_names.end(), "p_e");
    if (it == var_names.end()) {
      amrex::Abort("AmrMultifluidSolver::restart: electron_model = evolved but the plotfile has no variable 'p_e'");
    }
    pe_idx = static_cast<int>(std::distance(var_names.begin(), it));
  }

  // Allocate levels and load conserved variables
  for (int lev = 0; lev <= r_finest_level; ++lev) {
    // embedded restart: level lev of the run is level lev - shift of the plotfile, shifted to its place in the deck's domain;
    // the levels below shift are new (level 0: the deck's domain; 1 .. shift-1: the plotfile's domain) and filled after the loop
    amrex::MultiFab plot_mf;
    amrex::BoxArray ba;
    amrex::DistributionMapping dm;
    if (lev >= shift) {
      plot_mf = pf.get(lev - shift);
      if (m_restart_embed) {
        amrex::IntVect off = embed_off;
        for (int l = shift; l < lev; ++l) off *= refRatio(l);
        plot_mf.shift(off);
      }
      ba = plot_mf.boxArray();
      dm = plot_mf.DistributionMap();
    } else {
      amrex::Box b = geom[0].Domain();
      if (lev > 0) {
        b = amrex::Box(pf.probDomain(0)).shift(embed_off);
        for (int l = shift; l > lev; --l) b.coarsen(refRatio(l - 1));
      }
      ba = amrex::BoxArray(b);
      ba.maxSize(maxGridSize(lev));
      dm = amrex::DistributionMapping(ba);
    }

    SetBoxArray(lev, ba);
    SetDistributionMap(lev, dm);
    m_state.allocateLevelData(lev, ba, dm, 2);
    ++m_grid_generation;
    // Immersed-body flags of the restored grids: the radiation (opaque cells) and the stiff skip mask read them, and a regrid
    // never rebuilds level 0
    if (lev >= static_cast<int>(m_cell_flags.size())) m_cell_flags.resize(lev + 1);
    m_cell_flags[lev].define(ba, dm, 1, 2);
    m_cell_flags[lev].setVal(CellFlags::None);
    defineAmbipolarForce(lev, ba, dm);
    tagInternalBoundaryCells(lev, m_cum_time);
    if (lev < shift) continue;   // embedded restart: a new coarse level, filled after this loop

    // 1. Copy magnetic fields first so mag state is available for energy
    // reconstruction (Bx, By, Bz, psi)
    auto &mag_mf = m_state.magneticField(lev);
    for (int c = 0; c < NUM_MAG_VARS; ++c) {
      mag_mf.ParallelCopy(plot_mf, mag_indices[c], c, 1, 0, 0);
    }

    // If background field is enabled, the plotfile contains the total field B0 + B1.
    // Subtract B0 to recover the evolved perturbation field B1 for internal solver state.
    if (m_physics_config.enable_background_field) {
      const auto prob_lo = geom[lev].ProbLoArray();
      const CellMetric mt = cellMetric(lev);
      const auto dx = geom[lev].CellSizeArray();
      const ProblemParams prob_params = m_prob_params;
      Real time = m_cum_time;

      for (amrex::MFIter mfi(mag_mf); mfi.isValid(); ++mfi) {
        const auto &box = mfi.validbox();
        auto mag_arr = mag_mf.array(mfi);

        amrex::ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
          Real x, y, z;
          mt.center(i, j, k, x, y, z);
          Vector3 B0{0.0, 0.0, 0.0};
          ProblemBackgroundField(x, y, z, time, B0, prob_params);

          mag_arr(i, j, k, BX_INDEX) -= B0.x;
          mag_arr(i, j, k, BY_INDEX) -= B0.y;
          mag_arr(i, j, k, BZ_INDEX) -= B0.z;
        });
      }
    }

    if (is_primitive_format) {
      // Reconstruct conserved state vectors U = (rho, rho*vx, rho*vy, rho*vz, E)
      // from primitive variables (rho, vx, vy, vz, p)
      // Reconstruct conserved state for each species
      for (int s = 0; s < num_sp; ++s) {
        const auto &sp = m_state.registry().getSpecies(s);
        auto &cons_mf = m_state.speciesConserved(lev, s);
        Real gamma_s = sp.eos ? sp.eos->gamma() : (5.0 / 3.0);
        int idx_rho = sp_prim_indices[s][0];
        int idx_vx = sp_prim_indices[s][1];
        int idx_vy = sp_prim_indices[s][2];
        int idx_vz = sp_prim_indices[s][3];
        int idx_p = sp_prim_indices[s][4];

        for (amrex::MFIter mfi(cons_mf); mfi.isValid(); ++mfi) {
          const auto &box = mfi.validbox();
          auto cons_arr = cons_mf.array(mfi);
          auto plot_arr = plot_mf.const_array(mfi);
          auto mag_arr = mag_mf.const_array(mfi);

          amrex::ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
            SpeciesPrimitiveState prim;
            prim.rho = plot_arr(i, j, k, idx_rho);
            prim.vx = plot_arr(i, j, k, idx_vx);
            prim.vy = plot_arr(i, j, k, idx_vy);
            prim.vz = plot_arr(i, j, k, idx_vz);
            prim.pressure = plot_arr(i, j, k, idx_p);

            MagneticState mag;
            mag.Bx = mag_arr(i, j, k, 0);
            mag.By = mag_arr(i, j, k, 1);
            mag.Bz = mag_arr(i, j, k, 2);
            mag.psi = mag_arr(i, j, k, 3);

            // Invert primitive state to conserved state (hydrodynamic species energy)
            IdealGasEOS sp_eos(gamma_s);
            SpeciesConservedState cons = MultifluidState::primitiveToConserved(prim, sp_eos);
            cons_arr(i, j, k, D_INDEX) = cons.rho;
            cons_arr(i, j, k, MX_INDEX) = cons.mx;
            cons_arr(i, j, k, MY_INDEX) = cons.my;
            cons_arr(i, j, k, MZ_INDEX) = cons.mz;
            cons_arr(i, j, k, ENG_INDEX) = cons.energy;
            cons_arr(i, j, k, DUAL_INDEX) = cons.eint;
          });
        }
      }
    } else {
      // Direct parallel copy from conserved plotfile
      for (int s = 0; s < num_sp; ++s) {
        auto &cons_mf = m_state.speciesConserved(lev, s);
        for (int c = 0; c < NUM_ODE_VARS; ++c) {
          cons_mf.ParallelCopy(plot_mf, sp_indices[s][c], c, 1, 0, 0);
        }
        // the internal energy of the dual energy: the plotted one if there, else that of the total energy of the restored state
        if (sp_eint_index[s] >= 0) {
          cons_mf.ParallelCopy(plot_mf, sp_eint_index[s], DUAL_INDEX, 1, 0, 0);
          continue;
        }
        for (amrex::MFIter mfi(cons_mf); mfi.isValid(); ++mfi) {
          auto a_ = cons_mf.array(mfi);
          amrex::ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) {
            const Real r = a_(i, j, k, D_INDEX);
            const Real ke = (r > 0.0) ? 0.5 * (a_(i, j, k, MX_INDEX) * a_(i, j, k, MX_INDEX) + a_(i, j, k, MY_INDEX) * a_(i, j, k, MY_INDEX) +
                                               a_(i, j, k, MZ_INDEX) * a_(i, j, k, MZ_INDEX)) / r : Real(0.0);
            a_(i, j, k, DUAL_INDEX) = amrex::max(a_(i, j, k, ENG_INDEX) - ke, Real(0.0));
          });
        }
      }
    }

    // Electron entropy density S_e = p_e n_e^(1 - gamma_e) from the plotted p_e and the n_e of the restored species
    if (m_electrons_evolved) {
      auto &ee_mf = m_state.electronEntropy(lev);
      const Real gamma_e = m_gamma_e;
      amrex::GpuArray<Real, kMaxSpecies> qm{};
      for (int s = 0; s < num_sp; ++s) qm[s] = m_state.registry().getSpecies(s).q_over_m;
      for (amrex::MFIter mfi(ee_mf); mfi.isValid(); ++mfi) {
        const auto &box = mfi.validbox();
        auto ee_arr = ee_mf.array(mfi);
        auto plot_arr = plot_mf.const_array(mfi);
        amrex::GpuArray<amrex::Array4<const Real>, kMaxSpecies> cons_ptrs{};
        for (int s = 0; s < num_sp; ++s) cons_ptrs[s] = m_state.speciesConserved(lev, s).const_array(mfi);
        amrex::ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
          Real n_e = 0.0;
          for (int s = 0; s < num_sp; ++s) {
            const Real rho = cons_ptrs[s](i, j, k, D_INDEX);
            if (qm[s] > 0.0 && rho > 0.0) n_e += qm[s] * rho;
          }
          ee_arr(i, j, k, 0) = electronEntropyFromPressure(plot_arr(i, j, k, pe_idx), n_e, gamma_e);
        });
      }
    }

    // Enforce internal boundary conditions and physical positivity floors on level lev
    applyInternalBoundary(lev, m_cum_time);
    enforceLevelFloors(lev, m_cum_time, 0, false);
  }

  // Embedded restart: the levels below shift from the plotfile's level 0 (level shift of the run), each cell by the nearest cell of
  // the plotfile's domain. Level shift is gathered on every rank (one box; level 0 of a plotfile is the coarsest, hence smallest,
  // level), then sampled; the cells the plotfile covers are replaced by the average of the finer levels below (average down).
  if (m_restart_embed && shift > 0) {
    const amrex::Box dom_s = amrex::Box(pf.probDomain(0)).shift(embed_off);   // the plotfile's domain on level shift
    const int nfv = NUM_FLUID_VARS, nmag = NUM_MAG_VARS, ne = m_electrons_evolved ? 1 : 0;
    const int ncomp = num_sp * nfv + nmag + ne;
    amrex::BoxArray ba1(dom_s);
    amrex::DistributionMapping dm1(amrex::Vector<int>{amrex::ParallelDescriptor::IOProcessorNumber()});
    amrex::MultiFab gathered(ba1, dm1, ncomp, 0);
    for (int s = 0; s < num_sp; ++s) gathered.ParallelCopy(m_state.speciesConserved(shift, s), 0, nfv * s, nfv);
    gathered.ParallelCopy(m_state.magneticField(shift), 0, nfv * num_sp, nmag);
    if (ne) gathered.ParallelCopy(m_state.electronEntropy(shift), 0, nfv * num_sp + nmag, 1);
    const long npts = dom_s.numPts();
    amrex::Vector<Real> host(static_cast<std::size_t>(npts) * ncomp);
    if (amrex::ParallelDescriptor::IOProcessor()) {
      amrex::Gpu::streamSynchronize();
      for (amrex::MFIter mfi(gathered); mfi.isValid(); ++mfi) {
        amrex::Gpu::copy(amrex::Gpu::deviceToHost, gathered[mfi].dataPtr(), gathered[mfi].dataPtr() + npts * ncomp, host.data());
      }
    }
    amrex::ParallelDescriptor::Bcast(host.data(), host.size(), amrex::ParallelDescriptor::IOProcessorNumber());
    amrex::Gpu::DeviceVector<Real> dev(host.size());
    amrex::Gpu::copy(amrex::Gpu::hostToDevice, host.begin(), host.end(), dev.begin());
    const Real *src = dev.data();
    const amrex::IntVect slo = dom_s.smallEnd(), slen = dom_s.length();
    amrex::GpuArray<Real, AMREX_SPACEDIM> olo{}, odx{};
    for (int d = 0; d < AMREX_SPACEDIM; ++d) { olo[d] = geom[shift].ProbLo(d) + slo[d] * geom[shift].CellSize(d); odx[d] = geom[shift].CellSize(d); }
    for (int lev = 0; lev < shift; ++lev) {
      const auto plo = geom[lev].ProbLoArray();
      const CellMetric mt = cellMetric(lev);
      const auto ldx = geom[lev].CellSizeArray();
      for (amrex::MFIter mfi(m_state.magneticField(lev)); mfi.isValid(); ++mfi) {
        SpeciesRhsArrays cons{};
        for (int s = 0; s < num_sp; ++s) cons[s] = m_state.speciesConserved(lev, s).array(mfi);
        auto mag = m_state.magneticField(lev).array(mfi);
        auto ee = ne ? m_state.electronEntropy(lev).array(mfi) : amrex::Array4<Real>{};
        amrex::ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) {
          const int idx[3] = {i, j, k};
          long n = 0, stride = 1;
          for (int d = 0; d < AMREX_SPACEDIM; ++d) {
            const Real x = plo[d] + (idx[d] + 0.5) * ldx[d];
            const int io = amrex::min(amrex::max(static_cast<int>(std::floor((x - olo[d]) / odx[d])), 0), slen[d] - 1);
            n += io * stride;
            stride *= slen[d];
          }
          for (int s = 0; s < num_sp; ++s)
            for (int c = 0; c < nfv; ++c) cons[s](i, j, k, c) = src[n + static_cast<long>(nfv * s + c) * npts];
          for (int c = 0; c < nmag; ++c) mag(i, j, k, c) = src[n + static_cast<long>(nfv * num_sp + c) * npts];
          if (ne) ee(i, j, k, 0) = src[n + static_cast<long>(nfv * num_sp + nmag) * npts];
        });
      }
      applyInternalBoundary(lev, m_cum_time);
      enforceLevelFloors(lev, m_cum_time, 0, false);
    }
    amrex::Gpu::streamSynchronize();
  }

  // Grids written before the nesting was enforced may not be properly nested: their ghost cells are then filled from all
  // coarser levels until initSimulation has regridded the hierarchy
  m_nesting_repair = !gridsProperlyNested(true);
  // embedded restart: the new hierarchy is regridded before the first step (the tags of the deck on the larger domain)
  if (m_restart_embed) m_nesting_repair = true;

  // Synchronize coarse cells covered by fine cells before preparing sources (bottom-up average down)
  for (int lev = r_finest_level; lev > 0; --lev) {
    for (int s = 0; s < num_sp; ++s) {
      amrex::average_down(m_state.speciesConserved(lev, s),
                          m_state.speciesConserved(lev - 1, s), geom[lev],
                          geom[lev - 1], 0, NUM_FLUID_VARS, refRatio(lev - 1));
    }
    amrex::average_down(m_state.magneticField(lev),
                        m_state.magneticField(lev - 1), geom[lev],
                        geom[lev - 1], 0, 3, refRatio(lev - 1));
    if (m_electrons_evolved) {
      amrex::average_down(m_state.electronEntropy(lev),
                          m_state.electronEntropy(lev - 1), geom[lev],
                          geom[lev - 1], 0, 1, refRatio(lev - 1));
    }
    applyInternalBoundary(lev - 1, m_cum_time);
    enforceLevelFloors(lev - 1, m_cum_time, 0, false);
  }

  // Fill ghost cells and prepare sources across all levels
  for (int lev = 0; lev <= r_finest_level; ++lev) {
    fillGhostCells(lev, m_cum_time);
  }
  m_source_manager.prepareHierarchy(m_state, geom, r_finest_level, m_cum_time, 0.0);

  amrex::Print()
      << " Successfully restored " << (r_finest_level + 1)
      << " AMR levels at step " << m_step_count << ", time = " << m_cum_time
      << " code units.\n"
      << "========================================================\n";
}

/**
 * @brief Writes a multi-level AMReX plotfile containing all fluid species,
 * magnetic fields, electron properties, and radiation diagnostics.
 */
void AmrMultifluidSolver::writePlotfile() {
  if (!m_write_plotfiles) return; // tulip.write_plotfiles = 0: no output at all (scaling benchmarks)
  int num_sp = m_state.registry().numSpecies();

  // Locate the PhotoionizationEngine to check if photoionization is active
  const PhotoionizationEngine *photoion = nullptr;
  for (const auto &src : m_source_manager.getSources()) {
    auto p_src = std::dynamic_pointer_cast<PhotoionizationEngine>(src);
    if (p_src) {
      photoion = p_src.get();
      break;
    }
  }
  const bool has_photoion = (photoion != nullptr);

  // Radiation diagnostics are computed from the current state (the transport is a pure function of the state)
  if (has_photoion) {
    m_source_manager.prepareHierarchy(m_state, geom, finest_level, m_cum_time, 0.0);
    // on the shell the lines cross the cells at an angle: no budget of cell faces
    const PhotonBudget pb = m_is_shell ? PhotonBudget{} : photoion->photonBudget(geom);
    if (!m_is_shell) amrex::Print() << "  [photoionization] photon budget: in " << pb.total(pb.inflow) << ", out "
                   << pb.total(pb.outflow) << ", absorbed in gas " << pb.total(pb.gas_absorbed)
                   << ", by bodies " << pb.total(pb.body_absorbed) << " (imbalance " << pb.relativeImbalance()
                   << ", transport passes " << photoion->transport().lastPassCount() << ")\n";
  }

  bool prim_only = m_plot_primitives_only;
  int num_electron_vars = prim_only ? (m_electrons_evolved ? 1 : 0)
                                    : (m_electrons_evolved ? 3 : 1);
  // dual energy: the advanced internal energy e of every species as well (<species>_eint; read back by a restart)
  const bool plot_eint = m_dual_energy && !prim_only;
  int ncomp_sp = prim_only ? 5 : (NUM_ODE_VARS + 2 + (plot_eint ? 1 : 0));
  int num_radiation_vars = has_photoion ? 3 : 0;
  // Total plotfile components across fluids, fields, electrons, radiation
  // tulip.glm_energy = conserved: the cleaning energy psi^2 / (2 c_h^2) of the step (part of the total energy)
  const bool plot_cleaning_energy = m_glm_energy_conserved;
  int ncomp =
      num_sp * ncomp_sp + NUM_MAG_VARS + num_electron_vars + num_radiation_vars + (plot_cleaning_energy ? 1 : 0) + (m_is_shell ? 4 : 0);

  // Construct descriptor names for all output variables
  amrex::Vector<std::string> varnames;
  for (int s = 0; s < num_sp; ++s) {
    std::string prefix = m_state.registry().getSpecies(s).name + "_";
    if (prim_only) {
      varnames.push_back(prefix + "rho");
      varnames.push_back(prefix + "vx");
      varnames.push_back(prefix + "vy");
      varnames.push_back(prefix + "vz");
      varnames.push_back(prefix + "pres");
    } else {
      varnames.push_back(prefix + "rho");
      varnames.push_back(prefix + "mx");
      varnames.push_back(prefix + "my");
      varnames.push_back(prefix + "mz");
      varnames.push_back(prefix + "energy_hydro");
      varnames.push_back(prefix + "pres");
      varnames.push_back(prefix + "temp");
      if (plot_eint) varnames.push_back(prefix + "eint");
    }
  }
  varnames.push_back("Bx");
  varnames.push_back("By");
  varnames.push_back("Bz");
  varnames.push_back("psi");
  if (prim_only) {
    if (m_electrons_evolved) {
      varnames.push_back("p_e");
    }
  } else {
    varnames.push_back("n_e");
    if (m_electrons_evolved) {
      varnames.push_back("p_e");
      varnames.push_back("T_e");
    }
  }
  if (has_photoion) {
    varnames.push_back("rad_flux");
    varnames.push_back("rad_heating");
    varnames.push_back("rad_ionization");
  }
  if (plot_cleaning_energy) varnames.push_back("cleaning_energy");
  // the shell is written in its index space: positions of the cell centres and cell volumes
  if (m_is_shell) for (const char *v : {"x", "y", "z", "volume"}) varnames.push_back(v);

  // Allocate MultiFabs on each active AMR level to stage plot data
  amrex::Vector<amrex::MultiFab> plotmf(finest_level + 1);

  for (int lev = 0; lev <= finest_level; ++lev) {
    const auto &ba = m_state.magneticField(lev).boxArray();
    const auto &dm = m_state.magneticField(lev).DistributionMap();
    plotmf[lev].define(ba, dm, ncomp, 0);

    int icomp = 0;
    const auto &mag_mf = m_state.magneticField(lev);
    const Real dsel = dualSelect();   // dual energy: pressures from the advanced internal energy where E - rho u^2 / 2 is round-off

    // Populate per-species fluid variables into plotmf
    for (int s = 0; s < num_sp; ++s) {
      const auto &sp = m_state.registry().getSpecies(s);
      Real gamma_s = sp.eos ? sp.eos->gamma() : (5.0 / 3.0);
      Real mass_s = sp.mass;
      const Real thermal_s = sp.thermal_particles;
      auto &cons_mf = m_state.speciesConserved(lev, s);

      for (amrex::MFIter mfi(cons_mf); mfi.isValid(); ++mfi) {
        const auto &box = mfi.validbox();
        auto plot_arr = plotmf[lev].array(mfi);
        auto cons_arr = cons_mf.array(mfi);
        auto mag_arr = mag_mf.const_array(mfi);

        amrex::ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
          SpeciesPrimitiveState prim;
          MagneticState mag;
          IdealGasEOS sp_eos(gamma_s);
          getPrimAndMag(cons_arr, mag_arr, sp_eos, i, j, k, prim, mag, dsel);

          // Write primitive or conserved variables
          if (prim_only) {
            plot_arr(i, j, k, icomp + 0) = prim.rho;
            plot_arr(i, j, k, icomp + 1) = prim.vx;
            plot_arr(i, j, k, icomp + 2) = prim.vy;
            plot_arr(i, j, k, icomp + 3) = prim.vz;
            plot_arr(i, j, k, icomp + 4) = prim.pressure;
          } else {
            plot_arr(i, j, k, icomp + 0) = prim.rho;
            plot_arr(i, j, k, icomp + 1) = cons_arr(i, j, k, MX_INDEX);
            plot_arr(i, j, k, icomp + 2) = cons_arr(i, j, k, MY_INDEX);
            plot_arr(i, j, k, icomp + 3) = cons_arr(i, j, k, MZ_INDEX);
            plot_arr(i, j, k, icomp + 4) = cons_arr(i, j, k, ENG_INDEX);
            plot_arr(i, j, k, icomp + 5) = prim.pressure;
            plot_arr(i, j, k, icomp + 6) =
                (prim.rho > 0.0) ? (prim.pressure * mass_s / (thermal_s * prim.rho)) : 0.0;
            if (plot_eint) plot_arr(i, j, k, icomp + 7) = cons_arr(i, j, k, DUAL_INDEX);
          }
        });
      }
      icomp += ncomp_sp;
    }

    // Copy magnetic fields (Bx, By, Bz, psi)
    // When background field is enabled, write total magnetic field B = B0 + B1 to output files
    if (m_physics_config.enable_background_field) {
      const auto prob_lo = geom[lev].ProbLoArray();
      const CellMetric mt = cellMetric(lev);
      const auto dx = geom[lev].CellSizeArray();
      const ProblemParams prob_params = m_prob_params;
      Real time = m_cum_time;
      int mag_comp = icomp;

      for (amrex::MFIter mfi(plotmf[lev]); mfi.isValid(); ++mfi) {
        const auto &box = mfi.validbox();
        auto plot_arr = plotmf[lev].array(mfi);
        auto mag_arr = mag_mf.const_array(mfi);

        amrex::ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
          Real x, y, z;
          mt.center(i, j, k, x, y, z);
          Vector3 B0{0.0, 0.0, 0.0};
          ProblemBackgroundField(x, y, z, time, B0, prob_params);

          plot_arr(i, j, k, mag_comp + BX_INDEX) = mag_arr(i, j, k, BX_INDEX) + B0.x;
          plot_arr(i, j, k, mag_comp + BY_INDEX) = mag_arr(i, j, k, BY_INDEX) + B0.y;
          plot_arr(i, j, k, mag_comp + BZ_INDEX) = mag_arr(i, j, k, BZ_INDEX) + B0.z;
          plot_arr(i, j, k, mag_comp + PSI_INDEX) = mag_arr(i, j, k, PSI_INDEX);
        });
      }
    } else {
      amrex::MultiFab::Copy(plotmf[lev], m_state.magneticField(lev), 0, icomp,
                            NUM_MAG_VARS, 0);
    }
    icomp += NUM_MAG_VARS;

    // Electron variables: n_e = sum_s Z_s n_s; p_e = S_e n_e^(gamma_e - 1) and T_e = p_e / n_e if evolved
    // (primitives-only output: p_e only, which is what a restart needs)
    if (prim_only) {
      if (m_electrons_evolved) {
        const Real gamma_e = m_gamma_e;
        amrex::GpuArray<Real, kMaxSpecies> qm{};
        for (int s = 0; s < num_sp; ++s) qm[s] = m_state.registry().getSpecies(s).q_over_m;
        const auto &ee_mf = m_state.electronEntropy(lev);
        for (amrex::MFIter mfi(plotmf[lev]); mfi.isValid(); ++mfi) {
          const auto &box = mfi.validbox();
          auto plot_arr = plotmf[lev].array(mfi);
          auto ee_arr = ee_mf.const_array(mfi);
          amrex::GpuArray<amrex::Array4<const Real>, kMaxSpecies> cptr{};
          for (int s = 0; s < num_sp; ++s) cptr[s] = m_state.speciesConserved(lev, s).const_array(mfi);
          amrex::ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
            const Real n_e = electronDensityAt(cptr, num_sp, qm, i, j, k);
            plot_arr(i, j, k, icomp) = electronPressureFromEntropy(ee_arr(i, j, k, 0), n_e, gamma_e);
          });
        }
        icomp += 1;
      }
    } else {
      const Real gamma_e = m_gamma_e;
      const bool electrons = m_electrons_evolved;
      amrex::GpuArray<Real, kMaxSpecies> qm{};
      for (int s = 0; s < num_sp; ++s) qm[s] = m_state.registry().getSpecies(s).q_over_m;
      for (amrex::MFIter mfi(plotmf[lev]); mfi.isValid(); ++mfi) {
        const auto &box = mfi.validbox();
        auto plot_arr = plotmf[lev].array(mfi);
        auto ee_arr = electrons ? m_state.electronEntropy(lev).const_array(mfi) : amrex::Array4<const Real>{};
        amrex::GpuArray<amrex::Array4<const Real>, kMaxSpecies> cptr{};
        for (int s = 0; s < num_sp; ++s) cptr[s] = m_state.speciesConserved(lev, s).const_array(mfi);
        amrex::ParallelFor(box, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
          const Real n_e = electronDensityAt(cptr, num_sp, qm, i, j, k);
          plot_arr(i, j, k, icomp) = n_e;
          if (electrons) {
            const Real p_e = electronPressureFromEntropy(ee_arr(i, j, k, 0), n_e, gamma_e);
            plot_arr(i, j, k, icomp + 1) = p_e;
            plot_arr(i, j, k, icomp + 2) = (n_e > 0.0) ? p_e / n_e : Real(0.0);
          }
        });
      }
      icomp += num_electron_vars;
    }

    // Radiation variables: total entering photon flux, heating rate and ionization rate of the engine (host loop)
    if (has_photoion) {
      amrex::Gpu::streamSynchronize();
      const int nb_rad = photoion->chemistry().numBins();
      const bool have_lev = photoion->transport().hasLevel(lev);
      bool has_ee_rad = m_state.hasElectrons();
      int neq_rad = num_sp * NUM_ODE_VARS + NUM_MAG_VARS + (has_ee_rad ? 1 : 0);
      std::vector<Real> y_rad(neq_rad), f_rad(nb_rad);
      for (amrex::MFIter mfi(plotmf[lev]); mfi.isValid(); ++mfi) {
        const auto &box = mfi.validbox();
        auto plot_arr = plotmf[lev].array(mfi);
        std::vector<amrex::Array4<const Real>> sp_arr(num_sp);
        for (int s = 0; s < num_sp; ++s) sp_arr[s] = m_state.speciesConserved(lev, s).const_array(mfi);
        auto mag_arr = m_state.magneticField(lev).const_array(mfi);
        auto ee_arr = has_ee_rad ? m_state.electronEntropy(lev).const_array(mfi) : amrex::Array4<const Real>{};
        auto flux_arr = have_lev ? photoion->transport().fluxIn(lev).const_array(mfi) : amrex::Array4<const Real>{};
        auto path_arr = photoion->paths() ? photoion->paths()->const_array(mfi) : amrex::Array4<const Real>{};
        Real path[PhotoionizationEngine::PathComp::count];
        const auto lo = amrex::lbound(box);
        const auto hi = amrex::ubound(box);
        for (int k = lo.z; k <= hi.z; ++k) {
          for (int j = lo.y; j <= hi.y; ++j) {
            for (int i = lo.x; i <= hi.x; ++i) {
              Real tot_flux = 0.0;
              for (int b = 0; b < nb_rad; ++b) {
                f_rad[b] = have_lev ? flux_arr(i, j, k, b) : Real(0.0);
                tot_flux += f_rad[b];
              }
              PhotoCellRates r;
              if (tot_flux > 0.0) {
                for (int s = 0; s < num_sp; ++s) {
                  for (int v = 0; v < NUM_ODE_VARS; ++v) y_rad[s * NUM_ODE_VARS + v] = sp_arr[s](i, j, k, v);
                }
                for (int v = 0; v < NUM_MAG_VARS; ++v) y_rad[num_sp * NUM_ODE_VARS + v] = mag_arr(i, j, k, v);
                if (has_ee_rad) {
                  const Real n_e_c = StateVectorView(y_rad.data(), num_sp).getElectronDensity(m_state.registry());
                  y_rad[num_sp * NUM_ODE_VARS + NUM_MAG_VARS] = electronEnergyFromEntropy(ee_arr(i, j, k, 0), n_e_c, m_gamma_e);
                }
                if (path_arr) for (int c = 0; c < PhotoionizationEngine::PathComp::count; ++c) path[c] = path_arr(i, j, k, c);
                r = photoion->cellRates(m_state.registry(), y_rad.data(), f_rad.data(), i, j, k, lev, path_arr ? path : nullptr);
              }
              plot_arr(i, j, k, icomp) = tot_flux;
              plot_arr(i, j, k, icomp + 1) = r.heating;
              plot_arr(i, j, k, icomp + 2) = r.ionizations;
            }
          }
        }
      }
      icomp += 3;
    }
    if (plot_cleaning_energy) {
      const Real inv_2ch2 = (m_ch_speed > 0.0) ? 0.5 / (m_ch_speed * m_ch_speed) : Real(0.0);
      for (amrex::MFIter mfi(plotmf[lev]); mfi.isValid(); ++mfi) {
        auto plot_arr = plotmf[lev].array(mfi);
        auto mag_arr = mag_mf.const_array(mfi);
        const int ic = icomp;
        amrex::ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) {
          plot_arr(i, j, k, ic) = inv_2ch2 * mag_arr(i, j, k, PSI_INDEX) * mag_arr(i, j, k, PSI_INDEX);
        });
      }
      icomp += 1;
    }
  }

  if (m_is_shell) {
    const CellMetric mt = cellMetric(0);
    for (amrex::MFIter mfi(plotmf[0]); mfi.isValid(); ++mfi) {
      auto plot_arr = plotmf[0].array(mfi);
      const int ic = ncomp - 4;
      amrex::ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE(int i, int j, int k) {
        mt.center(i, j, k, plot_arr(i, j, k, ic), plot_arr(i, j, k, ic + 1), plot_arr(i, j, k, ic + 2));
        plot_arr(i, j, k, ic + 3) = 1.0 / mt.invVolume(i, j, k);
      });
    }
  }

  // Integrated radiation diagnostics of the state at the time of the output
  if (has_photoion) {
    const int nb_rad = photoion->chemistry().numBins();
    const bool has_ee_rad = m_state.hasElectrons();
    const int neq_rad = num_sp * NUM_ODE_VARS + NUM_MAG_VARS + (has_ee_rad ? 1 : 0);
    std::vector<Real> y_rad(neq_rad), f_rad(nb_rad);
    Real tot[5] = {0.0, 0.0, 0.0, 0.0, 0.0}; // absorbed, ionizations, heating, secondary requested, secondary kept
    for (int lev = 0; lev <= finest_level; ++lev) {
      if (!photoion->transport().hasLevel(lev)) continue;
      Real vol = 1.0;
      for (int d = 0; d < AMREX_SPACEDIM; ++d) vol *= geom[lev].CellSize(d);
      const CellMetric mt_rad = cellMetric(lev);
      amrex::iMultiFab cover;
      if (lev < finest_level) cover = amrex::makeFineMask(boxArray(lev), DistributionMap(lev), boxArray(lev + 1), refRatio(lev), 0, 1);
      amrex::Gpu::streamSynchronize(); // host loop below
      for (amrex::MFIter mfi(m_state.magneticField(lev)); mfi.isValid(); ++mfi) {
        const auto &box = mfi.validbox();
        std::vector<amrex::Array4<const Real>> sp_arr(num_sp);
        for (int s = 0; s < num_sp; ++s) sp_arr[s] = m_state.speciesConserved(lev, s).const_array(mfi);
        auto mag_arr = m_state.magneticField(lev).const_array(mfi);
        auto ee_arr = has_ee_rad ? m_state.electronEntropy(lev).const_array(mfi) : amrex::Array4<const Real>{};
        auto flux_arr = photoion->transport().fluxIn(lev).const_array(mfi);
        auto path_arr = photoion->paths() ? photoion->paths()->const_array(mfi) : amrex::Array4<const Real>{};
        Real path[PhotoionizationEngine::PathComp::count];
        amrex::Array4<const int> cov = (lev < finest_level) ? cover.const_array(mfi) : amrex::Array4<const int>{};
        const auto lo = amrex::lbound(box);
        const auto hi = amrex::ubound(box);
        for (int k = lo.z; k <= hi.z; ++k) {
          for (int j = lo.y; j <= hi.y; ++j) {
            for (int i = lo.x; i <= hi.x; ++i) {
              if (lev < finest_level && cov(i, j, k)) continue;
              Real x, y, z;
              mt_rad.center(i, j, k, x, y, z);
              const Real r2 = x * x + y * y + z * z;
              if (m_is_shell) {
                vol = 1.0 / mt_rad.invVolume(i, j, k);
                if (m_interface_radius > 0.0 && r2 >= m_interface_radius * m_interface_radius) continue;   // counted on the Cartesian grid
              } else if (mt_rad.r_cover > 0.0 && r2 < mt_rad.r_cover * mt_rad.r_cover) {
                continue;   // counted on the shell
              }
              Real tot_flux = 0.0;
              for (int b = 0; b < nb_rad; ++b) { f_rad[b] = flux_arr(i, j, k, b); tot_flux += f_rad[b]; }
              if (!(tot_flux > 0.0)) continue;
              for (int s = 0; s < num_sp; ++s) {
                for (int v = 0; v < NUM_ODE_VARS; ++v) y_rad[s * NUM_ODE_VARS + v] = sp_arr[s](i, j, k, v);
              }
              for (int v = 0; v < NUM_MAG_VARS; ++v) y_rad[num_sp * NUM_ODE_VARS + v] = mag_arr(i, j, k, v);
              if (has_ee_rad) {
                const Real n_e_c = StateVectorView(y_rad.data(), num_sp).getElectronDensity(m_state.registry());
                y_rad[num_sp * NUM_ODE_VARS + NUM_MAG_VARS] = electronEnergyFromEntropy(ee_arr(i, j, k, 0), n_e_c, m_gamma_e);
              }
              if (path_arr) for (int c = 0; c < PhotoionizationEngine::PathComp::count; ++c) path[c] = path_arr(i, j, k, c);
              const PhotoCellRates r = photoion->cellRates(m_state.registry(), y_rad.data(), f_rad.data(), i, j, k, lev, path_arr ? path : nullptr);
              tot[0] += r.absorbed * vol; tot[1] += r.ionizations * vol; tot[2] += r.heating * vol;
              tot[3] += r.secondary_requested * vol; tot[4] += r.secondary_kept * vol;
            }
          }
        }
      }
    }
    amrex::ParallelDescriptor::ReduceRealSum(tot, 5);
    amrex::Print() << (m_is_shell ? "  [photoionization, shell]" : "  [photoionization]") << " integrated rates (code units): absorbed " << tot[0] << ", ionizations " << tot[1]
                   << ", heating " << tot[2] << "\n";
    if (tot[3] > 0.0) {
      amrex::Print() << "  [photoionization] energy-budget guard removed " << 100.0 * (1.0 - tot[4] / tot[3])
                     << " % of the secondary-ionization rate of the photoelectron model (guard active in "
                     << photoion->energyClipCount() << " right-hand-side evaluations so far)\n";
    }
  }

  amrex::Vector<amrex::Geometry> geom_vec(finest_level + 1);
  for (int lev = 0; lev <= finest_level; ++lev) {
    geom_vec[lev] = Geom(lev);
  }

  amrex::Vector<amrex::IntVect> ref_ratio_vec(finest_level);
  for (int lev = 0; lev < finest_level; ++lev) {
    ref_ratio_vec[lev] = refRatio(lev);
  }

  // File number: the step count in step-interval mode (tulip.plot_int); in time-interval mode the output index, i.e. the number
  // of plot_dt intervals since t = 0 (plot_dt = 1: t = 1 -> plt_00001), so that the names do not depend on the time step. A state
  // that is not on a multiple of plot_dt (the final state at an arbitrary stop_time or max_step) takes the number of the next
  // interval; a later regular output of that number replaces it. The step count is stored in the plotfile header either way.
  int plot_number = m_step_count;
  if (m_plot_int <= 0) {
    plot_number = 0;
    if (m_plot_dt > 0.0 && m_cum_time > 0.0) {
      const Real n_dt = m_cum_time / m_plot_dt;
      plot_number = static_cast<int>(std::floor(n_dt + 1.0e-6));
      if (n_dt - plot_number > 1.0e-6) ++plot_number;
    }
  }
  if (m_plot_number >= 0) plot_number = m_plot_number;
  std::string plotfilename = amrex::Concatenate(m_plot_file_prefix, plot_number, 5);

  if (m_only_rank0_io) {
    // Only Rank 0 creates, opens, and writes plotfile data to disk.
    // All distributed MultiFab boxes are gathered directly to Rank 0 in memory via MPI.
    amrex::VisMF::SetNOutFiles(1);

    amrex::Vector<std::unique_ptr<amrex::MultiFab>> plotmf_r0(finest_level + 1);
    amrex::Vector<const amrex::MultiFab *> plotmf_ptrs(finest_level + 1);

    for (int lev = 0; lev <= finest_level; ++lev) {
      const amrex::BoxArray &ba = plotmf[lev].boxArray();
      // Map all boxes in the domain exclusively to IOProcessor (Rank 0)
      amrex::Vector<int> pmap(ba.size(), amrex::ParallelDescriptor::IOProcessorNumber());
      amrex::DistributionMapping dm_r0(std::move(pmap));

      plotmf_r0[lev] = std::make_unique<amrex::MultiFab>(ba, dm_r0, ncomp, 0);
      // Collect distributed box patches to Rank 0 via point-to-point MPI communication
      plotmf_r0[lev]->ParallelCopy(plotmf[lev]);
      plotmf_ptrs[lev] = plotmf_r0[lev].get();
    }

    // Write AMReX multi-level plotfile: Rank 0 performs all file writes;
    // other ranks hold 0 boxes and perform 0 disk I/O operations.
    amrex::WriteMultiLevelPlotfile(
        plotfilename, finest_level + 1, plotmf_ptrs,
        varnames, geom_vec, m_cum_time,
        amrex::Vector<int>(finest_level + 1, m_step_count), ref_ratio_vec);
  } else {
    if (m_plot_nfiles > 0) {
      amrex::VisMF::SetNOutFiles(m_plot_nfiles);
    }
    // Write standard distributed AMReX multi-level plotfile
    amrex::WriteMultiLevelPlotfile(
        plotfilename, finest_level + 1, amrex::GetVecOfConstPtrs(plotmf),
        varnames, geom_vec, m_cum_time,
        amrex::Vector<int>(finest_level + 1, m_step_count), ref_ratio_vec);
  }

  // the shell: its own plotfile (<prefix>_shell_<number>) and its complete state for a restart, inside this plotfile
  if (m_shell) {
    m_shell->m_plot_number = plot_number;
    m_shell->writePlotfile();
    writeShellState(plotfilename + "/shell");
  }

  // IO Rank updates plots.visit index file
  if (!m_is_shell && amrex::ParallelDescriptor::IOProcessor()) {
    updateVisitFile();
  }
}

/**
 * @brief Updates plots.visit file for time-series visualization in VisIt / ParaView.
 */
void AmrMultifluidSolver::updateVisitFile() {
  // the headers of the plotfiles in the order of their numbers (relative to the run directory, where plots.visit lies)
  std::ofstream visit_file("plots.visit");
  for (const auto &file : listPlotfiles(m_plot_file_prefix)) visit_file << file.second << "/Header\n";
}

} // namespace Tulip
