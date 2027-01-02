/**
 * @file AmrMultifluidSolver.cpp
 * @brief AmrMultifluidSolver, part: constructor (engines, hooks, electron model), initSimulation, evolve loop.
 *        (The solver is split over the files src/Numerics/AmrMultifluidSolver.cpp and src/Numerics/Solver*.cpp; the class is declared
 *        in AmrMultifluidSolver.H and the device helpers they share are in SolverDetail.H.)
 */

#include "src/Numerics/AmrMultifluidSolver.H"
#include "src/Core/HookCheck.H"
#include "src/Core/BuildInfo.H"
#include "src/Physics/Chemistry/ChemistryModel.H"
#include "src/Physics/Sources/EngineRegistry.H"
#include "src/Core/ParamParser.H"
#include "src/Numerics/Reconstruction.H"
#include "src/Physics/Sources/ElectronBookkeeping.H"
#include "src/Physics/Sources/ElectronThermalExchangeSource.H"
#include "src/Physics/Sources/AmbipolarSplitSource.H"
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
#include <sstream>
#include "src/Numerics/SolverDetail.H"

namespace Tulip {

/**
 * @brief Constructor initializing problem species, state containers,
 * problem source terms, and boundary conditions via ProblemInterface.H.
 */
AmrMultifluidSolver::AmrMultifluidSolver() { setup(); }

void AmrMultifluidSolver::setup() {
  // 0. Parse runtime configuration and parameters deck
  readParameters();
  if (!geom[0].IsCartesian()) {
    amrex::Abort("Tulip: geometry.coord_sys must be 0 (Cartesian): the solver has no terms for curvilinear coordinates");
  }

  // 1. Setup problem physics and species via user hooks
  ProblemSetupPhysics(m_physics_config);

  // Electron model: chosen by the problem (PhysicsConfig::electron_model, config.gamma_e), fixed for the whole run
  m_electrons_evolved = (m_physics_config.electron_model == ElectronModel::Evolved);
  // Recipients of heating and cooling: the stiff sources read the mode from the problem parameters (set before they are built)
  if (m_deck_energy_routing >= 0) {
    m_physics_config.energy_routing = (m_deck_energy_routing == 1) ? EnergyRoutingMode::HeatCapacity : EnergyRoutingMode::Default;
  }
  m_prob_params.set(kEnergyRoutingModeKey, m_physics_config.energy_routing == EnergyRoutingMode::HeatCapacity ? 1.0 : 0.0);
  m_gamma_e = m_physics_config.gamma_e;
  if (m_electrons_evolved && !(m_gamma_e > 1.0)) {
    amrex::Abort("Tulip: config.gamma_e must be > 1 (got " + std::to_string(m_gamma_e) + ")");
  }

  // The chemistry file (tulip.chemistry_file): read with the code units of the problem; its [species] blocks are the species of the run,
  // and every physics block must agree with its switch of ProblemSetupPhysics (a process is on only if both say so)
  if (!m_chemistry_file.empty()) {
    Chem::ChemistryModel::load(m_chemistry_file, m_prob_params, ProblemCodeUnits(m_prob_params));
    const Chem::ChemistryModel &chem = *Chem::ChemistryModel::get();
    chem.checkSwitches(m_physics_config, m_electrons_evolved);
    if (chem.has("SPECIES")) chem.registerSpecies(m_physics_config);
    chem.print();
    if (!m_chemistry_table.empty() && amrex::ParallelDescriptor::IOProcessor()) {
      chem.writeTable(m_chemistry_table);
      amrex::Print() << "  rate table written to " << m_chemistry_table << "\n";
    }
  }

  // If problem configured species declaratively via config.addSpecies(...),
  // register them automatically into the master SpeciesRegistry
  if (!m_physics_config.species.empty()) {
    for (int s = 0; s < static_cast<int>(m_physics_config.species.size());
         ++s) {
      const auto &spec = m_physics_config.species[s];
      // Species with non-zero charge state are treated as ionized fluids coupled to B-field
      bool is_charged = (spec.charge != 0.0);
      Species sp_new(s, spec.name, spec.mass, spec.charge, is_charged, std::make_shared<IdealGasEOS>(spec.gamma));
      if (!(spec.thermal_particles >= 1.0)) amrex::Abort("Tulip: thermal_particles of species '" + spec.name + "' must be >= 1");
      if (spec.thermal_particles != 1.0 && m_physics_config.electron_model != ElectronModel::None) {
        amrex::Abort("Tulip: thermal_particles != 1 is only for electron_model = none (the other electron models set it)");
      }
      sp_new.thermal_particles = spec.thermal_particles;
      if (!spec.trace_parent.empty()) {
        int parent = -1;
        for (int q = 0; q < static_cast<int>(m_physics_config.species.size()); ++q) {
          if (m_physics_config.species[q].name == spec.trace_parent) parent = q;
        }
        if (parent < 0) amrex::Abort("Tulip: species '" + spec.name + "' is a trace of '" + spec.trace_parent + "', which is not a species");
        sp_new.trace_parent = parent;
      }
      m_state.registry().addSpecies(sp_new);
    }
  } else {
    // Fallback to legacy ProblemSetupSpecies if problem defined it directly
    ProblemSetupSpecies(m_state.registry());
  }

  // Validate the species set against the multi-fluid formulation
  {
    const auto &reg = m_state.registry();
    if (reg.numSpecies() > kMaxSpecies) {
      amrex::Abort("Tulip: " + std::to_string(reg.numSpecies()) + " species, more than the compile-time limit " + std::to_string(kMaxSpecies)
                   + ": set MAX_SPECIES = " + std::to_string(reg.numSpecies()) + " (or more) in the GNUmakefile of the problem and rebuild");
    }
    for (int s = 0; s < reg.numSpecies(); ++s) {
      const auto &sp = reg.getSpecies(s);
      // reactions, collisions, trace parents and the variables of the plotfiles find a species by its name
      for (int q = 0; q < s; ++q) {
        if (reg.getSpecies(q).name == sp.name) {
          amrex::Abort("Tulip: two species have the name '" + sp.name + "' (config.addSpecies in ProblemSetupPhysics, or the [species] blocks "
                       "of the chemistry file): every species needs a name of its own");
        }
      }
      if (!(sp.mass > 0.0)) {
        amrex::Abort("Tulip: species '" + sp.name + "' must have a positive mass");
      }
      if (!sp.eos || !(sp.eos->gamma() > 1.0)) {
        amrex::Abort("Tulip: species '" + sp.name + "' must have an adiabatic index gamma > 1");
      }
      // the device kernels build an IdealGasEOS from gamma; any other equation of state would be used by the host-side sources
      // only, i.e. inconsistently
      if (dynamic_cast<const IdealGasEOS *>(sp.eos.get()) == nullptr) {
        amrex::Abort("Tulip: species '" + sp.name + "' has an equation of state other than IdealGasEOS, which the solver kernels "
                     "do not support");
      }
      if (sp.is_charged && !(sp.charge_state > 0.0)) {
        amrex::Abort("Tulip: charged species '" + sp.name +
                     "' must have a positive charge state (ions; electrons are the massless closure fluid)");
      }
    }
    // Trace species (user guide, chapter "Trace Species and Dual Energy"): the parent is a full fluid of the same adiabatic index and the same
    // charge class (charged with charged: the Lorentz force and the electron pressure act on the whole fluid)
    for (int s = 0; s < reg.numSpecies(); ++s) {
      const auto &sp = reg.getSpecies(s);
      if (sp.trace_parent < 0) continue;
      const std::string who = "Tulip: species '" + sp.name + "' is a trace of ";
      if (sp.trace_parent == s) amrex::Abort(who + "itself");
      const auto &par = reg.getSpecies(sp.trace_parent);
      if (par.trace_parent >= 0) amrex::Abort(who + "'" + par.name + "', which is a trace itself (a trace has a full fluid as its parent)");
      if (par.is_charged != sp.is_charged) {
        amrex::Abort(who + "'" + par.name + "': a trace has the charge class of its parent (charged in charged, neutral in neutral)");
      }
      if (par.eos->gamma() != sp.eos->gamma()) amrex::Abort(who + "'" + par.name + "' with a different adiabatic index");
    }
    if (m_electrons_evolved && reg.numChargedSpecies() == 0) {
      amrex::Abort("Tulip: electron_model = evolved requires at least one charged species");
    }
    const bool equal_e_i_temp = (m_physics_config.electron_model == ElectronModel::EqualTemperature);
    if (equal_e_i_temp && reg.numChargedSpecies() == 0) {
      amrex::Abort("Tulip: electron_model = equal_e_i_temp requires at least one charged species");
    }
    m_state.registry().setElectronModel(m_electrons_evolved, m_gamma_e);
    m_state.registry().setEqualElectronTemperature(equal_e_i_temp);
  }

  // Activate absorbing boundary sponge configuration if requested by problem physics
  if (m_physics_config.has_absorbing_boundary && !m_is_shell) {
    m_absorbing_config.enabled = true;
    m_has_absorbing_boundary = true;
  }

  // The immersed body: there if the problem sets has_obstacle, unless the deck removes it with tulip.internal_bc_type = none.
  // Its cells hold the state of ProblemObstacle (fixed, the only treatment)
  if (amrex::ParmParse("tulip").contains("internal_bc_type") && m_internal_bc_type == InternalBoundaryType::None) {
    m_physics_config.has_obstacle = false;
  }
  m_internal_bc_type = m_physics_config.has_obstacle ? InternalBoundaryType::Fixed : InternalBoundaryType::None;

  // Print capability & hook configuration status banner
  amrex::Print()
      << "\n"
      << "====================================================================="
         "===========\n"
      << "Tulip Multi-Fluid Solver Capability & Hook Configuration:\n"
      << "====================================================================="
         "===========\n"
      << "  [Capability Switch]              [Status]    [Associated User "
         "Hook]\n"
      << "  MHD + Dedner GLM Cleaning      : "
      << ((m_state.registry().numChargedSpecies() > 0) ? "ENABLED  " : "NO FIELD ")
      << " : ProblemInitCell (icbc.cpp); on whenever a charged species exists\n"
      << "  Electron Pressure + Ambipolar  : "
      << (m_electrons_evolved ? "EVOLVED  " : (m_state.registry().electronsEqualTemperature() ? "T_e = T_i" : "NONE     "))
      << " : ProblemInitElectronTemperature, ProblemElectronExchangeRate\n"
      << "  Internal Immersed Obstacle     : "
      << (m_physics_config.has_obstacle ? "ENABLED  " : "DISABLED ")
      << " : ProblemObstacle (icbc.cpp)\n"
      << "  Absorbing Sponge Boundary      : "
      << (m_has_absorbing_boundary ? "ENABLED  " : "DISABLED ")
      << " : ProblemAbsorbingTarget (icbc.cpp)\n";
  {
    // the engines (EngineRegistry.H): switched on in ProblemSetupPhysics by name or by the equivalent flag
    const std::vector<std::string> on = m_physics_config.enabledEngines();
    for (const auto &e : EngineRegistry::instance().all()) {
      const bool enabled = std::find(on.begin(), on.end(), e.id) != on.end();
      std::string hooks;
      for (Hook h : e.required_hooks) hooks += (hooks.empty() ? "" : ", ") + std::string(hookInfo(h).name);
      std::string label = "Engine " + e.id;
      label.resize(std::max<size_t>(label.size(), 32), ' ');
      amrex::Print() << "  " << label << ": " << (enabled ? "ENABLED  " : "DISABLED ") << " : " << e.description
                     << (hooks.empty() ? "" : "  [hooks: " + hooks + "]") << "\n";
    }
    for (const auto &id : on) {
      if (EngineRegistry::instance().find(id) == nullptr) {
        amrex::Abort("Tulip: config.enableEngine(\"" + id + "\"): no such engine. Registered engines: " +
                     EngineRegistry::instance().knownIds());
      }
    }
  }
  amrex::Print() << "====================================================================="
                    "===========\n\n";

  amrex::Print() << "Formulation: split multi-fluid GLM-MHD (hydrodynamic species energies, Lorentz force "
                    "f_s*(J x B) as source, conservative total-energy correction)\n";

  // Electron state (entropy density S_e) is allocated by the state only if the electrons are evolved
  m_state.setHasElectrons(m_electrons_evolved);

  // 2. Setup problem-specific source terms via user hooks
  ProblemSetupSources(m_source_manager, m_prob_params);

  // The engines that the problem switched on (EngineRegistry.H): the built-in ones in a fixed order (collisions, photoionization,
  // cooling, reactions, body force), then the others in the order of config.enableEngine
  int num_reactions = 0;
  {
    EngineContext ectx{m_physics_config, m_state.registry(), m_prob_params};
    for (const std::string &id : m_physics_config.enabledEngines()) {
      m_source_manager.addSource(EngineRegistry::instance().find(id)->make(ectx));
    }
    num_reactions = ectx.num_reactions;
  }

  // Evolved electrons: the generic thermal exchange between the electrons and every species (rates from the problem hook
  // ProblemElectronExchangeRate) and the electron-number rule of the stiff integration (destroyed electrons carry their energy)
  if (m_electrons_evolved) {
    m_source_manager.addSource(std::make_shared<ElectronThermalExchangeSource>(m_prob_params));
    m_source_manager.setElectronBookkeeping(std::make_shared<ElectronBookkeeping>(m_prob_params));
  }

  // Ambipolar split (evolved electrons, >= 2 species): the hydrodynamic step gives -grad(p_e) to all species by mass, the
  // stiff step adds the rest (f_s - rho_s / rho) (-grad p_e) together with the collisions (AmbipolarSplitSource.H)
  m_ambipolar_split = m_electrons_evolved && (m_state.registry().numSpecies() >= 2);
  // Lorentz split (tulip.lorentz_split, >= 2 species of which one is charged): the same for the Lorentz force; the stiff source
  // then receives the sum of the two remainders
  {
    bool charged = false;
    for (int s = 0; s < m_state.registry().numSpecies(); ++s) charged = charged || m_state.registry().getSpecies(s).is_charged;
    m_lorentz_split = m_lorentz_split_requested && charged && (m_state.registry().numSpecies() >= 2);
  }
  // Pressure split (tulip.pressure_split, >= 2 species, collisions on): the pressure force of the fluid step by mass, the
  // remainder of each species stiff with the collisions (user guide, chapter "Collisionally Coupled Species"); without collisions it has nothing to act
  // with and is not used
  m_pressure_split = m_pressure_split_requested && (m_state.registry().numSpecies() >= 2) &&
                     m_physics_config.enable_collisional_coupling;
  // Coupled dissipation (tulip.coupled_dissipation; user guide, section "Reducing the numerical mixing of species"): the same conditions
  m_coupled_dissipation = m_coupled_dissipation_requested && (m_state.registry().numSpecies() >= 2) &&
                          m_physics_config.enable_collisional_coupling;
  if (m_pressure_split || m_coupled_dissipation) {
    amrex::Print() << "Force split (user guide, chapter \"Collisionally Coupled Species\"):" << (m_pressure_split ? " pressure split ON (pressure and source forces "
                      "of the fluid step by mass, the remainder of each species stiff with the collisions; tulip.pressure_split = 0 "
                      "turns it off; pressure force of a species below " + std::to_string(m_pressure_split_trace) +
                      " of the cell mass bounded by p_s grad ln p_s, tulip.pressure_split_trace)." : std::string()) << (m_coupled_dissipation ? " Coupled dissipation ON (composition part of the species "
                      "HLL dissipation from the coupled gas; tulip.coupled_dissipation = 0 turns it off)." : "") << "\n";
  }
  if (m_ambipolar_sts_requested && !m_lorentz_split_requested) {
    amrex::Abort("Tulip: tulip.ambipolar_sts = 1 requires tulip.lorentz_split = 1 (the super time stepping integrates the ambipolar "
                 "drift of the Lorentz split)");
  }
  m_ambipolar_sts = m_ambipolar_sts_requested && m_lorentz_split;
  if (forceSplit()) m_source_manager.addSource(std::make_shared<AmbipolarSplitSource>(&m_ambipolar_force));

  // Absorbing layer: applied in half steps of its own before and after the fluid step (applyAbsorbingLayer), not with the sources
  if (m_has_absorbing_boundary) {
    m_absorbing_layer = std::make_shared<AbsorbingLayerSource>(m_absorbing_config, m_prob_params);
  }

  // Immersed-body flags are shared with the sources (opaque cells for radiation)
  m_source_manager.setCellFlags(&m_cell_flags);

  amrex::Print() << "Compile-time limits: " << kMaxSpecies << " species (MAX_SPECIES), " << kMaxPhotoChannels
                 << " absorption channels (MAX_PHOTO_CHANNELS)\n";

  // Core files that the problem directory replaces by its own copy: they change what the run computes
  if (!overriddenCoreFiles().empty()) {
    amrex::Print() << "Core files overridden by the problem directory (the copy there is compiled instead of the core file):\n";
    for (const auto &o : overriddenCoreFiles()) {
      amrex::Print() << "  " << o.path << (o.outdated ? "   [OUT OF DATE or without a record of the core version it was copied from]" : "") << "\n";
    }
  }

  // The hooks that the enabled features need must come from the problem (a weak default of the core would run silently)
  {
    HookContext hctx;
    hctx.restarting = !m_restart_file.empty() && m_restart_file != "none" && m_restart_file != "None" &&
                      m_restart_file != "0" && m_restart_file != "false";
    for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
      for (int side = 0; side < 2; ++side) {
        if (m_bc_type[idim][side] == BoundaryType::UserDef || m_bc_type[idim][side] == BoundaryType::OpenInflow) {
          hctx.userdef_boundary = true;
        }
      }
    }
    if (!m_is_shell) shellBoundaryHooks(hctx.userdef_boundary, hctx.shell_body);   // the radial boundaries of the shell (createShell, below)
    hctx.absorbing = m_has_absorbing_boundary;
    hctx.electrons_evolved = m_electrons_evolved;
    hctx.equal_e_i_temp = (m_physics_config.electron_model == ElectronModel::EqualTemperature);
    hctx.gamma_e = m_gamma_e;
    hctx.num_reactions = num_reactions;
    checkProblemHooks(m_physics_config, m_state.registry(), m_prob_params, hctx);
  }

  // Log summary of active stiff and non-stiff physics engines
  m_source_manager.printSummary();

  // 3. Initialize multi-level state container across all AMR levels
  m_state.init(m_state.registry(), max_level);

  // 4. Setup default boundary conditions
  setupDefaultBCs();

  if (m_is_shell) return;
  // Spherical shell ([shell] section of the deck): a second solver
  createShell();

  // 5. All deck keys have been read: an unknown key stops the run here, before any grid is built
  checkInputs();
}

/**
 * @brief Initializes level 0 mesh grids from scratch or restarts from existing plotfile.
 * Handles:
 * - (Problem parameters were loaded from the inputs by readParameters())
 * - Checking if a restart plotfile was specified
 * - Running InitFromScratch(0.0) which recursively triggers MakeNewLevelFromScratch
 * - Performing bottom-up average_down synchronization from finest level to Level 0
 * - Preparing multi-level radiation hierarchy (optical depth ray tracing)
 * - Writing the initial step 0 plotfile
 */
void AmrMultifluidSolver::initSimulation() {
  ensureProperNesting();
  // Branch between restart restore and initial startup from scratch
  if (!m_restart_file.empty() && m_restart_file != "none" &&
      m_restart_file != "None" && m_restart_file != "0" &&
      m_restart_file != "false") {
    std::string actual_file = m_restart_file;
    if (m_restart_file == "last" || m_restart_file == "latest" ||
        m_restart_file == "auto") {
      actual_file = findLatestPlotfile(m_plot_file_prefix);
    }
    restart(actual_file);
    initShell(actual_file);
    // A plotfile written with insufficient nesting (before ensureProperNesting existed) is regridded once before the
    // first step: the new grids are nested, the data come from the valid cells of the old ones
    if (m_nesting_repair) {
      amrex::Print() << "Tulip: the restored grids are not properly nested; the hierarchy is regridded before the first step\n";
      regridHierarchy();
    }
  } else {
    // Generate initial mesh hierarchy starting from Level 0
    InitFromScratch(0.0);
    if (!gridsProperlyNested(true)) {
      amrex::Abort("Tulip: the initial hierarchy is not properly nested (see the message above); raise amr.n_proper");
    }
    int num_sp = m_state.registry().numSpecies();
    // Synchronize coarse cells covered by fine cells across all initial levels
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
      applyInternalBoundary(lev - 1, 0.0);
      enforceLevelFloors(lev - 1, 0.0, 0, false);
    }
    initShell("");
    // Prepare multi-level radiation ray tracing and optical depths
    m_source_manager.prepareHierarchy(m_state, geom, finest_level, 0.0, 0.0);
    // Write initial step 0 plotfile
    writePlotfile();
  }

  // Every input has been read at this point (checkInputs also ran at the end of the constructor)
  checkInputs();
}

/**
 * @brief Main simulation time-integration loop. Advances the multifluid MHD system
 * from current time to target_time, with periodic AMR regridding and plotfile outputs.
 *
 * @param target_time Final physical simulation time.
 * @param max_steps Maximum number of time integration steps.
 */
void AmrMultifluidSolver::evolve(Real target_time, int max_steps) {
  if (m_shell_alone) {
    evolveShellAlone(target_time, max_steps);
    return;
  }
  // Output mode: time interval (default plot_dt = stop_time / 100) unless a step interval was given
  const bool plot_by_time = (m_plot_int <= 0);
  if (plot_by_time) {
    if (!(m_plot_dt > 0.0)) {
      if (!(target_time > 0.0)) amrex::Abort("Tulip: no output interval: give tulip.plot_dt or a positive stop_time");
      m_plot_dt = target_time / 100.0;
    }
    // first output time strictly after the current time (the current state was written at start-up or is the restart file)
    m_next_plot_time = (std::floor(m_cum_time / m_plot_dt + 1.0e-9) + 1.0) * m_plot_dt;
  }

  // March forward in time until target time or step limit reached. The times of the steps add up with round-off: a state within a
  // relative 1e-12 of the target time is at the target time, and no further step is taken
  bool last_state_written = (m_step_count == 0);   // the initial state was written at start-up
  while (m_cum_time < target_time * (1.0 - 1.0e-12) && m_step_count < max_steps) {
    last_state_written = false;
    // wall-clock time of the step (rank 0), from here to the step line after the reductions below (regrid and output excluded)
    const double wall_start = amrex::ParallelDescriptor::second();
    // Dedner GLM speed first, so that the CFL condition below includes the cleaning waves of this step
    computeGLMSpeed();
    // Dynamic CFL timestep computation across all active AMR levels
    Real dt = m_subcycling ? computeCoarseTimeStep() : computeTimeStep();
    // Clamp the step to land exactly on the target time and, in the time-interval mode, on the next output time
    if (m_cum_time + dt > target_time) {
      dt = target_time - m_cum_time;
    }
    bool output_now = false;
    if (plot_by_time && m_cum_time + dt >= m_next_plot_time * (1.0 - 1.0e-12)) {
      dt = std::min(dt, m_next_plot_time - m_cum_time);
      output_now = true;
    }
    // computeTimeStep stops on a non-finite state; a step that is still not positive and finite must not be taken
    if (!(dt > 0.0) || !std::isfinite(dt)) {
      std::ostringstream msg;
      msg << "Tulip: time step " << dt << " at t = " << std::scientific << std::setprecision(6) << m_cum_time
          << " (after step " << m_step_count << ") is not positive and finite; the run stops.";
      amrex::Abort(msg.str());
    }

    // Advance full multifluid system by dt using Strang-split TVD-RK2 and SUNDIALS CVODE
    if (m_shell) coupleShell(m_cum_time, dt);
    if (m_subcycling) {
      advanceCoarseStep(dt);
    } else {
      advanceStep(dt);
    }
    if (m_shell) closeInterfaceStep();

    // Domain-wide MPI reduction for CVODE stiff source diagnostics
    long global_steps = m_step_cvode_stats.num_steps;
    long global_nonlin = m_step_cvode_stats.num_nonlin_iters;
    long global_rhs = m_step_cvode_stats.num_rhs_evals;
    long global_cells = m_step_cvode_stats.num_cells;
    long global_active = m_step_cvode_stats.num_cells_active;
    long global_skipped = m_step_cvode_stats.num_cells_skipped;
    long global_explicit = m_step_cvode_stats.num_cells_explicit;
    long global_retried = m_step_cvode_stats.num_cells_retried;
    long global_max_steps = m_step_cvode_stats.max_steps_cell;
    long global_max_nonlin = m_step_cvode_stats.max_nonlin_cell;

    amrex::ParallelDescriptor::ReduceLongSum(global_steps);
    amrex::ParallelDescriptor::ReduceLongSum(global_nonlin);
    amrex::ParallelDescriptor::ReduceLongSum(global_rhs);
    amrex::ParallelDescriptor::ReduceLongSum(global_cells);
    amrex::ParallelDescriptor::ReduceLongSum(global_active);
    amrex::ParallelDescriptor::ReduceLongSum(global_skipped);
    amrex::ParallelDescriptor::ReduceLongSum(global_explicit);
    amrex::ParallelDescriptor::ReduceLongSum(global_retried);
    amrex::ParallelDescriptor::ReduceLongMax(global_max_steps);
    amrex::ParallelDescriptor::ReduceLongMax(global_max_nonlin);

    int global_floors = m_step_floors_triggered;
    amrex::ParallelDescriptor::ReduceIntSum(global_floors);
    std::string floor_tag = (global_floors > 0) ? " *" : "";
    // ambipolar super time stepping: largest number of RKL2 stages of the step (stage counts are equal on all ranks)
    const std::string sts_tag = m_ambipolar_sts ? (" | sts " + std::to_string(m_sts_stages_max)) : std::string();
    // outflow through userdef faces (a setup error, see userdefOutflowTag): shown on the step line while it lasts
    const std::string userdef_tag = userdefOutflowTag() + (m_shell ? " | shell " + std::to_string(m_shell_substeps) : std::string());
    std::string fail_tag =
        (global_retried > 0)
            ? (" [" + std::to_string(global_retried) + " cell(s) integrated in sub-intervals]")
            : "";

    // the reductions above are collective, so every rank has finished the advance when rank 0 reads the clock
    std::ostringstream wall_tag;
    wall_tag << " | wall " << std::setprecision(4) << (amrex::ParallelDescriptor::second() - wall_start) << " s";

    // Log step progress: step, time, time step, percentage of the run (time / stop time), finest level, wall-clock time of the step, percentage of the cells integrated by CVODE (not skipped, not advanced by the explicit pre-step), CVODE Newton iterations per cell (average, maximum)
    if (global_cells > 0) {
      Real avg_newton = (global_active > 0)
                            ? static_cast<Real>(global_nonlin) / global_active
                            : 0.0;
      amrex::Print() << "Step " << std::setw(5) << m_step_count
                     << " | t = " << std::scientific << std::setprecision(4)
                     << m_cum_time << " | dt = " << std::scientific
                     << std::setprecision(3) << dt << " | " << std::fixed << std::setprecision(1)
                     << 100.0 * m_cum_time / target_time << "% | ref " << finest_level << wall_tag.str()
                     << " | cvode " << std::fixed << std::setprecision(1)
                     << 100.0 * static_cast<Real>(global_active - global_explicit) / global_cells << "%"
                     << " | iters avg " << std::fixed << std::setprecision(1) << avg_newton
                     << " max " << global_max_nonlin << sts_tag << userdef_tag << fail_tag << floor_tag
                     << std::endl
                     << std::defaultfloat;
    } else {
      amrex::Print() << "Step " << std::setw(5) << m_step_count
                     << " | t = " << std::scientific << std::setprecision(4)
                     << m_cum_time << " | dt = " << std::scientific
                     << std::setprecision(3) << dt << " | " << std::fixed << std::setprecision(1)
                     << 100.0 * m_cum_time / target_time << "% | ref " << finest_level << wall_tag.str()
                     << sts_tag << floor_tag << std::endl
                     << std::defaultfloat;
    }

    // Periodic adaptive mesh refinement (regridding)
    // (a new level of tulip.level_schedule is created at once, not at the next regrid_int)
    bool level_switch = false;
    if (!m_level_schedule.empty()) {
      const int allowed = allowedFinestLevel(m_cum_time);
      if (m_sched_level >= 0 && allowed != m_sched_level) {
        level_switch = true;
        amrex::Print() << "  [level schedule] t = " << m_cum_time << ": the finest level allowed is now " << allowed << "\n";
      }
      m_sched_level = allowed;
    }
    if ((m_regrid_int > 0 && m_step_count % m_regrid_int == 0) || level_switch) {
      if (m_shell) addInterfaceRegion(-1.0);
      regridHierarchy();
      if (m_shell) {
        for (int lev = 0; lev <= finest_level; ++lev) applyInternalBoundary(lev, m_cum_time);   // the shell solution in the new covered cells
        addInterfaceRegion(1.0);
      }
    }

    // Plotfile output: at the output times (time mode) or every plot_int steps (step mode)
    if (plot_by_time) {
      if (output_now || m_cum_time >= m_next_plot_time * (1.0 - 1.0e-12)) {
        writePlotfile();
        last_state_written = true;
        while (m_next_plot_time <= m_cum_time * (1.0 + 1.0e-12)) m_next_plot_time += m_plot_dt;
      }
    } else if (m_step_count % m_plot_int == 0) {
      writePlotfile();
      last_state_written = true;
    }
  }
  // Write the final state unless the last step already did
  if (!last_state_written) writePlotfile();
}

} // namespace Tulip
