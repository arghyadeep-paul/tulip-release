/**
 * @file SolverRuntimeParameters.cpp
 * @brief AmrMultifluidSolver, part: deck parameters: boundary types, readParameters, checkInputs.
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
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include "src/Numerics/SolverDetail.H"

namespace Tulip {

void AmrMultifluidSolver::setupDefaultBCs() {
  // Configure boundary condition record for each fluid variable:
  // Periodic dimensions use int_dir (interior periodic), non-periodic use foextrap (first-order zero gradient)
  m_bcrec.resize(NUM_FLUID_VARS);
  for (int n = 0; n < NUM_FLUID_VARS; ++n) {
    for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
      if (geom[0].isPeriodic(idim)) {
        m_bcrec[n].setLo(idim, amrex::BCType::int_dir);
        m_bcrec[n].setHi(idim, amrex::BCType::int_dir);
      } else {
        m_bcrec[n].setLo(idim, amrex::BCType::foextrap);
        m_bcrec[n].setHi(idim, amrex::BCType::foextrap);
      }
    }
  }
}

/**
 * @brief Parses boundary condition string token into BoundaryType enum value.
 * Converts to lowercase and matches against supported keywords:
 * - "userdef" / "inflow" / "dirichlet" -> BoundaryType::UserDef
 * - "reflective" / "wall" -> BoundaryType::Reflective
 * - "periodic" -> BoundaryType::Periodic
 * - "absorbing" / "sponge" / "buffer" -> BoundaryType::Absorbing
 * - "diode" / "outflow_no_inflow" -> BoundaryType::Diode
 * - "open_inflow" / "outflow_or_userdef" -> BoundaryType::OpenInflow
 * - fallback / "zero-gradient" / "outflow" -> BoundaryType::ZeroGradient
 */
AmrMultifluidSolver::BoundaryType
AmrMultifluidSolver::parseBoundaryType(const std::string &str) {
  std::string s = str;
  // Convert token string to lowercase for case-insensitive matching
  std::transform(s.begin(), s.end(), s.begin(),
                 [](unsigned char c) { return std::tolower(c); });
  if (s == "userdef" || s == "user_def" || s == "inflow" || s == "dirichlet") {
    return BoundaryType::UserDef;
  } else if (s == "reflective" || s == "reflect" || s == "wall") {
    return BoundaryType::Reflective;
  } else if (s == "periodic") {
    return BoundaryType::Periodic;
  } else if (s == "absorbing" || s == "absorb" || s == "sponge" ||
             s == "buffer") {
    return BoundaryType::Absorbing;
  } else if (s == "diode" || s == "outflow_no_inflow") {
    return BoundaryType::Diode;
  } else if (s == "open_inflow" || s == "outflow_or_userdef") {
    return BoundaryType::OpenInflow;
  } else if (s == "zero_gradient" || s == "zero-gradient" || s == "zerogradient" || s == "neumann" || s == "outflow") {
    return BoundaryType::ZeroGradient;
  }
  amrex::Abort("Tulip: unknown boundary condition '" + str +
               "'; valid: zero_gradient (zero-gradient, zerogradient, neumann, outflow), periodic, reflective (reflect, wall), "
               "userdef (user_def, inflow, dirichlet), diode (outflow_no_inflow), open_inflow (outflow_or_userdef), "
               "absorbing (absorb, sponge, buffer)");
  return BoundaryType::ZeroGradient;
}

/**
 * @brief Parses internal obstacle boundary condition string token into InternalBoundaryType enum.
 * Supported options:
 * - "none" / "off" / "disabled" -> InternalBoundaryType::None
 * - "fixed" / "dirichlet" -> InternalBoundaryType::Fixed (any other word stops the run)
 */
AmrMultifluidSolver::InternalBoundaryType
AmrMultifluidSolver::parseInternalBoundaryType(const std::string &str) {
  std::string s = str;
  std::transform(s.begin(), s.end(), s.begin(),
                 [](unsigned char c) { return std::tolower(c); });
  if (s == "none" || s == "off" || s == "disabled") {
    return InternalBoundaryType::None;
  }
  if (s == "fixed" || s == "dirichlet") {
    return InternalBoundaryType::Fixed;
  }
  amrex::Abort("Tulip: unknown internal boundary type '" + str + "'; valid: none (off, disabled), fixed (dirichlet)");
  return InternalBoundaryType::None;
}

/**
 * @brief Stops the run if the deck contains a key that nothing read (a misspelled or obsolete key, whose value would
 * silently have no effect), or a number outside the range of its key (ParamParser::checkCoreValues). AMReX marks every ParmParse
 * entry that a query touched, so the first check covers the core keys, the AMReX keys (geometry., amr., amrex.) and every key that a
 * problem hook reads through ParmParse; the `problem.` keys are checked against the declaration of the problem (ParameterSet,
 * loadProblemParams).
 */
void AmrMultifluidSolver::checkInputs() const {
  std::vector<std::string> unused = amrex::ParmParse::getUnusedInputs();
  // AMReX reads amr.ref_ratio only when there is more than one level: a deck may keep it with max_level = 0
  if (max_level == 0) {
    unused.erase(std::remove_if(unused.begin(), unused.end(), [](const std::string &k) { return k.rfind("amr.ref_ratio", 0) == 0; }),
                 unused.end());
  }
  if (unused.empty()) {
    ParamParser::checkCoreValues();
    return;
  }
  std::string msg = "Tulip: " + std::to_string(unused.size()) +
                    " unknown or unused key(s) in the deck (misspelled or obsolete; `tulip --help-params` lists the valid keys). "
                    "A key can also be unused because the option it belongs to is off (e.g. amr.ref_ratio needs amr.max_level > 0):";
  for (const auto &key : unused) msg += "\n    " + key;
  amrex::Abort(msg);
}

void AmrMultifluidSolver::readParameters() {
  // Problem parameters: every numeric problem.<key> entry of the inputs (single source of truth)
  ParameterSet declared;
  ProblemDeclareParameters(declared);
  ParamParser::loadProblemParams(m_prob_params, declared);

  // Parse runtime options from the "tulip" block in inputs
  amrex::ParmParse pp("tulip");
  // Courant-Friedrichs-Lewy (CFL) stability factor
  pp.query("cfl", m_cfl);
  // Keys of the GLM cleaning that no longer exist: c_h is always the largest signal speed (see computeGLMSpeed)
  for (const char *old_key : {"ch_speed", "cp_damping"}) {
    if (pp.contains(old_key)) {
      amrex::Abort(std::string("Tulip: the deck key tulip.") + old_key +
                   " was removed: the GLM speed c_h is the largest signal speed of the grid, evaluated before every step; "
                   "the damping is set by tulip.glm_alpha");
    }
  }
  // Dedner GLM parabolic damping rate factor alpha
  pp.query("glm_alpha", m_glm_alpha);
  // TVD slope limiter selection (vanleer, minmod, mc)
  std::string str_limiter = "vanleer";
  if (pp.query("limiter", str_limiter)) {
    std::string s = str_limiter;
    for (auto &c : s) c = std::tolower(c);
    if (s == "minmod") {
      m_limiter = LimiterType::Minmod;
    } else if (s == "mc") {
      m_limiter = LimiterType::MC;
    } else if (s == "vanleer") {
      m_limiter = LimiterType::VanLeer;
    } else {
      amrex::Abort("tulip.limiter must be one of: vanleer, minmod, mc (got '" + str_limiter + "')");
    }
  } else {
    m_limiter = LimiterType::VanLeer;
  }
  // Boundary slopes: second-order reconstruction at reflective and zero-gradient domain boundaries (SolverDetail.H)
  {
    int v = 0;
    pp.query("boundary_slopes", v);
    if (v != 0 && v != 1) amrex::Abort("tulip.boundary_slopes must be 0 or 1");
    g_boundary_slopes = (v == 1);
  }
  // Plotfile output: by simulation-time interval (tulip.plot_dt, the default mode) or by step interval (tulip.plot_int).
  // Without either key the interval is stop_time / 100 (set in evolve). Giving both is ambiguous and stops the run.
  {
    const bool has_dt = pp.query("plot_dt", m_plot_dt);
    const bool has_int = pp.query("plot_int", m_plot_int);
    if (has_dt && has_int) {
      amrex::Abort("Tulip: give either tulip.plot_dt (simulation-time interval) or tulip.plot_int (step interval), not both");
    }
    if (has_dt && !(m_plot_dt > 0.0)) amrex::Abort("Tulip: tulip.plot_dt must be > 0");
    if (has_int && m_plot_int <= 0) amrex::Abort("Tulip: tulip.plot_int must be > 0");
    // neither key: time-interval mode with plot_dt = stop_time / 100, set by evolve() (which knows the stop time)
  }
  pp.query("plot_file", m_plot_file_prefix);
  pp.query("plot_primitives_only", m_plot_primitives_only);
  pp.query("write_plotfiles", m_write_plotfiles);
  pp.query("restart", m_restart_file);
  pp.query("restart_embed", m_restart_embed);

  // Dedicated Rank 0 I/O toggle to protect high-performance cluster filesystems
  amrex::ParmParse pp_io("io");
  std::string str_r0_io;
  if (pp.query("only_rank0_io", str_r0_io) || pp_io.query("only_rank0_io", str_r0_io)) {
    std::string s = str_r0_io;
    for (auto &c : s) c = std::tolower(c);
    m_only_rank0_io = (s == "1" || s == "true" || s == "yes" || s == "on" || s == "t");
  } else {
    pp.query("only_rank0_io", m_only_rank0_io);
    pp_io.query("only_rank0_io", m_only_rank0_io);
  }
  pp.query("plot_nfiles", m_plot_nfiles);
  pp_io.query("plot_nfiles", m_plot_nfiles);
  // Runtime warning diagnostics toggle
  std::string str_warn;
  if (pp.query("warnings", str_warn)) {
    std::string s = str_warn;
    for (auto &c : s)
      c = std::tolower(c);
    m_warnings =
        (s == "1" || s == "true" || s == "yes" || s == "on" || s == "t");
  } else {
    pp.query("warnings", m_warnings);
  }
  // tulip.warnings_file: the [TULIP WARNING] lines (positivity repairs, PLM fallbacks, explicit relative forces) go to this file,
  // appended (a restart continues it), so that the standard output (a batch log) keeps the step lines readable
  pp.query("warnings_file", m_warnings_file);
  if (!m_warnings_file.empty() && !m_is_shell && amrex::ParallelDescriptor::IOProcessor()) {
    m_warn_stream = std::make_shared<std::ofstream>(m_warnings_file, std::ios::app);
    if (!m_warn_stream->good()) amrex::Abort("Tulip: cannot open tulip.warnings_file '" + m_warnings_file + "'");
    *m_warn_stream << "# TULIP warnings, run started (restart: " << (m_restart_file.empty() ? std::string("none") : m_restart_file) << ")\n";
  }
  if (!m_warnings_file.empty()) amrex::Print() << "Tulip: [TULIP WARNING] lines go to " << m_warnings_file << "\n";
  // tulip.warnings implies verbose_floors unless verbose_floors is given (a run with many repairs of negligible species can
  // keep the warnings and drop the per-cell lines)
  if (!pp.query("verbose_floors", m_verbose_floors) && m_warnings)
    m_verbose_floors = true;

  // Split-formulation options
  pp.query("gyro_coupling", m_gyro_coupling);
  pp.query("subcycling", m_subcycling);
  pp.query("radiation_once_per_step", m_radiation_once);
  pp.query("radiation_interval", m_radiation_interval);
  {
    amrex::Vector<Real> sched;
    if (pp.queryarr("level_schedule", sched)) {
      if (sched.size() < 2 || sched.size() % 2 != 0)
        amrex::Abort("tulip.level_schedule needs pairs 't0 L0 t1 L1 ...' (an even number of values)");
      m_level_schedule.clear();
      for (std::size_t i = 0; i + 1 < sched.size(); i += 2) {
        const Real t = sched[i];
        const int lv = static_cast<int>(std::lround(sched[i + 1]));
        if (lv < 0 || std::abs(sched[i + 1] - lv) > 1.0e-9)
          amrex::Abort("tulip.level_schedule: the levels must be integers >= 0");
        if (i == 0 && std::abs(t) > 1.0e-12) amrex::Abort("tulip.level_schedule: the first time must be 0");
        if (i > 0 && !(t > m_level_schedule.back().first)) amrex::Abort("tulip.level_schedule: the times must increase");
        m_level_schedule.emplace_back(t, lv);
      }
    }
  }
  pp.query("lorentz_split", m_lorentz_split_requested);
  pp.query("pressure_split", m_pressure_split_requested);
  pp.query("pressure_split_trace", m_pressure_split_trace);
  pp.query("cell_trace", m_cell_trace);
  pp.query("dual_energy", m_dual_energy);
  pp.query("dual_energy_select", m_dual_select);
  pp.query("dual_energy_sync", m_dual_sync);
  pp.query("coupled_dissipation", m_coupled_dissipation_requested);
  pp.query("ambipolar_sts", m_ambipolar_sts_requested);
  pp.query("ion_inertial_length", m_ion_inertial_length);
  pp.query("energy_correction_eps", m_energy_correction_eps);
  // CVODE tolerances: relative tolerance, absolute tolerance as a fraction of the cell totals (SundialsOdeSolver::
  // cellAbsTolerances) and the maximum number of internal steps of one integration
  if (pp.contains("cvode_atol")) {
    amrex::Abort("Tulip: tulip.cvode_atol was removed: the absolute tolerance is now relative to the cell totals, "
                 "tulip.cvode_atol_frac (default 1e-12)");
  }
  Real cvode_rtol = 1.0e-6, cvode_atol_frac = 1.0e-12;
  long cvode_max_steps = 50000;
  pp.query("cvode_rtol", cvode_rtol);
  pp.query("cvode_atol_frac", cvode_atol_frac);
  pp.query("cvode_max_steps", cvode_max_steps);
  if (!(cvode_rtol > 0.0) || !(cvode_atol_frac > 0.0) || cvode_max_steps <= 0) {
    amrex::Abort("Tulip: tulip.cvode_rtol, tulip.cvode_atol_frac and tulip.cvode_max_steps must be > 0");
  }
  m_source_manager.setOdeTolerances(cvode_rtol, cvode_atol_frac, cvode_max_steps);
  // explicit Heun-Euler pre-step before CVODE (SundialsOdeSolver::setExplicitPrestep), on by default
  bool ode_optimise = true;
  pp.query("ode_optimise", ode_optimise);
  m_source_manager.setOdeExplicitPrestep(ode_optimise);
  m_source_manager.setOdeDualEnergy(dualSelect());   // dual energy: the stiff step starts from the internal energy where selected
  // linear algebra of CVODE (SundialsOdeSolver::setFastDenseLU, setJacobianReuse), on by default; 0 restores SUNDIALS' dense
  // LU and CVODE's own difference-quotient Jacobian in every cell. Reuse groups: the blocking factor of each level along x.
  bool cvode_fast_lu = true, cvode_reuse_jacobian = true;
  Real cvode_reuse_jacobian_gate = 0.3;
  pp.query("cvode_fast_lu", cvode_fast_lu);
  pp.query("cvode_reuse_jacobian", cvode_reuse_jacobian);
  pp.query("cvode_reuse_jacobian_gate", cvode_reuse_jacobian_gate);
  if (!(cvode_reuse_jacobian_gate >= 0.0)) {
    amrex::Abort("Tulip: tulip.cvode_reuse_jacobian_gate must be >= 0");
  }
  std::vector<int> reuse_group(max_level + 1, 1);
  for (int lev = 0; lev <= max_level; ++lev) reuse_group[lev] = std::max(1, blockingFactor(lev)[0]);
  m_source_manager.setOdeLinearAlgebra(cvode_fast_lu, cvode_reuse_jacobian, cvode_reuse_jacobian_gate, reuse_group);
  {
    std::string str_ec = "shocks";
    pp.query("energy_correction", str_ec);
    for (auto &c : str_ec) c = std::tolower(c);
    if (str_ec == "all") {
      m_energy_correction = EnergyCorrection::All;
    } else if (str_ec == "shocks") {
      m_energy_correction = EnergyCorrection::Shocks;
    } else if (str_ec == "off" || str_ec == "none") {
      m_energy_correction = EnergyCorrection::Off;
    } else {
      amrex::Abort("tulip.energy_correction must be one of: all, shocks, off (got '" + str_ec + "')");
    }
    std::string str_ge = "heat";
    pp.query("glm_energy", str_ge);
    for (auto &c : str_ge) c = std::tolower(c);
    if (str_ge != "heat" && str_ge != "field" && str_ge != "conserved") {
      amrex::Abort("tulip.glm_energy must be one of: heat, field, conserved (got '" + str_ge + "')");
    }
    m_glm_energy_in_field = (str_ge == "field");
    m_glm_energy_conserved = (str_ge == "conserved");
  }

  // Electron model: fixed when the problem is built (PhysicsConfig, ProblemSetupPhysics); no deck key
  for (const char *old_key : {"enable_electron_energy", "enable_ambipolar_force", "coulomb_coupling_coeff"}) {
    if (pp.contains(old_key)) {
      amrex::Abort(std::string("Tulip: the deck key tulip.") + old_key +
                   " was removed: set config.electron_model in ProblemSetupPhysics (physics.cpp), and define the electron-ion exchange "
                   "with the problem hook ProblemElectronExchangeRate (see the user guide, section Electrons of the chapter The Physical Model)");
    }
  }
  for (const char *old_key : {"electron_model", "gamma_e"}) {
    if (pp.contains(old_key)) {
      amrex::Abort(std::string("Tulip: the deck key tulip.") + old_key +
                   " was removed: the electron model is fixed when the problem is built; set config.electron_model = "
                   "ElectronModel::None | Evolved | EqualTemperature and config.gamma_e in ProblemSetupPhysics (physics.cpp)");
    }
  }
  pp.query("chemistry_file", m_chemistry_file);
  pp.query("chemistry_table", m_chemistry_table);
  {
    std::string str_er;
    if (pp.query("energy_routing", str_er)) {
      for (auto &c : str_er) c = std::tolower(c);
      if (str_er == "default") {
        m_deck_energy_routing = 0;
      } else if (str_er == "heat_capacity") {
        m_deck_energy_routing = 1;
      } else {
        amrex::Abort("tulip.energy_routing must be one of: default, heat_capacity (got '" + str_er + "')");
      }
    }
  }

  // Also query global namespace for restart
  amrex::ParmParse pp_root;
  pp_root.query("restart", m_restart_file);

  // Internal immersed boundary condition type
  std::string str_int_bc;
  if (pp.query("internal_bc_type", str_int_bc)) {
    m_internal_bc_type = parseInternalBoundaryType(str_int_bc);
  }

  // Initialize boundary types: Periodic if geom[0].isPeriodic, else
  // ZeroGradient
  for (int idim = 0; idim < 3; ++idim) {
    bool is_per = (idim < AMREX_SPACEDIM) ? geom[0].isPeriodic(idim) : false;
    m_bc_type[idim][0] =
        is_per ? BoundaryType::Periodic : BoundaryType::ZeroGradient;
    m_bc_type[idim][1] =
        is_per ? BoundaryType::Periodic : BoundaryType::ZeroGradient;
  }

  // the shell has no Cartesian faces (its radial boundaries: shell.inner_bc, shell.outer_bc, createShell) and no outer sponge
  if (!m_is_shell) {
  // Parse directional physical boundary conditions
  std::string str_bc;
  if (pp.query("bc_xlo", str_bc))
    m_bc_type[0][0] = parseBoundaryType(str_bc);
  if (pp.query("bc_xhi", str_bc))
    m_bc_type[0][1] = parseBoundaryType(str_bc);
  if (pp.query("bc_ylo", str_bc))
    m_bc_type[1][0] = parseBoundaryType(str_bc);
  if (pp.query("bc_yhi", str_bc))
    m_bc_type[1][1] = parseBoundaryType(str_bc);
  if (pp.query("bc_zlo", str_bc))
    m_bc_type[2][0] = parseBoundaryType(str_bc);
  if (pp.query("bc_zhi", str_bc))
    m_bc_type[2][1] = parseBoundaryType(str_bc);
  // Periodicity is a property of the geometry: a face type must agree with geometry.is_periodic
  for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
    const bool is_per = geom[0].isPeriodic(idim);
    for (int side = 0; side < 2; ++side) {
      if ((m_bc_type[idim][side] == BoundaryType::Periodic) != is_per) {
        const char *face[3][2] = {{"xlo", "xhi"}, {"ylo", "yhi"}, {"zlo", "zhi"}};
        amrex::Abort(std::string("Tulip: tulip.bc_") + face[idim][side] +
                     (is_per ? " is not periodic, but geometry.is_periodic makes this direction periodic"
                             : " = periodic, but geometry.is_periodic does not make this direction periodic"));
      }
    }
  }

  // Optional [absorbing] sponge layer block parameters
  amrex::ParmParse pp_abs("absorbing");
  pp_abs.query("thickness", m_absorbing_config.thickness);
  pp_abs.query("thickness_x", m_absorbing_config.thickness_dim[0]);
  pp_abs.query("thickness_y", m_absorbing_config.thickness_dim[1]);
  pp_abs.query("thickness_z", m_absorbing_config.thickness_dim[2]);
  pp_abs.query("damping_rate", m_absorbing_config.damping_rate);
  pp_abs.query("nu", m_absorbing_config.damping_rate);
  pp_abs.query("ramp_order", m_absorbing_config.ramp_order);
  bool abs_enable = false;
  if (pp_abs.query("enable", abs_enable) && abs_enable) {
    m_absorbing_config.enabled = true;
  }

  // Register which faces have absorbing boundaries active
  for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
    for (int side = 0; side < 2; ++side) {
      if (m_bc_type[idim][side] == BoundaryType::Absorbing) {
        m_absorbing_config.is_absorbing[idim][side] = true;
        m_absorbing_config.enabled = true;
      }
    }
  }

  // Optional direct face overrides in [absorbing] block
  bool abs_face = false;
  if (pp_abs.query("xlo", abs_face) && abs_face) {
    m_absorbing_config.is_absorbing[0][0] = true;
    m_absorbing_config.enabled = true;
  }
  if (pp_abs.query("xhi", abs_face) && abs_face) {
    m_absorbing_config.is_absorbing[0][1] = true;
    m_absorbing_config.enabled = true;
  }
  if (pp_abs.query("ylo", abs_face) && abs_face) {
    m_absorbing_config.is_absorbing[1][0] = true;
    m_absorbing_config.enabled = true;
  }
  if (pp_abs.query("yhi", abs_face) && abs_face) {
    m_absorbing_config.is_absorbing[1][1] = true;
    m_absorbing_config.enabled = true;
  }
#if (AMREX_SPACEDIM == 3)
  if (pp_abs.query("zlo", abs_face) && abs_face) {
    m_absorbing_config.is_absorbing[2][0] = true;
    m_absorbing_config.enabled = true;
  }
  if (pp_abs.query("zhi", abs_face) && abs_face) {
    m_absorbing_config.is_absorbing[2][1] = true;
    m_absorbing_config.enabled = true;
  }
#endif

  if (m_absorbing_config.enabled) {
    m_has_absorbing_boundary = true;
  }

  // AMR regrid frequency and error buffer size
  amrex::ParmParse pp_amr("amr");
  pp_amr.query("regrid_int", m_regrid_int);
  // AMReX has read amr.n_error_buf (one value, or one per level) when the solver was constructed; TULIP's default is 4 cells
  if (!pp_amr.contains("n_error_buf")) {
    pp_amr.add("n_error_buf", 4);
    for (int lev = 0; lev < static_cast<int>(n_error_buf.size()); ++lev) {
      n_error_buf[lev] = amrex::IntVect(AMREX_D_DECL(4, 4, 4));
    }
  }

  }   // !m_is_shell

  // Check optional gravity input vector
  amrex::Vector<Real> g_vec(3, 0.0);
  if (pp.queryarr("gravity", g_vec)) {
    m_source_manager.addSource(
        std::make_shared<GravitySource>(Vector3(g_vec[0], g_vec[1], g_vec[2])));
  }

  // Print configured solver parameters
  amrex::Print() << "Tulip Multi-fluid Solver Configuration:\n"
                 << "  CFL: " << m_cfl << "\n"
                 << "  AMR time stepping: "
                 << (m_subcycling ? "subcycled (Berger-Colella, flux registers)" : "synchronous (common step, face-flux averaging)")
                 << "\n"
                 << (m_level_schedule.empty() ? std::string()
                         : [&] {
                             std::string s = "  AMR level schedule (tulip.level_schedule): ";
                             for (const auto &e : m_level_schedule)
                               s += "finest level " + std::to_string(e.second) + " from t = " + std::to_string(e.first) + "; ";
                             return s + "(amr.max_level = " + std::to_string(max_level) + ")\n";
                           }())
                 << (m_subcycling && m_radiation_interval > 0.0
                         ? "  Radiation: transport solved at most every " + std::to_string(m_radiation_interval) + " t0 (tulip.radiation_interval), at level 0; finer levels and the steps in between reuse the incident fluxes\n"
                         : "")
                 << (m_subcycling && m_radiation_once
                         ? "  Radiation: transport solved at the stiff half steps of level 0 only (tulip.radiation_once_per_step); finer levels reuse the incident fluxes\n"
                         : "")
                 << "  CVODE: rtol = " << cvode_rtol << ", atol = " << cvode_atol_frac
                 << " x (cell total of the component's group), max steps = " << cvode_max_steps
                 << (ode_optimise ? ", explicit Heun-Euler pre-step on (tulip.ode_optimise)" : "") << "\n"
                 << "  Output: "
                 << (!m_write_plotfiles ? std::string("none (tulip.write_plotfiles = 0)") :
                     (m_plot_int > 0) ? ("every " + std::to_string(m_plot_int) + " steps")
                                      : ((m_plot_dt > 0.0) ? ("every " + std::to_string(m_plot_dt) + " time units")
                                                           : std::string("every stop_time / 100 time units")))
                 << "\n"
                 << "  Energy correction: "
                 << (m_energy_correction == EnergyCorrection::All
                         ? "all"
                         : (m_energy_correction == EnergyCorrection::Shocks ? "shocks" : "off"))
                 << (m_glm_energy_in_field ? ", GLM field-energy change kept in the field (tulip.glm_energy = field)" : "")
                 << (m_glm_energy_conserved ? ", cleaning energy psi^2/(2 c_h^2) in the total energy (tulip.glm_energy = conserved)" : "")
                 << "\n"
                 << "  Gyro coupling: " << (m_gyro_coupling ? "ON" : "OFF")
                 << ", ion inertial length d_i/L0 = " << m_ion_inertial_length
                 << ((m_ion_inertial_length > 0.0) ? "" : " (<= 0: ideal limit Omega*dt -> infinity)") << "\n"
                 << "  Divergence cleaning: Dedner GLM whenever the field is evolved (c_h = largest signal speed, "
                 << "damping alpha = " << m_glm_alpha << ")\n";
  // (with the defaults on, the start-up summary of the constructor reports where they act; here only that they were turned off)
  if (!m_pressure_split_requested) {
    amrex::Print() << "  Pressure split: OFF (tulip.pressure_split = 0): every species feels its own pressure and source forces in the "
                      "fluid step (splitting error ~ nu dt / 2 between collisionally coupled species)\n";
  }
  if (!m_coupled_dissipation_requested) {
    amrex::Print() << "  Coupled dissipation: OFF (tulip.coupled_dissipation = 0): each species has its own HLL dissipation\n";
  }
  if (g_boundary_slopes) {
    amrex::Print() << "  Boundary slopes: ON (tulip.boundary_slopes): one-sided slopes and mirrored / copied face states at reflective "
                      "and zero-gradient domain boundaries\n";
  }
  if (m_only_rank0_io) {
    amrex::Print() << "  Plotfile I/O: ONLY RANK 0 (cluster disk-hammering protection: ENABLED)\n";
  } else {
    amrex::Print() << "  Plotfile I/O: DISTRIBUTED (VisMF concurrent writers: " << m_plot_nfiles << ")\n";
  }
  if (m_has_absorbing_boundary) {
    amrex::Print() << "  Absorbing layer: ENABLED (thickness="
                   << m_absorbing_config.thickness
                   << ", damping_rate=" << m_absorbing_config.damping_rate
                   << ", ramp_order=" << m_absorbing_config.ramp_order << ")\n";
  }
}

} // namespace Tulip
