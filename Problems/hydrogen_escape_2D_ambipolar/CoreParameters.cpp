/**
 * @file CoreParameters.cpp
 * @brief Table of the deck keys that the core reads, for `tulip --help-params`, tulip_used.inputs and the check of their values.
 *
 * AmrMultifluidSolver::readParameters (and AMReX for geometry. / amr.) read the keys; the table does not. Any key of the deck that
 * nothing reads is an error, and so is a number outside the range given here (AmrMultifluidSolver::checkInputs,
 * ParamParser::checkCoreValues). The values of text keys are checked where they are read, which also accepts synonyms that the lists
 * here leave out. tests/check_parameter_table.sh compares the key names of this table with the keys that the code reads, so the two
 * cannot drift apart. The defaults here are the defaults of the code (AmrMultifluidSolver.H); a change of a default needs a change here.
 *
 * Deck sections map to ParmParse namespaces as in ParamParser::prepareInputs: [time], [numerics], [mhd], [io] -> tulip.,
 * [mesh] / [amr] -> amr., [geometry] -> geometry., [boundary] -> tulip.bc_, [obstacle] type -> tulip.internal_bc_type,
 * [problem] -> problem., any other section -> its own name.
 */

#include "src/Core/ParameterSet.H"

namespace Tulip {

void registerCoreParameters(ParameterSet& p) {
    const std::vector<std::string> bc = {"zero_gradient", "outflow", "periodic", "reflective", "userdef", "diode",
                                         "open_inflow", "absorbing"};

    p.group("run ([time], [io]; the root names stop_time, max_step and restart, e.g. on the command line, override these)");
    p.declare("tulip.stop_time", 0.5, "simulation time at which the run stops (code time units)").min(0.0);
    p.declareInt("tulip.max_step", 100, "maximum number of coarse steps").min(0);
    p.declareString("tulip.warnings_file", "",
                    "file of the [TULIP WARNING] lines (positivity repairs, PLM fallbacks, explicit relative forces), appended; "
                    "empty: the standard output");
    p.declareString("tulip.restart", "", "plotfile to restart from: a directory, or last / latest / auto for the one with the largest time");
    p.declareBool("tulip.restart_embed", false,
                  "restart onto a larger domain: level 0 of the plotfile becomes the level of the deck with its cell size (a coarser "
                  "level 0 of the deck holds the added domain); the added cells take the state of the nearest cell of the plotfile");

    p.group("numerics ([numerics], [time]: tulip.)");
    p.declare("tulip.cfl", 0.4, "CFL number (0.4 in 2D, 0.3 in 3D if not given)").above(0.0);
    p.declareString("tulip.limiter", "vanleer", "TVD slope limiter of the reconstruction", {"vanleer", "minmod", "mc"});
    p.declareInt("tulip.boundary_slopes", 0, "1: second-order reconstruction at reflective and zero-gradient domain boundaries (one-sided slope of the boundary cell, mirrored / copied face state); 0: the boundary cell is first order").min(0).max(1);
    p.declare("tulip.glm_alpha", 0.1, "damping factor of the Dedner GLM divergence cleaning").min(0.0);
    p.declareString("tulip.energy_correction", "shocks",
                    "conservative correction of the total energy: in every cell (all), at compressive shocks (shocks) or never (off)",
                    {"all", "shocks", "off", "none"});
    p.declare("tulip.energy_correction_eps", 0.05, "shock sensor threshold: compressive velocity change per cell > eps * fast speed").min(0.0);
    p.declareString("tulip.glm_energy", "heat",
                    "field-energy change of the GLM cleaning, -B . grad(psi): returned as heat by the energy correction (heat, the "
                    "standard GLM bookkeeping), kept in the field, outside the correction (field), or stored in the cleaning energy "
                    "psi^2 / (2 c_h^2), part of the total energy, with the flux psi B_n and the damped part as heat (conserved)",
                    {"heat", "field", "conserved"});
    p.declareBool("tulip.gyro_coupling", true, "implicit gyro coupling of the ion species (acts for two or more charged species)");
    p.declareBool("tulip.lorentz_split", false,
                  "Lorentz force of the fluid step on all species by mass, the rest stiff with the collisions; wave speed of the "
                  "field with the total density (weakly ionized gas coupled to its neutrals)");
    p.declareBool("tulip.pressure_split", true,
                  "pressure force of every species by mass in the fluid step (its share of the total), the rest stiff with the "
                  "collisions, so that collisionally coupled species drift apart at the rate their friction allows at any time step "
                  "(user guide, chapter \"Collisionally Coupled Species\"); needs at least two species and the collisions");
    p.declareBool("tulip.dual_energy", false,
                  "dual energy (Bryan et al. 1995, user guide, chapter \"Trace Species and Dual Energy\"): every species also advances its internal "
                  "energy density e (flux e u and the work -p div u); where e = E - rho u^2 / 2 of the total energy is below "
                  "dual_energy_select of E (cold, hypersonic gas, where it is round-off), the pressure comes from the advanced e; "
                  "E is never replaced and stays conserved (Bryan et al. 2014, Sect. 4.1.1). Use with energy_correction = shocks");
    p.declare("tulip.dual_energy_select", 1.0e-3,
              "numerical threshold of the dual energy: e = E - rho u^2 / 2 below this fraction of E is replaced by the advanced "
              "internal energy (Bryan et al. 1995: eta_1)")
        .min(0.0)
        .max(1.0);
    p.declare("tulip.dual_energy_sync", 0.1,
              "numerical threshold of the dual energy: where e = E - rho u^2 / 2 is at least this fraction of E, the advanced "
              "internal energy is replaced by it, so that shock heating reaches it (Bryan et al. 1995: eta_2); equal to "
              "dual_energy_select: a single threshold")
        .min(0.0)
        .max(1.0);
    p.declare("tulip.pressure_split_trace", 1.0e-2,
              "numerical threshold of the pressure split: where a species has less than this fraction of the cell's mass, the "
              "pressure force of its stiff remainder is the smaller in magnitude of the central difference of p_s and of p_s times "
              "the central difference of ln p_s, which keeps the frictional drift of a trace next to cells where it is abundant "
              "bounded (CVODE failed there otherwise); elsewhere the central difference; <= 0: the central difference everywhere "
              "(user guide, chapter \"Collisionally Coupled Species\")")
        .min(-1.0)
        .max(1.0);
    p.declare("tulip.cell_trace", 0.0,
              "numerical threshold of traces of the cell: in a cell where a species (with its trace group) holds less than this "
              "fraction of the cell's mass, it follows the rest of its charge class in that cell (the whole gas where the class "
              "has no abundant member): its velocity, temperature, face fluxes and pressure-split force, conserving mass, momentum "
              "and energy; not for species whose own drift matters (collisionless or magnetised regions) (cellTracePartners, "
              "src/Core/TraceSpecies.H; user guide, chapter \"Trace Species and Dual Energy\"); 0: off")
        .min(0.0)
        .max(1.0);
    p.declareBool("tulip.coupled_dissipation", true,
                  "the composition part of the numerical (HLL) dissipation of the species mass fluxes is taken from the coupled gas "
                  "with upwind mass fractions, weighted by the collisional coupling of each species, chi = (x / (1 + x))^2, x = nu dt / CFL, so "
                  "that coupled species are not interdiffused at the acoustic rate where the limiter flattens a slope "
                  "(user guide, chapter \"Collisionally Coupled Species\"); needs at least two species and the collisions");
    p.declareBool("tulip.ambipolar_sts", false,
                  "with tulip.lorentz_split: the part of the ion-neutral drift that relaxes within a step leaves the induction of the "
                  "fluid step and is integrated as ambipolar diffusion by RKL2 super time stepping (no explicit ambipolar time-step limit)");
    p.declareBool("tulip.subcycling", true, "levels advance with their own time steps (Berger-Colella) instead of one common step");
    p.declareBool("tulip.radiation_once_per_step", false,
                  "subcycling with photoionization: solve the photon transport at the stiff half steps of level 0 only (twice per coarse step) and reuse the incident fluxes on the finer levels, instead of a full transport at every stiff half step of every level");
    p.declare("tulip.radiation_interval", 0.0,
              "subcycling with photoionization: > 0 solves the photon transport at most once per this much simulated time (level 0 only, so it implies radiation_once_per_step) and reuses the incident fluxes in between, also across coarse steps; recomputed after every regrid; 0: off (the transport follows radiation_once_per_step)").min(0.0);
    p.declare("tulip.level_schedule", 0.0,
              "AMR levels switched on in time: pairs t0 L0 t1 L1 ... (even number of values, t0 = 0, times increasing); from time t_i the finest level that is created is L_i (regrids add the new level by interpolation from the coarser one); absent: all levels from the start (amr.max_level)");
    p.declare("tulip.ion_inertial_length", 0.0, "d_i / L0 in code units for the gyro coupling; <= 0 selects the ideal limit");
    p.declareString("tulip.energy_routing", "default",
                    "recipients of heating and cooling: per channel (default) or all components at a common temperature (heat_capacity)",
                    {"default", "heat_capacity"});
    // (the electron model and gamma_e are not deck keys: config.electron_model / config.gamma_e in ProblemSetupPhysics)
    p.declareString("tulip.chemistry_file", "",
                    "chemistry file of the run (species, reactions, spectrum, photoionization, cooling, collisions with their references; "
                    "the user guide, chapter of the chemistry file), relative to the directory where the run starts");
    p.declareString("tulip.chemistry_table", "",
                    "file to which the rate coefficients, cooling coefficients and cross sections of the chemistry file are written at start-up "
                    "(deck: [chemistry] table)");
    p.declare("tulip.gravity", 0.0, "constant gravitational acceleration, three values gx gy gz (adds a GravitySource)");

    p.group("stiff sources ([numerics]: tulip.)");
    p.declare("tulip.cvode_rtol", 1.0e-6, "CVODE relative tolerance").above(0.0);
    p.declare("tulip.cvode_atol_frac", 1.0e-12, "CVODE absolute tolerance as a fraction of the cell total of the component's group").above(0.0);
    p.declareBool("tulip.ode_optimise", true, "before CVODE, advance a cell by one explicit Heun-Euler step if its error estimate is below the CVODE tolerances (the cell skips CVODE); 0: CVODE in every active cell");
    p.declareInt("tulip.cvode_max_steps", 50000, "maximum number of internal steps of one CVODE integration").min(1);
    p.declareBool("tulip.cvode_fast_lu", true, "Newton systems of CVODE solved by TULIP's dense LU (same pivots and operations as SUNDIALS' dense LU); 0: SUNLinSol_Dense");
    p.declareBool("tulip.cvode_reuse_jacobian", true, "a cell starts from the Jacobian of the previous cell of its group (blocking-factor runs along x) if its state is within cvode_reuse_jacobian_gate of that Jacobian's state; 0: CVODE forms a difference-quotient Jacobian in every cell");
    p.declare("tulip.cvode_reuse_jacobian_gate", 0.3, "largest relative change of any state component for the reuse of a Jacobian (densities, energies: own value; momenta: sqrt(2 rho E))").min(0.0);

    p.group("output ([io]: tulip.)");
    p.declare("tulip.plot_dt", 0.0, "plotfile interval in simulation time (default mode: stop_time / 100). Not together with plot_int").above(0.0);
    p.declareInt("tulip.plot_int", 0, "plotfile interval in steps. Not together with plot_dt").min(1);
    p.declareString("tulip.plot_file", "plt", "prefix of the plotfile directories");
    p.declareBool("tulip.plot_primitives_only", true, "write only the primitive variables of each species");
    p.declareBool("tulip.write_plotfiles", true, "0: no plotfile at all, not even at t = 0 and at the end (benchmarks; the run cannot be restarted)");
    p.declareBool("tulip.only_rank0_io", false, "rank 0 writes all files (protects cluster file systems)");
    p.declareInt("tulip.plot_nfiles", 64, "number of concurrent writer ranks in distributed output").min(1);
    p.declareBool("tulip.warnings", false, "print warnings of the floors and fallbacks (implies verbose_floors unless that key is given)");
    p.declareBool("tulip.verbose_floors", false, "print every application of the positivity floor");

    p.group("boundaries ([boundary]: tulip.bc_, [obstacle]: tulip.internal_bc_type)");
    for (const char* face : {"xlo", "xhi", "ylo", "yhi", "zlo", "zhi"}) {
        p.declareString(std::string("tulip.bc_") + face, "zero_gradient",
                        std::string("boundary condition of the ") + face + " face (periodic faces follow geometry.is_periodic)", bc);
    }
    p.declareString("tulip.internal_bc_type", "fixed",
                    "body of a problem with has_obstacle: fixed / dirichlet holds its cells at the state of ProblemObstacle, none / off / disabled removes it");

    p.group("absorbing layer ([absorbing])");
    p.declareBool("absorbing.enable", false, "switch the absorbing layer on (also on by an absorbing face or config.has_absorbing_boundary)");
    p.declare("absorbing.thickness", 3.0, "layer thickness (code length)").min(0.0);
    p.declare("absorbing.thickness_x", 0.0, "thickness in x if > 0 (overrides absorbing.thickness)").min(0.0);
    p.declare("absorbing.thickness_y", 0.0, "thickness in y if > 0").min(0.0);
    p.declare("absorbing.thickness_z", 0.0, "thickness in z if > 0").min(0.0);
    p.declare("absorbing.damping_rate", 5.0, "maximum damping rate (1 / code time); absorbing.nu is the same key").min(0.0);
    p.declare("absorbing.nu", 5.0, "same as absorbing.damping_rate").min(0.0);
    p.declareInt("absorbing.ramp_order", 2, "exponent of the damping ramp").min(1);
    for (const char* face : {"xlo", "xhi", "ylo", "yhi", "zlo", "zhi"}) {
        p.declareBool(std::string("absorbing.") + face, false, std::string("absorbing layer on the ") + face + " face");
    }

    p.group("spherical shell ([shell]: shell.; 3D; src/Numerics/SolverShell.cpp): the region around the body is solved on a cubed-sphere grid. "
            "Needs r_interface (coupled to the Cartesian grid) or alone = 1");
    p.declare("shell.r_interface", 0.0, "the Cartesian grid is solved above this radius; its cells below take the solution of the shell").min(0.0);
    p.declareBool("shell.alone", false, "only the shell is advanced (tests); the Cartesian grid stays at its initial state");
    p.declare("shell.r_min", 0.0, "inner radius: the surface of the body of ProblemObstacle").min(0.0);
    p.declare("shell.r_max", 0.0, "outer radius, at least sqrt(3) Cartesian cells beyond r_interface").min(0.0);
    p.declareInt("shell.nr", 0, "radial cells (at least 4)").min(0);
    p.declareInt("shell.n", 16, "angular cells per side of each of the six panels").min(8);
    p.declare("shell.stretch", 1.0, "ratio of the thickness of a radial cell to the one below").above(0.0);
    p.declareInt("shell.max_grid_a", 16, "largest angular size of a grid (a grid spans all radii)").min(4);
    p.declare("shell.cfl", 0.0, "Courant number of the shell (default: tulip.cfl)").above(0.0);
    p.declareString("shell.inner_bc", "body",
                    "inner boundary: body (state of ProblemObstacle), body_flow (its density and pressure, rho u r^2 of the first cell), or a "
                    "type of tulip.bc_ with the radius as normal",
                    {"body", "body_flow", "zero_gradient", "reflective", "userdef", "diode", "open_inflow"});
    p.declareString("shell.outer_bc", "external", "outer boundary: external (the Cartesian solution; alone = 1: zero_gradient), or a type of tulip.bc_",
                    {"external", "zero_gradient", "reflective", "userdef", "diode", "open_inflow"});
    p.declareBool("shell.well_balanced", true, "hydrostatic reconstruction along the radius: an isothermal atmosphere at rest stays at rest");
    p.declareInt("shell.flux_correction", 1, "what left the shell but did not enter the Cartesian grid is returned to the first Cartesian cells above "
                 "the interface: 1: mass of every species, total momentum and total energy, 2: mass alone, 0: nothing").min(0).max(2);
    p.declareInt("shell.interface_level", 0, "refinement level of the Cartesian cells at the interface (default: amr.max_level)").min(0);
    p.declareInt("shell.monitor_int", 0, "coarse steps between two lines with the mass that passed the interface (0: none)").min(0);

    p.group("mesh ([mesh]: amr.; AMReX reads further amr. keys, see AMReX_AmrMesh)");
    p.declareInt("amr.n_cell", 0, "number of cells of the base grid, one per direction").min(1).required();
    p.declareInt("amr.max_level", 0, "finest level (0: no refinement)").min(0);
    p.declareInt("amr.ref_ratio", 2, "refinement ratio between levels (read only if max_level > 0)").min(2);
    p.declareInt("amr.blocking_factor", 8, "grids are multiples of this size").min(1);
    p.declareInt("amr.max_grid_size", 32, "largest grid size").min(1);
    p.declareInt("amr.regrid_int", 0, "steps between regrids (0 or -1: never regrid)").min(-1);
    p.declareInt("amr.n_error_buf", 4, "cells added around each tagged cell").min(0);

    p.group("geometry ([geometry])");
    p.declare("geometry.prob_lo", 0.0, "lower corner of the domain").required();
    p.declare("geometry.prob_hi", 1.0, "upper corner of the domain").required();
    p.declareInt("geometry.is_periodic", 0, "1 per periodic direction, 0 otherwise (one value per direction)").min(0).max(1);
    p.declareInt("geometry.coord_sys", 0, "must be 0 (Cartesian): the solver has no terms for curvilinear coordinates");
}

} // namespace Tulip
