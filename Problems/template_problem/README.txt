Tulip Problem Template
======================

This directory is the reference archetype for a new problem. It builds and runs as it is (a two-fluid H+/H box).

Directory layout
----------------

    Problems/my_problem/
    |-- GNUmakefile    # standard: TULIP_ROOT, DIM, MPI/GPU options, include of make/Tulip.mak       (required)
    |-- physics.cpp    # species, which features are on, deck parameters, physics hooks              (required)
    |-- icbc.cpp       # initial and boundary conditions, geometry and refinement hooks              (required)
    |-- tulip.params   # the deck: domain, grid, time stepping, [problem] parameters                  (required)
    |-- example.chem   # OPTIONAL: chemistry file (species, reactions, spectrum, cooling, collisions with references)
    |-- Config.H       # OPTIONAL: compile-time macros only (TULIP_POSITIVITY_FLOOR)
    \-- *.cpp, *.H     # OPTIONAL: any further files (engines, networks, helpers) are compiled automatically

The physics of the problem is not set in Config.H: the features (collisions, photoionization, cooling, reactions, obstacle, body
force, absorbing layer, background field), the electron model and the engines of your own are switched on in ProblemSetupPhysics
(physics.cpp). A feature that is on needs its hook(s); the run stops at start-up, with the signature to write, if one is missing.

Creating a problem
------------------

    cp -r Problems/template_problem Problems/my_problem
    cd Problems/my_problem

1. Register the species and switch on the features in physics.cpp (ProblemSetupPhysics).
2. Declare the keys of the [problem] section in ProblemDeclareParameters (physics.cpp): an unknown key in the deck is an error.
3. Write the initial state in icbc.cpp (ProblemInitCell) and, if needed, boundaries, obstacle, refinement.
4. Set the grid and the parameters in tulip.params.

The microphysics can also be read from a chemistry file (example.chem, an H+/H network with its references; user guide,
chapter "The TULIP Chemistry File"): "Using the chemistry file" at the top of physics.cpp lists the four steps.

tulip --help-params lists every key; tulip --check tulip.params reads the deck and builds the physics without stepping.

Building and running
--------------------

    make -j8 DIM=2           # GNU make; AMReX and SUNDIALS are found through TULIP_ROOT
    mpirun -n 4 ./tulip tulip.params
