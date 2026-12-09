// Compile-time options of the problem. This file is OPTIONAL: delete it if you need none.
//
// The physics of a problem (which engines are on, the electron model, obstacle, body force, ...) is NOT set here: it is set in
// ProblemSetupPhysics (physics.cpp), e.g.
//     config.enable_photoionization = true;
//     config.has_obstacle = true;
//     config.electron_model = ElectronModel::Evolved;
//
// What belongs here are macros that must be known before any core header is read. There are three (src/Core/Floors.H); uncomment a
// line to change a value (keep these lines the first ones that are not comments):
//
// The positivity floor of density and pressures (default 1e-12):
// #define TULIP_POSITIVITY_FLOOR 1.0e-14
//
// The mass fractions below which a species of the stiff step is negligible, fully (LO, default 1e-21) or not at all (HI, default
// 1e-19); LO = 0 switches this off:
// #define TULIP_NEGLIGIBLE_FRACTION_LO 1.0e-25
// #define TULIP_NEGLIGIBLE_FRACTION_HI 1.0e-23
//
// The limits MAX_SPECIES and MAX_PHOTO_CHANNELS are options of the GNUmakefile, not of this file.
