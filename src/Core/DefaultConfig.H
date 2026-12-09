#ifndef TULIP_DEFAULT_CONFIG_H
#define TULIP_DEFAULT_CONFIG_H

#pragma once

/**
 * @file DefaultConfig.H
 * @brief Compile-time configuration used when the problem directory has no Config.H.
 *
 * There is nothing to configure at compile time apart from macros that must precede the core headers (TULIP_POSITIVITY_FLOOR,
 * TULIP_NEGLIGIBLE_FRACTION_LO and TULIP_NEGLIGIBLE_FRACTION_HI, src/Core/Floors.H). A problem that needs such a macro provides a Config.H (included via
 * __has_include(<Config.H>)); otherwise this file is used.
 *
 * What is NOT configured here (it used to be): the capability switches ENABLE_COLLISIONAL_COUPLING, ENABLE_PHOTOIONIZATION,
 * ENABLE_RADIATIVE_COOLING, ENABLE_CHEMICAL_REACTIONS, HAS_OBSTACLE, HAS_BODY_FORCE, HAS_ABSORBING_BOUNDARY and
 * ENABLE_BACKGROUND_FIELD. They are fields of PhysicsConfig (ProblemInterface.H), set in ProblemSetupPhysics (physics.cpp):
 *
 *     config.enable_photoionization = true;
 *     config.has_obstacle = true;
 *
 * The electron model (config.electron_model, config.gamma_e) is fixed there too: it is not a deck key. A Config.H that still
 * defines one of the old constants stops the build with a message (make/Tulip.mak).
 */

#endif // TULIP_DEFAULT_CONFIG_H
