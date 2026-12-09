#ifndef TULIP_ACTIVE_CONFIG_H
#define TULIP_ACTIVE_CONFIG_H

#pragma once

/**
 * @file ActiveConfig.H
 * @brief Selects the compile-time configuration of the build.
 *
 * The problem's own Config.H is used if the problem directory has one; otherwise src/Core/DefaultConfig.H.
 */

#include "src/Core/Types.H"

#if __has_include(<Config.H>)
#include <Config.H>
#elif __has_include("Config.H")
#include "Config.H"
#else
#include "src/Core/DefaultConfig.H"
#endif

#endif // TULIP_ACTIVE_CONFIG_H
