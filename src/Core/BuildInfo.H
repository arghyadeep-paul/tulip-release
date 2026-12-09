#ifndef TULIP_BUILD_INFO_H
#define TULIP_BUILD_INFO_H

#pragma once

/**
 * @file BuildInfo.H
 * @brief Which core files the problem directory overrides (a copy in the problem directory is compiled instead of the core file).
 *
 * make/tulip_overrides.sh generates tulip_overrides_generated.cpp in a problem directory that overrides core files; the
 * generated function replaces the weak default (empty list) of DefaultProblemHooks.cpp. The start-up log prints the list,
 * because an override changes what the run computes.
 */

#include <string>
#include <vector>

namespace Tulip {

struct OverrideInfo {
    std::string path;     ///< path of the core file relative to the Tulip root, e.g. src/Numerics/AmrMultifluidSolver.cpp
    bool outdated;        ///< the core file has changed since the copy was made (or no record exists)
};

/// Core files overridden by the problem directory (empty if none)
const std::vector<OverrideInfo>& overriddenCoreFiles();

} // namespace Tulip

#endif // TULIP_BUILD_INFO_H
