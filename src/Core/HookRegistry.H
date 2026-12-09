#ifndef TULIP_HOOK_REGISTRY_H
#define TULIP_HOOK_REGISTRY_H

#pragma once

/**
 * @file HookRegistry.H
 * @brief Which problem hooks the problem implemented, and which are still the weak defaults of DefaultProblemHooks.cpp.
 *
 * The hooks of ProblemInterface.H are weak symbols: a problem that does not define one gets the default of the core. Every
 * default records that it ran (noteDefaultHook). At start-up checkProblemHooks (HookCheck.cpp) calls the hooks that the
 * enabled features need once with plausible arguments; a hook whose default ran was not implemented by the problem, and a
 * feature that is switched on without its hook stops the run with the signature to implement.
 *
 * A hook that the problem defines with a different signature is not found by the linker as the hook: the build stops first
 * (Tulip.mak compiles the files of the problem directory with -Werror=missing-prototypes / -Werror=missing-declarations).
 */

namespace Tulip {

enum class Hook : int {
    InitCell,
    UserBoundary,
    Obstacle,
    BodyForce,
    BackgroundField,
    AbsorbingTarget,
    TagCell,
    CollisionRate,
    RadiativeCooling,
    SetupReactions,
    ReactionRate,
    SetupPhotoionization,
    PhotoelectronOutcome,
    PhotoInflowFlux,
    ElectronExchangeRate,
    EnergyRouting,
    InitElectronTemperature,
    UserBoundaryElectronTemperature,
    DeclareParameters,
    SetupSources,
    SetupSpecies,
    CodeUnits,
    Count
};

struct HookInfo {
    const char* name;       ///< name of the function
    const char* signature;  ///< declaration to implement, as in ProblemInterface.H
    const char* default_behaviour;  ///< what the weak default does
};

/// Name, signature and default behaviour of a hook
const HookInfo& hookInfo(Hook h);

/// Called by the weak default of a hook when it runs (host)
void noteDefaultHook(Hook h);

/// True if the weak default of the hook has run so far
bool defaultHookCalled(Hook h);

} // namespace Tulip

#endif // TULIP_HOOK_REGISTRY_H
