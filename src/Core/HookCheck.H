#ifndef TULIP_HOOK_CHECK_H
#define TULIP_HOOK_CHECK_H

#pragma once

#include "src/Core/ProblemInterface.H"

namespace Tulip {

/// What checkProblemHooks needs to know about the run besides PhysicsConfig
struct HookContext {
    bool restarting{false};          ///< the run starts from a plotfile (ProblemInitCell is not needed)
    bool userdef_boundary{false};    ///< some face, or a radial boundary of the shell, has the boundary type userdef / open_inflow
    bool shell_body{false};          ///< the shell takes its inner boundary from the body (shell.inner_bc = body / body_flow)
    bool absorbing{false};           ///< the absorbing layer is active
    bool electrons_evolved{false};
    bool equal_e_i_temp{false};
    Real gamma_e{5.0 / 3.0};
    int num_reactions{0};            ///< size of the reaction network (the rate hook is probed with it)
};

/**
 * @brief Start-up check of the problem hooks.
 *
 * Calls every hook that the enabled features need once with plausible arguments; the weak default of a hook that the problem did not
 * implement records that it ran (HookRegistry.H). A feature that is switched on without its hook stops the run, with the signature
 * of every missing hook. The result (which hook comes from the problem, which is a default) is printed as a table.
 * Not needed (and not checked): hooks of features that are off.
 */
void checkProblemHooks(const PhysicsConfig& config, const SpeciesRegistry& registry, const ProblemParams& params,
                       const HookContext& ctx);

} // namespace Tulip

#endif // TULIP_HOOK_CHECK_H
