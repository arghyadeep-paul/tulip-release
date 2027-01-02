#ifndef TULIP_ENGINE_TEMPLATE_H
#define TULIP_ENGINE_TEMPLATE_H

/**
 * @file EngineTemplate.H
 * @brief Plug-and-Play template demonstrating how to create any new physics engine in under 5 minutes.
 *
 * HOW TO ADD A NEW ENGINE TO TULIP (src/Physics/Sources/EngineRegistry.H):
 * ----------------------------------------------------------------------
 * Step 1: Write the class (a SourceTerm: computeRHS() for a stiff source, compute() for a non-stiff one) in a .cpp, in
 *         src/Physics/Sources/ (a reusable engine of the core) or in the problem directory (an engine of one problem). Every .cpp
 *         under src/ and in the problem directory is compiled without editing any makefile.
 * Step 2: Register it at the end of that .cpp (the hooks it cannot work without, and the optional ones, are declared with Hook ids):
 *
 *         TULIP_REGISTER_ENGINE(my_engine, "what it does", (Tulip::Hook::CollisionRate), (),
 *                               [](Tulip::EngineContext& ctx) -> std::shared_ptr<Tulip::SourceTerm> {
 *                                   return std::make_shared<MyEngine>(ctx.params);
 *                               })
 *
 * Step 3: In the problem's physics.cpp (ProblemSetupPhysics) switch it on by name:
 *         config.enableEngine("my_engine");
 *
 * If the engine needs data from the problem, declare a hook in ProblemInterface.H with a weak default in DefaultProblemHooks.cpp and
 * an id in HookRegistry.H. The solver needs no edit, and the start-up check stops the run, with the signature to write, if the
 * problem did not implement a hook that the engine declares as required.
 */

#include "src/Physics/Sources/SourceTerm.H"
#include "src/Core/ProblemInterface.H"
#include "src/Core/ProblemParams.H"

namespace Tulip {

/**
 * @class CustomEngineTemplate
 * @brief Blueprint for user-defined or future physics engines.
 */
class CustomEngineTemplate : public SourceTerm {
public:
    explicit CustomEngineTemplate(ProblemParams params = ProblemParams())
        : m_params(std::move(params)) {}

    /// Return true for stiff terms (integrated implicitly via CVODE), false for explicit RK advection
    bool isStiff() const override { return true; }

    /// Return unique engine identifier name for diagnostics and logging
    std::string name() const override { return "CustomEngineTemplate"; }

    /// Optional: screen quiescent cells to bypass CVODE overhead (Tier 1 fast path)
    /// Returning false tells SundialsOdeSolver to skip this cell if physics is dormant
    bool isActive(const SpeciesRegistry& registry, const Real* y) const override {
        amrex::ignore_unused(registry, y);
        return true; // Return true to evaluate across all cells
    }

    /// Evaluates stiff ODE RHS (dydt) for cell state y at the current physical time
    /// Add rates directly via addRate(dydt, EquationTarget{TargetType::..., species_index}, num_sp, rate)
    void computeRHS(
        const SpeciesRegistry& registry,
        const Real* y,
        Real* dydt,
        Real time) const override
    {
        amrex::ignore_unused(time);
        int num_sp = registry.numSpecies();
        // Wrap raw state array y in an accessor view for fluid density, velocity, and pressure
        StateVectorView state(y, num_sp);

        // Example: Add a rate to species 0 energy equation
        // Real my_rate = 1.0;
        // addRate(dydt, EquationTarget{TargetType::SpeciesEnergy, 0}, num_sp, my_rate);
        amrex::ignore_unused(state, dydt);
    }

private:
    ProblemParams m_params;
};

} // namespace Tulip

#endif // TULIP_ENGINE_TEMPLATE_H
