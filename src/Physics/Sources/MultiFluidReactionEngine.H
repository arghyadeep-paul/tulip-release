#ifndef TULIP_MULTI_FLUID_REACTION_ENGINE_H
#define TULIP_MULTI_FLUID_REACTION_ENGINE_H

/**
 * @file MultiFluidReactionEngine.H
 * @brief Stiff chemical / ionization reaction network of the species (integrated cell by cell with CVODE).
 *
 * The problem defines the network in two hooks:
 *   - ProblemSetupReactions(ReactionNetwork&, registry, params): the list of reactions (stoichiometry, heat of reaction,
 *     energy given to the electrons per event);
 *   - ProblemReactionRate(rxn_id, cell, params), or the batched ProblemReactionRates(n, cell, params, rates) that gives all of
 *     them at once (one call per evaluation of the right-hand side): the rate R_r [events / (volume * time)] of reaction r in the cell, as a
 *     function of the state (n_e, T_e, and n_s, T_s of every species).
 * The engine applies applyReaction (ReactionNetwork.H) to every reaction, which conserves mass, momentum and energy exactly
 * and routes the heat through EnergyRouting. The rate can be arbitrarily stiff: CVODE integrates it implicitly, so a fast
 * reaction never restricts the hydrodynamic time step.
 */

#include "src/Physics/Sources/SourceTerm.H"
#include "src/Physics/Sources/ReactionNetwork.H"
#include "src/Physics/Sources/ReactionTransfer.H"
#include "src/Core/ProblemInterface.H"
#include "src/Core/ProblemParams.H"

namespace Tulip {

class MultiFluidReactionEngine : public SourceTerm {
public:
    MultiFluidReactionEngine(std::shared_ptr<ReactionNetwork> network, ProblemParams params = ProblemParams())
        : m_network(std::move(network)), m_params(std::move(params)) {}

    bool isStiff() const override { return true; }
    std::string name() const override { return "MultiFluidReactionEngine"; }

    /// Active where at least one reactant of some reaction has a positive density (reactions without reactants: always)
    bool isActive(const SpeciesRegistry& registry, const Real* y) const override {
        const StateVectorView state(y, registry.numSpecies());
        for (int i = 0; i < m_network->size(); ++i) {
            const Reaction& r = m_network->reaction(i);
            if (r.reactants.empty()) return true;
            bool present = true;
            for (const auto& sn : r.reactants) {
                if (!(state.getSpeciesConserved(sn.first).rho > 0.0)) { present = false; break; }
            }
            if (present) return true;
        }
        return false;
    }

    void computeRHS(const SpeciesRegistry& registry, const Real* y, Real* dydt, Real time) const override {
        amrex::ignore_unused(time);
        const StateVectorView state(y, registry.numSpecies());
        const ElectronCellState cell = makeElectronCellState(state, registry);
        const int n = m_network->size();
        static thread_local std::vector<Real> rates;   // one entry per reaction, reused by every evaluation
        rates.resize(static_cast<size_t>(n));
        ProblemReactionRates(n, cell, m_params, rates.data());
        for (int i = 0; i < n; ++i) {
            applyReaction(dydt, state, registry, m_network->reaction(i), rates[static_cast<size_t>(i)], cell, m_params);
        }
    }

private:
    std::shared_ptr<ReactionNetwork> m_network;
    ProblemParams m_params;
};

} // namespace Tulip

#endif // TULIP_MULTI_FLUID_REACTION_ENGINE_H
