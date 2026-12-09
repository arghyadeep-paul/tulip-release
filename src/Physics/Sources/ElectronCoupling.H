#ifndef TULIP_ELECTRON_COUPLING_H
#define TULIP_ELECTRON_COUPLING_H

#pragma once

/**
 * @file ElectronCoupling.H
 * @brief Data types of the generic electron <-> species energy coupling (electron_model = evolved).
 *
 * Every stiff source that exchanges energy with the electrons does so through the same three pieces:
 *
 *  1. `ElectronCellState`  - the thermodynamic state of the cell as seen by the stiff integration
 *                            (n_e, T_e and, per species, n_s, T_s, p_s, Z_s, m_s). It is passed to the problem hooks
 *                            declared in ProblemInterface.H.
 *  2. `EnergyRouting`      - the recipients (electrons and/or species) of an energy rate of a given
 *                            `EnergyChannel`, as non-negative weights. A problem overrides the built-in default of a
 *                            channel with the hook `ProblemEnergyRouting`.
 *  3. `ElectronBookkeeping`(ElectronBookkeeping.H) - the rule that a destroyed electron takes its mean thermal
 *                            energy with it, applied once to the summed rates of all stiff sources.
 *
 * The two physics hooks (ProblemElectronExchangeRate and ProblemEnergyRouting) are host functions that run inside
 * the cell-local CVODE integration; all quantities are in code units (k_B = 1, so temperatures are p / n).
 */

#include "src/Core/Types.H"
#include "src/Core/SpeciesRegistry.H"
#include "src/Core/EquationTarget.H"

namespace Tulip {

/// Energy-rate channels that can be routed to the electrons and/or the species
enum class EnergyChannel {
    PhotoHeating,     ///< thermalized photoelectron energy (PhotoionizationEngine)
    RadiativeCooling, ///< optically thin radiative losses (OpticallyThinCoolingEngine); the rate is negative
    ReactionHeat,     ///< heat released/absorbed by chemical reactions (reaction engines)
    ElectronLoss      ///< thermal energy carried by electrons that are destroyed (recombination, attachment, ...)
};

/// Built-in recipient rule of every energy channel (deck key tulip.energy_routing, PhysicsConfig::energy_routing)
enum class EnergyRoutingMode {
    Default,      ///< per-channel recipients documented at ProblemEnergyRouting
    HeatCapacity  ///< every channel: all components (electrons if evolved, all species) in proportion to their heat capacity,
                  ///< so that all of them change their temperature by the same amount (common-temperature heating and cooling)
};

/// Key of ProblemParams that carries the EnergyRoutingMode (0 = Default, 1 = HeatCapacity) to the stiff sources
constexpr const char* kEnergyRoutingModeKey = "tulip_energy_routing_mode";

/// Thermodynamic state of a cell inside the stiff integration (host side, code units, k_B = 1)
struct ElectronCellState {
    int num_species{0};                 ///< number of species
    bool electrons_evolved{false};      ///< true if electron_model = evolved (n_e, T_e, p_e are then meaningful)
    bool equal_e_i_temp{false};         ///< true if electron_model = equal_e_i_temp (T_e is the temperature of the charged fluids)
    Real n_e{0.0};                      ///< electron number density n_e = sum_s Z_s n_s
    Real p_e{0.0};                      ///< electron pressure n_e T_e (0 if neither evolved nor equal_e_i_temp)
    Real T_e{0.0};                      ///< electron temperature (evolved: p_e / n_e; equal_e_i_temp: temperature of the charged fluids; else 0)
    Real n_heavy{0.0};                  ///< sum_s n_s over all species
    Real rho[kMaxSpecies]{};            ///< mass density of every species
    Real n[kMaxSpecies]{};              ///< number density n_s = rho_s / m_s
    Real p[kMaxSpecies]{};              ///< pressure of every species
    Real T[kMaxSpecies]{};              ///< temperature p_s / (thermal_particles n_s) (0 for a vacuum species)
    Real dof[kMaxSpecies]{};            ///< thermal particles per heavy particle of species s: 1, or 1 + Z_s for the charged species of equal_e_i_temp
    Real Z[kMaxSpecies]{};              ///< charge state Z_s (0 for neutrals)
    Real m[kMaxSpecies]{};              ///< mass m_s (code units)
    Real gamma[kMaxSpecies]{};          ///< adiabatic index gamma_s of the equation of state of every species
    Real gamma_e{0.0};                  ///< adiabatic index of the electron fluid (0 if not evolved)

    ElectronCellState() { for (int s = 0; s < kMaxSpecies; ++s) dof[s] = 1.0; }
};

/// Recipients of an energy rate: non-negative weights, normalized by the engine (they need not sum to one)
struct EnergyRouting {
    Real w_e{0.0};                      ///< weight of the electrons (ignored if the electrons are not evolved)
    Real w[kMaxSpecies]{};              ///< weight of every species
};

/// Builds the ElectronCellState of a cell from its ODE state vector y (makeElectronCellState without the cache)
inline ElectronCellState computeElectronCellState(const StateVectorView& state, const SpeciesRegistry& registry) {
    ElectronCellState c;
    const int ns = registry.numSpecies();
    c.num_species = ns;
    c.electrons_evolved = registry.electronsEvolved();
    c.equal_e_i_temp = registry.electronsEqualTemperature();
    for (int s = 0; s < ns; ++s) if (registry.getSpecies(s).thermal_particles != 1.0) c.equal_e_i_temp = true;   // electrons carried by a fluid
    Real p_charged = 0.0, dn_charged = 0.0;   // equal_e_i_temp: pressure and thermal particles of the charged fluids
    for (int s = 0; s < ns; ++s) {
        const auto& sp = registry.getSpecies(s);
        const SpeciesPrimitiveState pr = state.getSpeciesPrimitive(s, registry);
        c.rho[s] = pr.rho;
        c.n[s] = pr.rho / sp.mass;
        c.p[s] = pr.pressure;
        c.dof[s] = sp.thermal_particles;
        c.T[s] = (pr.rho > 0.0) ? pr.pressure * sp.mass / (sp.thermal_particles * pr.rho) : Real(0.0);
        if (sp.is_charged && pr.rho > 0.0) { p_charged += pr.pressure; dn_charged += sp.thermal_particles * c.n[s]; }
        c.Z[s] = (sp.is_charged ? sp.charge_state : Real(0.0));
        c.m[s] = sp.mass;
        c.gamma[s] = sp.eos->gamma();
        c.n_heavy += c.n[s];
    }
    c.n_e = state.getElectronDensity(registry);
    if (c.electrons_evolved) {
        c.gamma_e = registry.gammaElectron();
        c.p_e = state.getElectronPressure(registry);
        c.T_e = (c.n_e > 0.0) ? c.p_e / c.n_e : Real(0.0);
    } else if (c.equal_e_i_temp && dn_charged > 0.0) {
        c.T_e = p_charged / dn_charged;           // the electrons are at the temperature of the charged fluids
        c.p_e = c.n_e * c.T_e;
    }
    return c;
}

/// ElectronCellState of one stiff right-hand-side evaluation, shared by all its sources (see PrimitiveCache)
struct ElectronCellCache {
    const Real* y{nullptr};     ///< state vector of the active evaluation (null: no cache active)
    int num_species{0};         ///< number of species of that state vector
    bool have{false};           ///< cell state already computed
    ElectronCellState cell;     ///< cell state (valid if have)
};

/// The electron cell-state cache of the calling thread (StiffEvaluationCache activates and deactivates it)
inline ElectronCellCache& threadElectronCellCache() {
    static thread_local ElectronCellCache cache;
    return cache;
}

/// Builds the ElectronCellState of a cell from its ODE state vector y (electron slot = thermal energy e_e). Inside a
/// stiff evaluation of y (StiffEvaluationCache) it is computed once and the same value is returned to every source.
inline ElectronCellState makeElectronCellState(const StateVectorView& state, const SpeciesRegistry& registry) {
    ElectronCellCache& cache = threadElectronCellCache();
    if (cache.y != nullptr && cache.y == state.data() && cache.num_species == state.numSpecies()) {
        if (!cache.have) {
            cache.cell = computeElectronCellState(state, registry);
            cache.have = true;
        }
        return cache.cell;
    }
    return computeElectronCellState(state, registry);
}

/**
 * @brief Scope of one stiff right-hand-side evaluation of the state vector y: while it exists, the primitive states of
 * the species (StateVectorView::getSpeciesPrimitive, and through it the temperatures) and the ElectronCellState
 * (makeElectronCellState) of y are computed at most once and shared by all sources. The values are bit-identical to the
 * uncached ones. The caller guarantees that y and the species registry do not change while the scope exists. A scope
 * opened inside another one takes over the caches; the outer evaluation then recomputes on demand (the same values).
 */
class StiffEvaluationCache {
public:
    StiffEvaluationCache(const Real* y, int num_species) {
        const PrimitiveCache& pc = threadPrimitiveCache();
        m_outer_y = pc.y;
        m_outer_ns = pc.num_species;
        activate(y, num_species);
    }
    ~StiffEvaluationCache() { activate(m_outer_y, m_outer_ns); }
    StiffEvaluationCache(const StiffEvaluationCache&) = delete;
    StiffEvaluationCache& operator=(const StiffEvaluationCache&) = delete;

private:
    /// Makes y the cached state vector (nullptr: no cache) with empty caches
    static void activate(const Real* y, int num_species) {
        PrimitiveCache& pc = threadPrimitiveCache();
        ElectronCellCache& ec = threadElectronCellCache();
        pc.y = y;
        pc.num_species = num_species;
        for (int s = 0; s < kMaxSpecies; ++s) pc.have[s] = false;
        ec.y = y;
        ec.num_species = num_species;
        ec.have = false;
    }
    const Real* m_outer_y{nullptr};   ///< evaluation active when the scope opened (restored with empty caches)
    int m_outer_ns{0};
};

} // namespace Tulip

#endif // TULIP_ELECTRON_COUPLING_H
