#ifndef TULIP_REACTION_SOURCES_H
#define TULIP_REACTION_SOURCES_H

#pragma once

/**
 * @file ReactionSources.H
 * @brief Ready-made stiff interaction sources between an ion and a neutral species with simple rate laws.
 *
 * Both are examples of the reaction machinery (ReactionTransfer.H): they transfer mass, momentum and energy
 * conservatively and are integrated by CVODE. They are provided for problems that need the textbook processes without
 * defining a network; a problem with its own rate laws uses MultiFluidReactionEngine (ProblemSetupReactions /
 * ProblemReactionRate). The rate constants are in code units (volume / time, or 1 / time) and are constructor arguments;
 * the species are selected by name and must have equal masses (ion = neutral minus an electron).
 *
 *   ChargeExchangeSource  X+ + X -> X + X+   resonant charge exchange. At the rate  M = n_n sigma_cx v_rel rho_i  a mass M of
 *                         ions turns into neutrals carrying the ion velocity and specific energy, while the same mass of
 *                         neutrals turns into ions with the neutral velocity and specific energy. The net effect is a
 *                         momentum and thermal energy exchange between the fluids with no net mass transfer;
 *                         v_rel = sqrt(|u_n - u_i|^2 + 8/pi (T_i/m + T_n/m)).
 *   RecombinationSource   X+ + e- -> X     rate  d rho_neu /dt = k_rec n_e rho_ion
 * Electron number changes (and the energy that destroyed electrons carry) are handled by ElectronBookkeeping.
 */

#include "src/Physics/Sources/SourceTerm.H"
#include "src/Physics/Sources/ReactionTransfer.H"
#include "src/Core/ProblemInterface.H"

#include <cmath>
#include <string>

namespace Tulip {

namespace detail {

/// Moves the mass density rate `dm` from species `from` to species `to`, carrying the specific momentum and the specific
/// (kinetic + thermal) energy of `from`. With electron_model = equal_e_i_temp the electrons of the moved particles stay behind
/// (their thermal energy is added to `pool`) and the receiving fluid gets its own electrons at the heavy-particle temperature
/// (taken from `pool`), see parcelEnergy; `pool` is the energy rate to the common thermal pool (ElectronLoss channel).
inline void transferMass(Real* dydt, const StateVectorView& state, const SpeciesRegistry& registry,
                         int from, int to, Real dm, Real& pool) {
    const int ns = registry.numSpecies();
    const SpeciesConservedState c = state.getSpeciesConserved(from);
    SourceTerm::addRate(dydt, EquationTarget{TargetType::SpeciesMass, from}, ns, -dm);
    SourceTerm::addRate(dydt, EquationTarget{TargetType::SpeciesMass, to}, ns, +dm);
    if (!(c.rho > 0.0)) return;
    const Real inv = 1.0 / c.rho;
    const Real e_matter = c.energy;
    const Real mom[3] = {c.mx * inv * dm, c.my * inv * dm, c.mz * inv * dm};
    const TargetType mt[3] = {TargetType::SpeciesMomentumX, TargetType::SpeciesMomentumY, TargetType::SpeciesMomentumZ};
    for (int d = 0; d < 3; ++d) {
        SourceTerm::addRate(dydt, EquationTarget{mt[d], from}, ns, -mom[d]);
        SourceTerm::addRate(dydt, EquationTarget{mt[d], to}, ns, +mom[d]);
    }
    const Real de = e_matter * inv * dm;
    const ParcelEnergy pe = parcelEnergy(state, registry, from, dm);
    SourceTerm::addRate(dydt, EquationTarget{TargetType::SpeciesEnergy, from}, ns, -de);
    SourceTerm::addRate(dydt, EquationTarget{TargetType::SpeciesEnergy, to}, ns, productEnergy(registry, to, 1.0, pe.moved, pe.heavy));
    pool += pe.electrons - (registry.getSpecies(to).thermal_particles - 1.0) * pe.heavy;
}

} // namespace detail

/// Base of the two sources: ion and neutral species selected by name
class IonNeutralSource : public SourceTerm {
public:
    IonNeutralSource(std::string ion_name, std::string neu_name)
        : m_ion_name(std::move(ion_name)), m_neu_name(std::move(neu_name)) {}
    bool isStiff() const override { return true; }

protected:
    /// Resolves the species; returns false if one of them is not registered
    bool resolve(const SpeciesRegistry& registry, int& i_ion, int& i_neu) const {
        i_ion = registry.findSpeciesIndex(m_ion_name);
        i_neu = registry.findSpeciesIndex(m_neu_name);
        return i_ion >= 0 && i_neu >= 0;
    }
    std::string m_ion_name, m_neu_name;
};

class ChargeExchangeSource : public IonNeutralSource {
public:
    /// @param sigma_cx cross section times the code-unit conversion (area), in code units
    /// @param params   problem parameters (only the energy-routing mode of the equal_e_i_temp energy pool is read)
    explicit ChargeExchangeSource(Real sigma_cx, std::string ion_name = "H+", std::string neu_name = "H",
                                  ProblemParams params = ProblemParams())
        : IonNeutralSource(std::move(ion_name), std::move(neu_name)), m_sigma_cx(sigma_cx), m_params(std::move(params)) {}
    std::string name() const override { return "ChargeExchangeSource"; }

    bool isActive(const SpeciesRegistry& registry, const Real* y) const override {
        int i_ion, i_neu;
        if (!resolve(registry, i_ion, i_neu)) return false;
        const StateVectorView state(y, registry.numSpecies());
        return state.getSpeciesConserved(i_ion).rho > 0.0 && state.getSpeciesConserved(i_neu).rho > 0.0;
    }

    void computeRHS(const SpeciesRegistry& registry, const Real* y, Real* dydt, Real time) const override {
        amrex::ignore_unused(time);
        int i_ion, i_neu;
        if (!resolve(registry, i_ion, i_neu)) return;
        const StateVectorView state(y, registry.numSpecies());
        const SpeciesPrimitiveState pi = state.getSpeciesPrimitive(i_ion, registry);
        const SpeciesPrimitiveState pn = state.getSpeciesPrimitive(i_neu, registry);
        if (!(pi.rho > 0.0) || !(pn.rho > 0.0)) return;
        const Real m_i = registry.getSpecies(i_ion).mass, m_n = registry.getSpecies(i_neu).mass;
        const Real du2 = (pn.vx - pi.vx) * (pn.vx - pi.vx) + (pn.vy - pi.vy) * (pn.vy - pi.vy) + (pn.vz - pi.vz) * (pn.vz - pi.vz);
        // mean relative speed of the two thermal distributions plus the drift (k_B T / m, T the temperature of the fluid)
        const Real T_i = state.getSpeciesTemperature(i_ion, registry), T_n = state.getSpeciesTemperature(i_neu, registry);
        const Real v_rel = std::sqrt(du2 + (8.0 / M_PI) * (T_i / m_i + T_n / m_n));
        const Real n_n = pn.rho / m_n;
        const Real dm = n_n * m_sigma_cx * v_rel * pi.rho; // mass density rate of ions that exchange their identity
        Real pool = 0.0;
        detail::transferMass(dydt, state, registry, i_ion, i_neu, dm, pool);
        detail::transferMass(dydt, state, registry, i_neu, i_ion, dm * (m_n / m_i), pool); // same number of particles swapped
        if (pool != 0.0) routeEnergy(dydt, EnergyChannel::ElectronLoss, makeElectronCellState(state, registry), m_params, pool);
    }

private:
    Real m_sigma_cx;
    ProblemParams m_params;
};

class RecombinationSource : public IonNeutralSource {
public:
    /// @param k_rec recombination coefficient [volume / time], code units: d n_neutral / dt = k_rec n_e n_ion
    explicit RecombinationSource(Real k_rec, std::string ion_name = "H+", std::string neu_name = "H",
                                 ProblemParams params = ProblemParams())
        : IonNeutralSource(std::move(ion_name), std::move(neu_name)), m_k_rec(k_rec), m_params(std::move(params)) {}
    std::string name() const override { return "RecombinationSource"; }

    bool isActive(const SpeciesRegistry& registry, const Real* y) const override {
        int i_ion, i_neu;
        if (!resolve(registry, i_ion, i_neu)) return false;
        return StateVectorView(y, registry.numSpecies()).getSpeciesConserved(i_ion).rho > 0.0;
    }

    void computeRHS(const SpeciesRegistry& registry, const Real* y, Real* dydt, Real time) const override {
        amrex::ignore_unused(time);
        int i_ion, i_neu;
        if (!resolve(registry, i_ion, i_neu)) return;
        const StateVectorView state(y, registry.numSpecies());
        const SpeciesConservedState ion = state.getSpeciesConserved(i_ion);
        if (!(ion.rho > 0.0)) return;
        const Real n_i = ion.rho / registry.getSpecies(i_ion).mass;
        const Real n_e = state.getElectronDensity(registry);
        Real pool = 0.0;
        detail::transferMass(dydt, state, registry, i_ion, i_neu, m_k_rec * n_e * n_i * registry.getSpecies(i_ion).mass, pool);
        if (pool != 0.0) routeEnergy(dydt, EnergyChannel::ElectronLoss, makeElectronCellState(state, registry), m_params, pool);
    }

private:
    Real m_k_rec;
    ProblemParams m_params;
};

} // namespace Tulip

#endif // TULIP_REACTION_SOURCES_H
