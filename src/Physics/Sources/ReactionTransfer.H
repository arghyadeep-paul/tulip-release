#ifndef TULIP_REACTION_TRANSFER_H
#define TULIP_REACTION_TRANSFER_H

#pragma once

/**
 * @file ReactionTransfer.H
 * @brief Conservative transfer of mass, momentum and energy of one reaction event (see ReactionNetwork.H).
 *
 * References:
 *   Draine (1986), MNRAS 220, 133: momentum and energy transfer of reacting multicomponent flows (centre-of-mass rule).
 *   Pauls, Zank & Williams (1995), J. Geophys. Res. 100, 21595; Meier & Shumlak (2012), Phys. Plasmas 19, 072508:
 *     charge exchange in which each product keeps the momentum and energy of the particles of its reactant (inherit rule).
 */

#include "src/Physics/Sources/ReactionNetwork.H"
#include "src/Physics/Sources/EnergyRouting.H"
#include "src/Physics/Sources/SourceTerm.H"
#include "src/Core/EquationTarget.H"

namespace Tulip {

/**
 * @brief Adds the rates of reaction `rxn` proceeding with `rate` events per volume and time to `dydt`.
 *
 * Conserves mass (for a balanced reaction), momentum and energy as described in the header of ReactionNetwork.H. A product in
 * rxn.inherit receives the momentum and energy of the consumed particles of its reactant (as transferMass of ReactionSources.H);
 * the other products share those of the other reactants in proportion to their produced mass. Without inherit the operations
 * are those of the centre-of-mass rule alone, bit for bit. A reactant of zero density contributes its mass change but no
 * momentum or energy (it has none to give).
 */
inline void applyReaction(Real* dydt, const StateVectorView& state, const SpeciesRegistry& registry,
                          const Reaction& rxn, Real rate, const ElectronCellState& cell, const ProblemParams& params) {
    if (rate == 0.0) return;
    const int ns = registry.numSpecies();
    // the product made of the particles of reactant s (rxn.inherit), or -1; whether product p is made of one reactant
    auto heirOf = [&rxn](int s) {
        for (const auto& [a, b] : rxn.inherit) { if (a == s) return b; }
        return -1;
    };
    auto isHeir = [&rxn](int p) {
        for (const auto& ab : rxn.inherit) { if (ab.second == p) return true; }
        return false;
    };
    Real P[3] = {0.0, 0.0, 0.0};
    Real E = 0.0;        // energy moved to the products (kinetic + thermal of the heavy particles)
    Real H = 0.0;        // thermal energy of the heavy particles (equal_e_i_temp: complement for new electrons)
    Real E_el = 0.0;     // thermal energy of the electrons of the reactants (equal_e_i_temp: to the common pool)
    Real pool_heirs = 0.0; // the same pool terms of the inherited parcels
    Real m_prod = 0.0;   // produced mass per event of the products that share by the centre-of-mass rule
    for (const auto& [s, nu] : rxn.products) {
        if (!isHeir(s)) m_prod += nu * registry.getSpecies(s).mass;
    }

    for (const auto& [s, nu] : rxn.reactants) {
        const Real dm = nu * registry.getSpecies(s).mass * rate; // consumed mass density rate
        SourceTerm::addRate(dydt, EquationTarget{TargetType::SpeciesMass, s}, ns, -dm);
        const SpeciesConservedState c = state.getSpeciesConserved(s);
        if (!(c.rho > 0.0)) continue;
        const Real inv = 1.0 / c.rho;
        const Real e_matter = c.energy;
        const Real mom[3] = {c.mx * inv * dm, c.my * inv * dm, c.mz * inv * dm};
        const TargetType mt[3] = {TargetType::SpeciesMomentumX, TargetType::SpeciesMomentumY, TargetType::SpeciesMomentumZ};
        const int heir = heirOf(s);
        for (int d = 0; d < 3; ++d) {
            SourceTerm::addRate(dydt, EquationTarget{mt[d], s}, ns, -mom[d]);
            if (heir >= 0) SourceTerm::addRate(dydt, EquationTarget{mt[d], heir}, ns, mom[d]);
            else P[d] += mom[d];
        }
        const Real de = e_matter * inv * dm;
        SourceTerm::addRate(dydt, EquationTarget{TargetType::SpeciesEnergy, s}, ns, -de);
        const ParcelEnergy pe = parcelEnergy(state, registry, s, dm);
        if (heir >= 0) {
            // the particles keep their velocity and thermal energy in the product (its mass is added below)
            SourceTerm::addRate(dydt, EquationTarget{TargetType::SpeciesEnergy, heir}, ns,
                                productEnergy(registry, heir, 1.0, pe.moved, pe.heavy));
            pool_heirs += pe.electrons - (registry.getSpecies(heir).thermal_particles - 1.0) * pe.heavy;
            continue;
        }
        E += pe.moved;
        H += pe.heavy;
        E_el += pe.electrons;
    }

    Real pool = E_el;    // energy rate to the common thermal pool (negative: taken from it)
    for (const auto& [s, nu] : rxn.products) {
        const Real dm = nu * registry.getSpecies(s).mass * rate; // produced mass density rate
        SourceTerm::addRate(dydt, EquationTarget{TargetType::SpeciesMass, s}, ns, +dm);
        if (!(m_prod > 0.0) || isHeir(s)) continue;
        const Real share = nu * registry.getSpecies(s).mass / m_prod;
        const TargetType mt[3] = {TargetType::SpeciesMomentumX, TargetType::SpeciesMomentumY, TargetType::SpeciesMomentumZ};
        for (int d = 0; d < 3; ++d) SourceTerm::addRate(dydt, EquationTarget{mt[d], s}, ns, share * P[d]);
        SourceTerm::addRate(dydt, EquationTarget{TargetType::SpeciesEnergy, s}, ns, productEnergy(registry, s, share, E, H));
        pool -= (registry.getSpecies(s).thermal_particles - 1.0) * share * H;
    }
    if (!rxn.inherit.empty()) pool += pool_heirs;
    if (pool != 0.0) routeEnergy(dydt, EnergyChannel::ElectronLoss, cell, params, pool);

    if (rxn.heat != 0.0) {
        // recipients named by the reaction (in proportion to their thermal energy), otherwise those of the channel ReactionHeat
        Real wsum = 0.0;
        for (int s : rxn.heat_to) wsum += amrex::max(cell.p[s], Real(0.0)) / (cell.gamma[s] - 1.0);
        if (!rxn.heat_to.empty() && wsum > 0.0) {
            const Real scale = rate * rxn.heat / wsum;
            for (int s : rxn.heat_to) {
                const Real w = amrex::max(cell.p[s], Real(0.0)) / (cell.gamma[s] - 1.0);
                if (w > 0.0) SourceTerm::addRate(dydt, EquationTarget{TargetType::SpeciesEnergy, s}, ns, w * scale);
            }
        } else {
            routeEnergy(dydt, EnergyChannel::ReactionHeat, cell, params, rate * rxn.heat);
        }
    }
    if (rxn.electron_energy != 0.0) {
        if (registry.electronsEvolved()) {
            SourceTerm::addRate(dydt, EquationTarget{TargetType::ElectronEnergy}, ns, rate * rxn.electron_energy);
        } else if (cell.equal_e_i_temp) {
            // the electrons are carried by the charged fluids (electron_model = equal_e_i_temp, or a fluid of 1 + Z thermal
            // particles): their thermal energy is part of the gas, and the common pool of these electrons (channel ElectronLoss,
            // as the electrons of a converted parcel) gives or takes the energy
            routeEnergy(dydt, EnergyChannel::ElectronLoss, cell, params, rate * rxn.electron_energy);
        }
        // otherwise the model has no electron thermal energy: the energy of an electron-impact process belongs in `heat` or in
        // the cooling (ReactionNetwork.H)
    }
}

} // namespace Tulip

#endif // TULIP_REACTION_TRANSFER_H
