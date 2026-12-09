#ifndef TULIP_ENERGY_ROUTING_H
#define TULIP_ENERGY_ROUTING_H

#pragma once

/**
 * @file EnergyRouting.H
 * @brief Deposits an energy rate on the recipients chosen for its channel (electrons and/or species).
 *
 * `routeEnergy` is the single place where heating and cooling rates of the stiff sources are turned into
 * right-hand-side entries. It guarantees that the energy leaving or entering a source is distributed over the
 * recipients with weights that sum to one, so the total energy bookkeeping of every source is exact by construction.
 * The recipients of a channel are the built-in default of the channel (documented at ProblemEnergyRouting in
 * ProblemInterface.H) unless the problem overrides them with the hook ProblemEnergyRouting.
 */

#include "src/Core/ProblemInterface.H"
#include "src/Physics/Sources/ElectronCoupling.H"
#include "src/Physics/Sources/SourceTerm.H"

namespace Tulip {

/**
 * @brief Built-in recipients of an energy rate (see ProblemEnergyRouting), for any number of charged and neutral species.
 *
 * The rate is shared by the components of the cell: every species s and, with electron_model = evolved, the electron fluid.
 * The sign of the rate selects the weights:
 *   gain  (rate > 0)  heat capacity     C_s = d_s n_s / (gamma_s - 1),        C_e = n_e / (gamma_e - 1)
 *                     every component warms by the same dT = rate / sum C. A gain cannot overdraw anything.
 *   debit (rate < 0)  thermal energy    e_s = p_s / (gamma_s - 1) (p_s >= 0),  e_e = p_e / (gamma_e - 1)
 *                     every component loses the same fraction of its own thermal energy, rate / sum e. A component can be
 *                     driven below zero only together with all others, i.e. only if the debit exceeds the thermal energy of
 *                     the whole cell; a cell without thermal energy pays no debit (routeEnergy skips a rate whose weights are
 *                     all zero).
 * (d_s = 1 + Z_s for the charged fluids of equal_e_i_temp, which hold their electrons; d_s = thermal_particles otherwise.)
 * When all components have the same temperature T, e_s = C_s T and both rules give the same weights: the rule is the
 * single-temperature gas. Where the temperatures differ, a debit keeps their ratios and a gain adds the same dT.
 *
 * Exceptions, electron_model = evolved: PhotoHeating, RadiativeCooling and ElectronLoss are energy of the electrons (thermalized
 * photoelectrons; losses radiated through electron collisions; thermal energy of destroyed electrons, see
 * ElectronBookkeeping.H) and go to the electron fluid alone; the heavy species exchange heat with it through
 * ProblemElectronExchangeRate. ReactionHeat is the energy released to the heavy particles (the electron side of a reaction is
 * Reaction::electron_energy): it is shared by the species only.
 *
 * The rule carries no information on the process that releases the energy: the heat goes to the components in proportion to
 * their heat capacity or thermal energy, not to the particles that took part. That is exact where collisions keep the
 * components at one temperature and an approximation where they do not; a problem that needs process-specific recipients
 * uses ProblemEnergyRouting.
 */
inline void defaultEnergyRouting(EnergyChannel channel, const ElectronCellState& cell, EnergyRouting& r, Real rate) {
    r = EnergyRouting{};
    if (cell.electrons_evolved &&
        (channel == EnergyChannel::PhotoHeating || channel == EnergyChannel::RadiativeCooling ||
         channel == EnergyChannel::ElectronLoss)) {
        r.w_e = 1.0;
        return;
    }
    const bool gain = (rate > 0.0);
    for (int s = 0; s < cell.num_species; ++s) {
        const Real gm1 = cell.gamma[s] - 1.0;
        r.w[s] = gain ? cell.dof[s] * cell.n[s] / gm1 : amrex::max(cell.p[s], Real(0.0)) / gm1;
    }
    // ReactionHeat is the energy released to the heavy particles (Reaction::heat); the electrons have their own term
    // (Reaction::electron_energy), so with evolved electrons they are not a recipient of it
    if (cell.electrons_evolved && channel != EnergyChannel::ReactionHeat) {
        const Real gm1 = cell.gamma_e - 1.0;
        r.w_e = gain ? cell.n_e / gm1 : amrex::max(cell.p_e, Real(0.0)) / gm1;
    }
}

/**
 * @brief Common-temperature recipients (EnergyRoutingMode::HeatCapacity): every component is weighted with its heat
 * capacity per volume, C_s = n_s / (gamma_s - 1) and C_e = n_e / (gamma_e - 1), so that a rate Q changes the temperature of
 * all components by the same dT = Q / sum C (heating and cooling alike). The weights are used for every channel.
 */
inline void heatCapacityEnergyRouting(const ElectronCellState& cell, EnergyRouting& r) {
    r = EnergyRouting{};
    // equal_e_i_temp: the electrons of a charged fluid are counted in its thermal particles (dof = 1 + Z)
    for (int s = 0; s < cell.num_species; ++s) r.w[s] = cell.dof[s] * cell.n[s] / (cell.gamma[s] - 1.0);
    if (cell.electrons_evolved) r.w_e = cell.n_e / (cell.gamma_e - 1.0);
}

/**
 * @brief Adds the energy rate `rate` [energy/(volume*time)] of `channel` to the right-hand side `dydt` of the cell ODE.
 *
 * @param dydt  derivative vector of the cell (species energies and, if evolved, the electron energy e_e)
 * @param rate  positive: energy is added to the recipients; negative: it is removed from them (cooling)
 * The weights are taken from the hook or the default, negative weights are treated as zero, the electron weight is
 * ignored if the electrons are not evolved, and the weights are normalized to sum to one. If no recipient has a
 * positive weight (for example, cooling of a gas without pressure) the rate is not applied.
 */
inline void routeEnergy(Real* dydt, EnergyChannel channel, const ElectronCellState& cell,
                        const ProblemParams& params, Real rate) {
    if (rate == 0.0) return;
    EnergyRouting r;
    // precedence: the problem hook, then the mode chosen with tulip.energy_routing, then the default of the channel
    if (!ProblemEnergyRouting(channel, cell, r, params)) {
        if (params.get(kEnergyRoutingModeKey, 0.0) == 1.0) heatCapacityEnergyRouting(cell, r);
        else defaultEnergyRouting(channel, cell, r, rate);
    }
    const Real we = (cell.electrons_evolved && r.w_e > 0.0) ? r.w_e : Real(0.0);
    Real wsum = we;
    for (int s = 0; s < cell.num_species; ++s) wsum += (r.w[s] > 0.0) ? r.w[s] : Real(0.0);
    if (!(wsum > 0.0)) return;
    const Real scale = rate / wsum;
    if (we > 0.0) SourceTerm::addRate(dydt, EquationTarget{TargetType::ElectronEnergy}, cell.num_species, we * scale);
    for (int s = 0; s < cell.num_species; ++s) {
        if (r.w[s] > 0.0) SourceTerm::addRate(dydt, EquationTarget{TargetType::SpeciesEnergy, s}, cell.num_species, r.w[s] * scale);
    }
}


/**
 * @brief Energy carried by the mass rate `dm` of species `s` when its particles change species (ionization, recombination,
 * charge exchange, reactions), split for the equal_e_i_temp bookkeeping.
 *
 * With electron_model = equal_e_i_temp a charged fluid holds its Z_s electrons in its energy: thermal energy
 * e_th = kinetic-free part of the species energy = d_s * (thermal energy of the heavy particles), d_s = 1 + Z_s. When heavy
 * particles move to another species at the same temperature, the electrons do not move with them: they are destroyed (their
 * thermal energy goes to the common pool) and the product fluid acquires its own electrons at the temperature of the heavy
 * particles (taken from the pool). The three numbers (energy rates, all per unit volume and time):
 *   moved     kinetic energy + thermal energy of the heavy particles (this is what the product fluids receive, in
 *             proportion to their produced mass)
 *   heavy     thermal energy of the heavy particles (a product fluid of d_p thermal particles per heavy particle also
 *             receives (d_p - 1) times its share of it, the thermal energy of its new electrons)
 *   electrons thermal energy of the electrons of the parcel (to the common pool)
 * For species without electrons (d_s = 1, every other electron model) moved is exactly e_matter dm / rho and electrons = 0.
 */
struct ParcelEnergy { Real moved{0.0}; Real heavy{0.0}; Real electrons{0.0}; };

inline ParcelEnergy parcelEnergy(const StateVectorView& state, const SpeciesRegistry& registry, int s, Real dm) {
    ParcelEnergy pe;
    const SpeciesConservedState c = state.getSpeciesConserved(s);
    if (!(c.rho > 0.0)) return pe;
    const Real inv = 1.0 / c.rho;
    const Real e_matter = c.energy;   // kinetic + thermal energy density (the species energies are hydrodynamic)
    const Real d = registry.getSpecies(s).thermal_particles;
    const Real kin = 0.5 * (c.mx * c.mx + c.my * c.my + c.mz * c.mz) * inv;
    const Real th = e_matter - kin;
    pe.moved = (d == 1.0) ? e_matter * inv * dm : (kin + th / d) * inv * dm;
    pe.heavy = (th / d) * inv * dm;
    pe.electrons = th * (1.0 - 1.0 / d) * inv * dm;
    return pe;
}

/// Energy rate to be added to the product species p of a parcel (total moved energy `moved`, heavy thermal energy `heavy`)
/// that receives the fraction `share` of the produced mass: its share of the moved energy plus the thermal energy of its electrons
inline Real productEnergy(const SpeciesRegistry& registry, int p, Real share, Real moved, Real heavy) {
    return share * moved + (registry.getSpecies(p).thermal_particles - 1.0) * share * heavy;
}

} // namespace Tulip

#endif // TULIP_ENERGY_ROUTING_H
