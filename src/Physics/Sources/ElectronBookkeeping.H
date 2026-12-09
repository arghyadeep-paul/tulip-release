#ifndef TULIP_ELECTRON_BOOKKEEPING_H
#define TULIP_ELECTRON_BOOKKEEPING_H

#pragma once

/**
 * @file ElectronBookkeeping.H
 * @brief The electron-number rule of the stiff integration: the thermal energy of destroyed electrons and its recipients.
 *
 * Every stiff source (photoionization, recombination, charge exchange, reaction networks, ...) acts on the
 * species densities only. The change of the electron number density that results,
 *
 *      d n_e / dt = sum_s (Z_s / m_s) d rho_s / dt ,
 *
 * is a consequence of the species rates and needs no knowledge of the source. This class applies the
 * following rule once to the summed rates of all stiff sources, so that no source has to implement it:
 *
 *   - d n_e / dt < 0 (electrons are destroyed): the destroyed electrons take the mean thermal energy of the electron fluid,
 *         d e_e / dt  -=  |d n_e / dt| e_e / n_e ,
 *     and that energy is deposited on the recipients of the channel `ElectronLoss`, so the thermal energy is conserved.
 *     The default recipients are the electrons themselves: the energy stays in the electron gas and the change of n_e
 *     alone changes no energy. This is the physical partition for recombination: the kinetic energy of the recombining
 *     electrons leaves the gas as radiation, i.e. through the recombination cooling of ProblemRadiativeCooling (taken
 *     from the electrons), and nothing of it is given to the heavy species. A problem that wants the destroyed electrons'
 *     energy elsewhere (e.g. to the products of an attachment reaction) routes the channel with ProblemEnergyRouting;
 *     with tulip.energy_routing = heat_capacity it is shared by all components at a common temperature change.
 *   - d n_e / dt > 0 (electrons are created): nothing is done here. The energy of a created electron is a property of the
 *     process (a photoelectron carries E_0, an electron created by impact ionization is born cold and the ionization
 *     potential is taken from the impactor), so the source itself adds it to the electron energy (rate on
 *     TargetType::ElectronEnergy, or through routeEnergy).
 */

#include "src/Physics/Sources/EnergyRouting.H"

namespace Tulip {

class ElectronBookkeeping {
public:
    explicit ElectronBookkeeping(ProblemParams params) : m_params(std::move(params)) {}

    /// Applies the rule to the summed rates `dydt` of the cell state `y` (electron slot = e_e); no-op without evolved electrons
    void apply(const SpeciesRegistry& registry, const Real* y, Real* dydt) const {
        if (!registry.electronsEvolved()) return;
        const int ns = registry.numSpecies();
        const StateVectorView state(y, ns);
        const Real n_e = state.getElectronDensity(registry);
        const Real e_e = state.getElectronEnergy();
        if (!(n_e > 0.0) || !(e_e > 0.0)) return;

        Real dn_e = 0.0;
        for (int s = 0; s < ns; ++s) {
            const auto& sp = registry.getSpecies(s);
            if (sp.is_charged && sp.charge_state > 0.0) dn_e += (sp.charge_state / sp.mass) * dydt[s * NUM_ODE_VARS + D_INDEX];
        }
        if (!(dn_e < 0.0)) return;

        const Real carried = (-dn_e) * (e_e / n_e); // energy density rate carried away by the destroyed electrons
        SourceTerm::addRate(dydt, EquationTarget{TargetType::ElectronEnergy}, ns, -carried);
        const ElectronCellState cell = makeElectronCellState(state, registry);
        routeEnergy(dydt, EnergyChannel::ElectronLoss, cell, m_params, carried);
    }

private:
    ProblemParams m_params;
};

} // namespace Tulip

#endif // TULIP_ELECTRON_BOOKKEEPING_H
