#ifndef TULIP_ELECTRON_THERMAL_EXCHANGE_SOURCE_H
#define TULIP_ELECTRON_THERMAL_EXCHANGE_SOURCE_H

#pragma once

/**
 * @file ElectronThermalExchangeSource.H
 * @brief Generic stiff thermal exchange between the electrons and every species (electron_model = evolved).
 *
 * The source evaluates, for every species s with a positive density,
 *
 *      Q_es = C_es (T_e - T_s) ,       d e_e / dt = - sum_s Q_es ,       d E_s / dt = + Q_es ,
 *
 * where the coefficient C_es >= 0 [energy / (volume * time * temperature)] is returned by the problem hook
 * ProblemElectronExchangeRate (ProblemInterface.H). The code contains no collision physics: Coulomb (Spitzer)
 * exchange with the ions and elastic exchange with the neutrals are the problem's choice, with ready-to-use
 * implementations in src/Physics/Sources/Templates/ProblemPhysicsTemplates.H.
 *
 * Properties guaranteed by the form of the source, whatever the hook returns (as long as C_es >= 0):
 *   - the exchange conserves energy exactly: the electron loss equals the sum of the species gains;
 *   - heat flows from the hot to the cold component, so T_e and T_s relax monotonically to each other;
 *   - the exchange is cell-local and stiff: it is integrated implicitly by CVODE (BDF), so the timescale of
 *     the exchange never restricts the time step of the simulation.
 * The thermal energy of the electrons enters the stiff integration as e_e = p_e / (gamma_e - 1); SundialsOdeSolver
 * converts between e_e and the advected entropy density S_e at the entry and exit of every cell.
 *
 * References:
 *   Braginskii (1965), Rev. Plasma Phys. 1, 205; Schunk & Nagy (2009), Ionospheres, 2nd ed., Cambridge, Ch. 4: electron-species
 *     energy exchange Q_es = C_es (T_e - T_s).
 *   Richardson (2019), NRL Plasma Formulary, Naval Research Laboratory: Coulomb equilibration rates (templates).
 */

#include "src/Physics/Sources/SourceTerm.H"
#include "src/Physics/Sources/ElectronCoupling.H"
#include "src/Core/ProblemInterface.H"

namespace Tulip {

class ElectronThermalExchangeSource : public SourceTerm {
public:
    explicit ElectronThermalExchangeSource(ProblemParams params = ProblemParams())
        : m_params(std::move(params)) {}

    bool isStiff() const override { return true; }
    std::string name() const override { return "ElectronThermalExchangeSource"; }

    /// Active where electrons exist: n_e > 0 (exact test)
    bool isActive(const SpeciesRegistry& registry, const Real* y) const override {
        const StateVectorView state(y, registry.numSpecies());
        return state.getElectronDensity(registry) > 0.0;
    }

    void computeRHS(const SpeciesRegistry& registry, const Real* y, Real* dydt, Real time) const override {
        amrex::ignore_unused(time);
        const int ns = registry.numSpecies();
        const StateVectorView state(y, ns);
        const ElectronCellState cell = makeElectronCellState(state, registry);
        if (!(cell.n_e > 0.0)) return;
        for (int s = 0; s < ns; ++s) {
            if (!(cell.rho[s] > 0.0)) continue;
            const Real C = ProblemElectronExchangeRate(s, cell, m_params);
            if (!(C > 0.0)) continue;
            const Real Q = C * (cell.T_e - cell.T[s]); // energy density rate to species s (negative: from s to the electrons)
            addRate(dydt, EquationTarget{TargetType::ElectronEnergy}, ns, -Q);
            addRate(dydt, EquationTarget{TargetType::SpeciesEnergy, s}, ns, +Q);
        }
    }

private:
    ProblemParams m_params;
};

} // namespace Tulip

#endif // TULIP_ELECTRON_THERMAL_EXCHANGE_SOURCE_H
