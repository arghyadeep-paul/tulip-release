#ifndef TULIP_OPTICALLY_THIN_COOLING_ENGINE_H
#define TULIP_OPTICALLY_THIN_COOLING_ENGINE_H

/**
 * @file OpticallyThinCoolingEngine.H
 * @brief Optically thin radiative cooling (stiff, integrated by CVODE).
 *
 * The problem supplies the total volumetric loss rate Lambda [energy / (volume * time)] of a cell through the hook
 * ProblemRadiativeCooling(species_rho, species_T, T_mix, T_e, params). The engine removes it from the recipients of
 * the channel `RadiativeCooling` (EnergyRouting.H):
 *   - electron model `evolved`: from the electrons (collisional excitation and bremsstrahlung radiate the energy of the
 *     electrons; the heavy species then cool through the electron-species thermal exchange, if the problem defines it);
 *   - electron models `none` and `equal_e_i_temp`: from all species in proportion to their thermal energy,
 *     g_s = e_s / sum_k e_k with e_s = p_s / (gamma_s - 1), so that every species loses the same fraction of its thermal
 *     energy and a cold species is not driven to a negative pressure by the loss of a hot one; a gas without thermal
 *     energy does not cool.
 * The problem can replace both rules with the hook ProblemEnergyRouting. The total energy loss is exactly Lambda in every
 * case (the weights are normalized).
 */

#include "src/Physics/Sources/SourceTerm.H"
#include "src/Physics/Sources/EnergyRouting.H"
#include "src/Core/ProblemInterface.H"
#include "src/Core/ProblemParams.H"
#include <algorithm>
#include <vector>

namespace Tulip {

/**
 * @class OpticallyThinCoolingEngine
 * @brief Optically thin radiative cooling engine integrated via SUNDIALS CVODE.
 */
class OpticallyThinCoolingEngine : public SourceTerm {
public:
    explicit OpticallyThinCoolingEngine(ProblemParams params = ProblemParams())
        : m_params(std::move(params)) {}

    bool isStiff() const override { return true; }
    std::string name() const override { return "OpticallyThinCoolingEngine"; }

    /// Active where at least one species has a positive density
    bool isActive(const SpeciesRegistry& registry, const Real* y) const override {
        const int num_sp = registry.numSpecies();
        StateVectorView state(y, num_sp);
        for (int s = 0; s < num_sp; ++s) {
            if (state.getSpeciesConserved(s).rho > 0.0) return true;
        }
        return false;
    }

    void computeRHS(
        const SpeciesRegistry& registry,
        const Real* y,
        Real* dydt,
        Real time) const override
    {
        amrex::ignore_unused(time);
        const int num_sp = registry.numSpecies();
        StateVectorView state(y, num_sp);
        const ElectronCellState cell = makeElectronCellState(state, registry);

        const Real T_mix = state.getMixtureTemperature(registry);
        const Real lambda_tot = ProblemRadiativeCooling(cell.rho, cell.T, T_mix, cell.T_e, m_params);
        if (!(lambda_tot > 0.0)) return;

        // Energy removed from the recipients of the channel RadiativeCooling (weights normalized: total loss = Lambda)
        routeEnergy(dydt, EnergyChannel::RadiativeCooling, cell, m_params, -lambda_tot);
    }

private:
    ProblemParams m_params;
};

} // namespace Tulip

#endif // TULIP_OPTICALLY_THIN_COOLING_ENGINE_H
