#ifndef TULIP_PROBLEM_PHYSICS_TEMPLATES_H
#define TULIP_PROBLEM_PHYSICS_TEMPLATES_H

/**
 * @file ProblemPhysicsTemplates.H
 * @brief Copy-paste function blueprints for problem authors implementing physics hooks.
 *
 * Problem authors can copy any of these routines directly into their problem directory's
 * physics.cpp and tailor the physical formulas (cross-sections, spectra, cooling functions).
 *
 * References:
 *   Richardson (2019), NRL Plasma Formulary, Naval Research Laboratory: electron-ion temperature equilibration rate
 *     nu = 1.8e-19 (m_e m_s)^(1/2) Z_s^2 n_s lnLambda / (m_e T_s + m_s T_e)^(3/2) (cgs, T in eV).
 *   Schunk & Nagy (2009), Ionospheres, 2nd ed., Cambridge, Ch. 4: elastic electron-neutral energy exchange 2 (m_e/m_s) nu_en.
 *   Osterbrock & Ferland (2006), Astrophysics of Gaseous Nebulae and AGN, 2nd ed.: hydrogen threshold cross section
 *     6.3e-18 cm^2 (the (I/E)^3 form of the example is the hydrogenic approximation).
 */

#include "src/Core/ProblemInterface.H"
#include "src/Physics/Radiation/PhotoChemistry.H"

namespace Tulip {

// =============================================================================
// TEMPLATE 1: Collision Rate Hook (for MultiFluidCollisionEngine)
// =============================================================================
/// Evaluates the symmetric collision frequency nu between species s1 and s2 [1 / code time]. The engine applies the momentum
/// exchange R_12 = nu * mu_rho * (u_2 - u_1), mu_rho = rho_1 rho_2 / (rho_1 + rho_2), so nu * mu_rho = rho_1 nu_12.
/*
AMREX_GPU_HOST_DEVICE
Real ProblemCollisionRate(int s1, int s2, Real rho1, Real rho2,
                          const Vector3& u1, const Vector3& u2,
                          Real T1, Real T2, Real v_rel,
                          const ProblemParams& params) {
    amrex::ignore_unused(rho1, rho2, u1, u2, T1, T2, v_rel);

    // Example 1: Constant collision frequency between species 0 and 1
    if ((s1 == 0 && s2 == 1) || (s1 == 1 && s2 == 0)) {
        Real nu_0 = params.get("nu_in_0", 1.0);
        return nu_0;
    }

    // Example 2: Cross section. A particle of s1 collides with the frequency nu_12 = sigma * rho2 * v_rel (sigma per unit mass of the
    // partner), so rho1 * nu_12 = sigma * rho1 * rho2 * v_rel = nu * mu_rho with the symmetric frequency nu = sigma * (rho1 + rho2) * v_rel
    // if ((s1 == 0 && s2 == 1) || (s1 == 1 && s2 == 0)) {
    //     Real sigma_code = params.get("sigma_cx_code", 1.0);
    //     return sigma_code * (rho1 + rho2) * v_rel;
    // }

    return 0.0; // No collision for unlisted pairs
}
*/

// =============================================================================
// TEMPLATE 2: Photoionization (generic module: spectrum, channels, photoelectron model; all in CODE UNITS)
// =============================================================================
/// The generic module transports radiation along +x from x_min and integrates photoionization and
/// photo-heating with CVODE. The problem defines an N-bin spectrum and the absorption channels, in code units; the
/// conversion from physical units is done by the problem (here with the optional helper CodeUnits, src/Core/Units.H).
/*
void ProblemSetupPhotoionization(PhotoChemistry& chem, const ProblemParams& params) {
    // Conversion helper: L0 [cm], rho0 [g/cm^3], v0 [cm/s], mass of a code-mass-1 particle [g]
    const CodeUnits u(3.85e9, 1.326e-10, 1.282e6, 1.6726219e-24);

    // Spectrum: any number of bins; photon energies (eV -> code energy) and fluxes (photons cm^-2 s^-1 -> code)
    std::vector<Real> E = {u.energyEV(17.0), u.energyEV(25.0), u.energyEV(40.0)};
    std::vector<Real> F = {u.photonFlux(1.0e13), u.photonFlux(5.0e12), u.photonFlux(1.0e12)};
    chem.setSpectrum(E, F);

    // Channels: the cross section as a function of the photon energy (code energy in, code cross section out), or a per-bin table
    const Real I_H = u.energyEV(13.6);
    auto sigma = chem.sigmaTable([&](Real E) { return u.crossSection(6.3e-18 * std::pow(I_H / E, 3.0)); });
    chem.addChannel("H", "H+", I_H, sigma);
}

// Optional: photoelectron outcome (default eta = 1, no secondaries), evaluated per absorbed photon
void ProblemPhotoelectronOutcome(const PhotoQuery& q, const PhotoCellState& cell,
                                 PhotoOutcome& out, const ProblemParams& params) {
    out.eta = 1.0 - 0.3 * (1.0 - cell.x_e);           // heating efficiency, may depend on the ionization fraction
    out.yield[q.channel] = 0.0;                       // secondary ionizations of channel q.channel
}

// Optional: recipients of the photo-heating: see TEMPLATE 5 (ProblemEnergyRouting, channel PhotoHeating)

// Optional: inflow profile on the x_min face (default: F0 everywhere, constant in time)
AMREX_GPU_HOST_DEVICE
Real ProblemPhotoInflowFlux(int bin, Real y, Real z, Real time, Real F0_b, const ProblemParams& params) {
    return F0_b * (1.0 - std::exp(-time / params.get("ramp_time", 1.0)));   // example: switch-on ramp
}
*/

// =============================================================================
// TEMPLATE 3: Radiative Cooling Hook (for OpticallyThinCoolingEngine)
// =============================================================================
/// Evaluates total mixture volumetric optically thin radiative cooling loss Lambda [energy / (volume * time)].
/*
Real ProblemRadiativeCooling(const Real* species_rho, const Real* species_T,
                             Real T_mix, Real T_e, const ProblemParams& params) {
    amrex::ignore_unused(species_T, T_mix, T_e);

    // Example: Power-law optically thin cooling proportional to neutral density squared
    Real lambda_0 = params.get("lambda_0", 1.0);
    Real rho_H = species_rho[1];
    return lambda_0 * rho_H * rho_H;
    // The loss is taken from the electrons if the electron model is `evolved` (T_e > 0 is then the electron temperature),
    // otherwise from every species in proportion to its thermal energy p_s / (gamma_s - 1); see TEMPLATE 5 to change the
    // recipients.
}
*/

// =============================================================================
// TEMPLATE 4: Chemical reaction network (MultiFluidReactionEngine)
// =============================================================================
/// The problem lists its reactions in ProblemSetupReactions and gives the rate of each in ProblemReactionRate.
/// Mass, momentum and energy of every event are transferred conservatively by the engine (ReactionNetwork.H);
/// electrons are implicit: the energy that destroyed electrons carry is handled by ElectronBookkeeping.
/// Example: radiative recombination  H+ + e- -> H  with the rate coefficient alpha(T_e).
/*
// PhysicsConfig: config.enable_chemical_reactions = true;  (and, optionally, config.electron_model = ElectronModel::Evolved)
void ProblemSetupReactions(ReactionNetwork& network, const SpeciesRegistry& registry, const ProblemParams& params) {
    Reaction r;
    r.name = "H+ + e- -> H";
    r.reactants = {{registry.findSpeciesIndex("H+"), 1}};     // species index, stoichiometric coefficient
    r.products  = {{registry.findSpeciesIndex("H"), 1}};
    r.heat = 0.0;              // energy released per event beyond the conserved energy (code units), > 0 exothermic
    r.electron_energy = 0.0;   // energy added to the electron fluid per event (code units), may be negative
    network.add(r);            // reaction 0

    // The same reaction written as text (a PARSER ONLY: it turns the text into the Reaction above using the species that this
    // problem registered; it holds no list of reactions, no rates and no chemistry, so any number of arbitrary reactions works):
    //     network.add("H+ + e- -> H", registry, /*heat*/ 0.0, /*electron_energy*/ 0.0);
    //     network.add("He+ + H -> He + H+", registry);
    //     network.add("2 H -> H2", registry, heat);
    // Terms are separated by " + ", a coefficient is an integer and a space, "e-" and "photon" are accepted and not stored.
}

// R = alpha(T_e) n_e n_H+ in events per (volume * time); all in code units. alpha_code carries the unit conversion.
Real ProblemReactionRate(int rxn_id, const ElectronCellState& cell, const ProblemParams& params) {
    if (rxn_id != 0) return 0.0;
    const int i_ion = 0;                                      // index of H+ in the registry of this problem
    const Real alpha_code = params.get("alpha_rec_code", 1.0) / std::sqrt(std::max(cell.T_e, Real(1.0e-30)));
    return alpha_code * cell.n_e * cell.n[i_ion];
}
*/

// =============================================================================
// TEMPLATE 5: Electrons (electron_model = evolved): temperatures, exchange with the species, energy routing
// =============================================================================
/// (a) Initial and boundary electron temperature (defaults: T_e = T_ion, the number-weighted ion temperature).
/// With evolved electrons ProblemInitCell must give the ION pressures only; p_e = n_e T_e is added from this hook.
/*
AMREX_GPU_HOST_DEVICE
Real ProblemInitElectronTemperature(Real x, Real y, Real z, Real T_ion, const ProblemParams& params) {
    return params.get("Te_over_Ti", 1.0) * T_ion;        // example: a fixed ratio; x, y, z allow a profile
}
AMREX_GPU_HOST_DEVICE
Real ProblemUserBoundaryElectronTemperature(int idim, int side, Real x, Real y, Real z, Real time, Real T_ion,
                                            const ProblemParams& params) {
    return params.get("Te_inflow", T_ion);               // example: prescribed T_e of the inflow of a 'userdef' boundary
}
*/

/// (b) Thermal exchange between the electrons and every species: Q_es = C_es (T_e - T_s) [energy / (volume * time)].
/// The hook returns C_es >= 0 [energy / (volume * time * temperature)], in code units. TULIP contains no collision
/// physics: the same hook serves the electron-ion Coulomb exchange (Z_s > 0) and the elastic electron-neutral exchange
/// (Z_s = 0); the stiff integration handles any rate, so the exchange never restricts the time step.
/// The units of the problem enter through parameters: n0 [cm^-3], T0 [eV per unit of code temperature], t0 [s],
/// m0 [g per unit of code mass], and gamma_e = config.gamma_e (e_e = n_e T_e / (gamma_e - 1)).
/*
Real ProblemElectronExchangeRate(int s, const ElectronCellState& cell, const ProblemParams& params) {
    if (!(cell.n_e > 0.0) || !(cell.n[s] > 0.0)) return 0.0;
    const Real gamma_e = params.get("gamma_e", 5.0 / 3.0);
    const Real n0 = params.get("n0_cm3"), T0 = params.get("T0_eV"), t0 = params.get("t0_s"), m0 = params.get("m0_g");
    const Real m_e = 9.1093837e-28;                                    // electron mass [g]
    if (cell.Z[s] > 0.0) {
        // Spitzer / NRL energy equilibration rate  nu_eps^{e|s} = 1.8e-19 sqrt(m_e m_s) Z_s^2 n_s lnLambda / (m_e T_s + m_s T_e)^{3/2}
        // [s^-1] (masses in g, T in eV, n in cm^-3), and dT_e/dt = nu_eps (T_s - T_e); energy rate (n_e / (gamma_e - 1)) nu_eps (T_s - T_e)
        const Real lnL = params.get("coulomb_log", 10.0);
        const Real m_s = cell.m[s] * m0, Te = cell.T_e * T0, Ts = cell.T[s] * T0;
        const Real nu = 1.8e-19 * std::sqrt(m_e * m_s) * cell.Z[s] * cell.Z[s] * (cell.n[s] * n0) * lnL
                        / std::pow(m_e * Ts + m_s * Te, 1.5);           // [s^-1]
        return cell.n_e * (nu * t0) / (gamma_e - 1.0);                  // C_es in code units
    }
    // elastic electron-neutral exchange: each collision removes the fraction 2 m_e / m_s of the electron energy,
    // nu_en = n_s sigma_en <v_e>, <v_e> = sqrt(8 T_e / (pi m_e))
    const Real sigma_cm2 = params.get("sigma_en_cm2", 1.0e-15);
    const Real Te_erg = cell.T_e * T0 * 1.602176634e-12;
    const Real v_e = std::sqrt(8.0 * Te_erg / (3.14159265358979 * m_e));   // [cm/s]
    const Real nu_en = (cell.n[s] * n0) * sigma_cm2 * v_e;                  // [s^-1]
    const Real m_s = cell.m[s] * m0;
    return cell.n_e * (2.0 * m_e / m_s) * (nu_en * t0) / (gamma_e - 1.0);
}
*/

/// (c) Recipients of heating and cooling rates (EnergyChannel::PhotoHeating, RadiativeCooling, ReactionHeat, ElectronLoss).
/// Return false to keep the built-in default of the channel (see ProblemEnergyRouting in ProblemInterface.H).
/// For common-temperature heating and cooling of all components no hook is needed: tulip.energy_routing = heat_capacity.
/*
bool ProblemEnergyRouting(EnergyChannel channel, const ElectronCellState& cell, EnergyRouting& r, const ProblemParams& params) {
    if (channel == EnergyChannel::PhotoHeating) {
        // example: 70 % of the photo-heating to the electrons and 30 % to the neutrals, shared by number density (the engine
        // normalizes the weights, so the neutral weights must sum to 0.3; without neutrals everything goes to the electrons)
        Real n_neutral = 0.0;
        for (int s = 0; s < cell.num_species; ++s) if (cell.Z[s] == 0.0) n_neutral += cell.n[s];
        r.w_e = 0.7;
        for (int s = 0; s < cell.num_species; ++s)
            r.w[s] = (cell.Z[s] == 0.0 && n_neutral > 0.0) ? 0.3 * cell.n[s] / n_neutral : 0.0;
        return true;
    }
    return false;
}
*/

} // namespace Tulip

#endif // TULIP_PROBLEM_PHYSICS_TEMPLATES_H
