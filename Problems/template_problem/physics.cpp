/**
 * @file physics.cpp
 * @brief Problem physics, species registry, and interaction setup template.
 */

#include "src/Core/ProblemInterface.H"
#include "src/Core/Units.H"
#include "Config.H"
#include <cmath>
#include <vector>

namespace Tulip {

// =============================================================================
// Using the chemistry file example.chem. The template registers its species and implements its physics hooks in C++ (below).
// The same physics can be read from a chemistry file instead (user guide, chapter "The TULIP Chemistry File"); example.chem holds
// an H+/H network with references. To use it:
//   1. tulip.params: uncomment "file = example.chem" in the [chemistry] section;
//   2. ProblemSetupPhysics: delete the two config.addSpecies lines (the species come from the [species] blocks of the file);
//   3. ProblemSetupPhysics: switch on enable_collisional_coupling, enable_radiative_cooling, enable_photoionization and
//      enable_chemical_reactions (a switch and the blocks of its physics go together: the run stops if they disagree);
//   4. delete ProblemCollisionRate, ProblemSetupPhotoionization and ProblemRadiativeCooling below (the file provides them; a hook
//      and a block for the same physics stop the run).
// ProblemCodeUnits stays: the file is in physical units and is converted with the code units it returns.
// =============================================================================

/// Code units: length [cm], mass density [g cm^-3], velocity [cm s^-1], mass of a code-mass-1 particle [g] (src/Core/Units.H).
/// Needed by a chemistry file; the hooks of the problem use the same units (ProblemSetupPhotoionization below).
CodeUnits ProblemCodeUnits(const ProblemParams& params) {
    amrex::ignore_unused(params);
    return CodeUnits(/*L0*/ 1.0e9, /*rho0*/ 1.0e-12, /*v0*/ 1.0e6, /*m_unit*/ 1.6726219e-24);
}

/**
 * @brief Declarative species registration for this problem.
 * Configure up to 16 fluids, charged (ions) or neutral. Electrons are not a fluid of their own: their density follows from
 * the ions (quasi-neutrality), and their pressure is set by the electron model (config.electron_model).
 *
 * Arguments to config.addSpecies:
 *   1. name:        Identifier string (e.g. "H+", "H", "He++")
 *   2. mass:        Particle mass m_s in the mass unit of the problem (e.g. 1.0 for a proton)
 *   3. charge:      Charge state Z_s >= 0 (+1 for H+, +2 for He++, 0 for neutrals)
 *   4. gamma:       Adiabatic index (e.g. 5/3 for monoatomic, 7/5 for diatomic)
 *   5. (optional)   thermal particles per heavy particle (default 1; 1 + Z_s for a fluid whose pressure includes its
 *                   electrons, only with electron_model = None)
 */
void ProblemSetupPhysics(PhysicsConfig& config) {
    // Example: 2-fluid partially ionized hydrogen plasma
    config.addSpecies("H+", 1.0, 1.0, 5.0 / 3.0);  // Primary charged ion
    config.addSpecies("H",  1.0, 0.0, 5.0 / 3.0);  // Neutral fluid

    // For single-fluid MHD, register only 1 charged species:
    // config.addSpecies("plasma", 1.0, 1.0, 5.0 / 3.0);

    // For pure Euler hydrodynamic gas, register 1 neutral species:
    // config.addSpecies("gas", 1.0, 0.0, 1.4);

    // THE SWITCHES OF THE PROBLEM ARE HERE (there is no Config.H switch): each feature that is on needs its hook(s), and the run
    // stops at start-up, with the signature to write, if one is missing.
    // config.has_obstacle            = true;     // ProblemObstacle (icbc.cpp)
    // config.has_body_force          = true;     // ProblemBodyForce (icbc.cpp)
    // config.has_absorbing_boundary  = true;     // ProblemAbsorbingTarget (icbc.cpp)
    // config.enable_collisional_coupling = true; // ProblemCollisionRate (below)
    // config.enable_radiative_cooling    = true; // ProblemRadiativeCooling (below)
    // config.enable_photoionization      = true; // ProblemSetupPhotoionization (below)
    // config.enable_chemical_reactions   = true; // ProblemSetupReactions and ProblemReactionRate / ProblemReactionRates
    //
    // The electron model is fixed here too (there is no deck key): config.electron_model = ElectronModel::Evolved; and config.gamma_e.
    //
    // An engine of your own (a SourceTerm that you write in a file of this directory and register with TULIP_REGISTER_ENGINE, see
    // src/Physics/Sources/EngineRegistry.H) is switched on by its name:
    // config.enableEngine("my_engine");
}

// =============================================================================
// Deck parameters: every key of the [problem] section of tulip.params must be declared here. An unknown key in the deck is
// an error; a key the deck omits takes the default declared here (so the default in params.get("key", default) is never used).
// `tulip --help-params` lists these declarations.
// =============================================================================
void ProblemDeclareParameters(ParameterSet& p) {
    p.group("initial state (icbc.cpp)");
    p.declare("rho_0", 1.0, "density of species 0 (code units); species 1 has 0.1 of it").min(0.0);
    p.declare("p_0", 1.0, "pressure of species 0 (code units); species 1 has 0.1 of it").min(0.0);
    p.declare("B0", 0.0, "initial Bx (code units)");
    p.group("refinement (icbc.cpp)");
    p.declare("amr_thresh", 0.15, "tag a cell where the relative density difference across it exceeds this").min(0.0);
    // Used only when the feature is switched on in ProblemSetupPhysics; declare the keys of the features you use:
    p.group("optional features");
    p.declare("collision_sigma", 1.0, "collision frequency per unit density and speed (ProblemCollisionRate)");
    p.declare("flux_20eV_cgs", 1.0e12, "photon flux of the 20 eV bin [cm^-2 s^-1] (ProblemSetupPhotoionization)");
    p.declare("flux_40eV_cgs", 5.0e11, "photon flux of the 40 eV bin [cm^-2 s^-1] (ProblemSetupPhotoionization)");
    p.declare("cooling_coeff", 1.0e-3, "cooling coefficient (ProblemRadiativeCooling)");
    p.declare("obstacle_radius", 1.0, "radius of the obstacle (ProblemObstacle)");
    p.declare("obs_rho", 1.0e-3, "density inside the obstacle");
    p.declare("obs_p", 1.0e-3, "pressure inside the obstacle");
    p.declare("GM", 1.0, "gravitational parameter of the body force (ProblemBodyForce)");
    p.declare("rho_ref", 1.0, "reference density of the absorbing layer (ProblemAbsorbingTarget)");
    p.declare("p_ref", 1.0, "reference pressure of the absorbing layer");
}

// =============================================================================
// Optional Physics Hooks (needed when the corresponding switch in ProblemSetupPhysics is on; the hooks may stay
// defined when the switch is false, they are then simply not called)
// =============================================================================

AMREX_GPU_HOST_DEVICE
Real ProblemCollisionRate(int s1, int s2, Real rho1, Real rho2,
                          const Vector3& u1, const Vector3& u2,
                          Real T1, Real T2, Real v_rel,
                          const ProblemParams& params) {
    amrex::ignore_unused(u1, u2, T1, T2);
    // Return inter-species momentum collision frequency nu_{12}
    Real sigma = params.get("collision_sigma", 1.0);
    return sigma * (rho1 + rho2) * v_rel;
}

// Radiation enters at x_min and travels along +x. Everything the module receives is in CODE UNITS; the problem converts its
// physical inputs (here with the optional helper CodeUnits, src/Core/Units.H). The problem defines (1) the spectrum as a list
// of bins, (2) the absorption channels. Transport, chemistry, conservation are handled by src/.
void ProblemSetupPhotoionization(PhotoChemistry& chem, const ProblemParams& params) {
    // Conversion helper: the code units of the problem (ProblemCodeUnits above)
    const CodeUnits u = ProblemCodeUnits(params);

    // (1) Spectrum: photon energies [eV -> code energy] and incident photon fluxes [cm^-2 s^-1 -> code]
    std::vector<Real> E_code = {u.energyEV(20.0), u.energyEV(40.0)};
    std::vector<Real> F_code = {u.photonFlux(params.get("flux_20eV_cgs", 1.0e12)), u.photonFlux(params.get("flux_40eV_cgs", 5.0e11))};
    chem.setSpectrum(E_code, F_code);

    // (2) Channels: H + photon -> H+ + e-; the cross section is a function of the photon energy (code energy in, code cross
    //     section out: here 6.3e-18 cm^2 (13.6 eV / E)^3)
    const Real I_H = u.energyEV(13.6);
    auto sigma_H = chem.sigmaTable([&](Real E) { return u.crossSection(6.3e-18 * std::pow(I_H / E, 3.0)); });
    chem.addChannel("H", "H+", I_H, sigma_H);
    // Higher charge states are further channels, e.g.  chem.addChannel("He+", "He++", u.energyEV(54.4), sigma_HeII);
    // A pure absorber (heating only):                  chem.addAbsorber("H2", u.energyEV(4.5), sigma_H2);
}

// Optional: what happens to the photoelectron (default: eta = 1, no secondary ionizations)
// void ProblemPhotoelectronOutcome(const PhotoQuery& q, const PhotoCellState& cell,
//                                  PhotoOutcome& out, const ProblemParams& params) {
//     out.eta = 0.9;                       // fraction of E0 that heats the gas
//     out.yield[q.channel] = 0.1 * q.excess_energy / u.energyEV(13.6);   // secondary ionizations per primary event (energies in code units)
// }

Real ProblemRadiativeCooling(const Real* species_rho, const Real* species_T,
                             Real T_mix, Real T_e, const ProblemParams& params) {
    amrex::ignore_unused(T_e);
    amrex::ignore_unused(species_T);
    // Return total volumetric cooling loss Lambda [code units]
    Real rho_tot = species_rho[0] + species_rho[1];
    Real Lambda_0 = params.get("cooling_coeff", 1.0e-3);
    return Lambda_0 * rho_tot * rho_tot * std::sqrt(T_mix);
}

} // namespace Tulip
