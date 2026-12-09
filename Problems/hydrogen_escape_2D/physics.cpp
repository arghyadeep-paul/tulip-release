/**
 * @file physics.cpp
 * @brief Switches, code units and sources of the 2D hydrogen escape problem (the model of Gillet, Strugarek & Garcia Munoz
 *        2025, case M0.05). The microphysics (species, reactions, spectrum, photoionization, photoelectrons, cooling,
 *        collisions) is in the chemistry file hydrogen.chem, named by tulip.chemistry_file in the deck.
 */

#include "src/Core/ProblemInterface.H"
#include "src/Core/Units.H"
#include "ProblemSources.H"
#include "HydrogenSetup.H"

namespace Tulip {

void ProblemSetupPhysics(PhysicsConfig& config) {
    // Electrons are NOT modelled (no electron variable, no separate electron temperature, no ambipolar force): as in Gillet et
    // al. (2023, 2025) there is one gas at one temperature T. The H+ fluid carries its electron (thermal = 2 in hydrogen.chem),
    // so its pressure is p_H+ = 2 n_H+ k T and every temperature of the code is the gas temperature. The variant with evolved
    // electrons is Problems/hydrogen_escape_2D_ambipolar.
    config.electron_model = ElectronModel::None;
    config.has_obstacle = true;
    // the processes of hydrogen.chem: each is on only if its block is in the file as well (the species come from the [species] blocks)
    config.enable_chemical_reactions   = true;   // [reaction] blocks
    config.enable_photoionization      = true;   // [spectrum]/[bin] + [photoionization] (+ [photoelectrons])
    config.enable_radiative_cooling    = true;   // [cooling] blocks
    config.enable_collisional_coupling = true;   // [collisions]/[collision] blocks
}

// Code units: length R_p, density rho0, velocity sqrt(G M_p / R_p) (G M_p = 1), mass of a code-mass-1 particle m_p (HydrogenSetup.H)
CodeUnits ProblemCodeUnits(const ProblemParams& params) {
    const HydrogenSetup g = hydrogenSetup(params);
    return CodeUnits(g.L0, g.rho0, g.V0, PhysicalConstants::m_p_cgs);
}

// =============================================================================
// Source of the problem: the forces of the rotating frame of the orbit (case M0.05)
// =============================================================================
void ProblemSetupSources(SourceManager& sm, const ProblemParams& params) {
    const HydrogenSetup g = hydrogenSetup(params);
    Real r_soft = params.get("r_soft", 0.05);
    sm.addSource(std::make_shared<OrbitalForcesSource>(g.M_ratio, g.R_orbit, g.Omega, r_soft));
    amrex::Print() << "hydrogen_escape_2D: V0 = " << g.V0 << " cm/s, t0 = " << g.t0 << " s, P0 = " << g.P0 << " dyn/cm^2, T0 = " << g.T0
                   << " K, M*/Mp = " << g.M_ratio << ", a/Rp = " << g.R_orbit << ", Omega = " << g.Omega
                   << ", rho_w(a) = " << g.rho_wind_a << ", v_w = " << g.v_wind << " (code units); planet base: rho = " << g.rho_planet * g.rho0 << " g/cm^3, p = " << g.p_planet * g.P0
                   << " dyn/cm^2, T = " << g.T_planet * g.T0 << " K at r = " << g.r_planet << "\n";
}

// =============================================================================
// Keys of the [problem] section of tulip.params (an unknown key is an error; a key the deck omits takes the default below).
// Only PHYSICAL inputs are given in the deck; the code units and every derived number are computed in HydrogenSetup.H.
// =============================================================================
void ProblemDeclareParameters(ParameterSet& p) {
    p.group("planet (Gillet et al. 2025, Table 1 and Sect. 2.3)");
    p.declare("L0_cgs", 3.85e9, "[cm] Rp = 0.55 R_J; code length unit").min(0.0);
    p.declare("rho0_cgs", 1.326e-10, "[g/cm^3] code density unit (the base density stated in Sect. 2.3)").min(0.0);
    p.declare("planet_mass_MJ", 0.05, "[M_J] mass of the planet").min(0.0);
    p.declare("planet_base_density", 0.15, "[rho0] density at r = R_p: 0.15 = RHO_O of the PLUTO run of the paper (default); 1 = the 1.326e-10 g/cm^3, 12 microbar of Sect. 2.3").min(0.0);
    p.declare("planet_T_K", 1100.0, "[K] temperature of the planet, neutral (Sect. 2.3)").min(0.0);
    p.declare("planet_core_radius", 0.7, "[Rp] the density inside the planet is constant below this radius (init.c of the PLUTO run)").min(0.0);
    p.declare("planet_radius", 1.0, "[Rp] radius of the inner boundary").min(0.0);
    p.declare("r_soft", 0.05, "[Rp] softening of the point mass of the planet (inside the planet only)").min(0.0);
    p.group("star, orbit and wind");
    p.declare("star_mass_g", 1.98e33, "[g] mass of the star").min(0.0);
    p.declare("orbit_AU", 0.045, "[AU] orbital distance (the XUV flux scales with 1/a^2)").min(0.0);
    p.declare("wind_mdot_msun_yr", 1.0e-12, "[Msun/yr] mass-loss rate of the stellar wind").min(0.0);
    p.declare("wind_speed_kms", 400.0, "[km/s] speed of the stellar wind").min(0.0);
    p.declare("wind_T_K", 1.5e6, "[K] temperature of the stellar wind").min(0.0);
    p.declare("wind_pressure_factor", 2.0, "wind pressure = factor rho T_w: 2 = ions + electrons (2 n k T_w, default); 1 = n k T_w, as in the PLUTO data of Gillet et al. (2025)").min(0.0);
    p.declare("exp_decay_factor", 20.0, "barometric profile exp[factor (Rp/r - 1)] inside the planet (ALPHA_RHO of the PLUTO run) and of the initial atmosphere");
    p.declare("r_wind_cutoff", 3.5, "[Rp] inner radius of the smooth blend to the stellar wind").min(0.0);
    p.group("refinement (icbc.cpp)");
    p.declare("planet_refine_radius", 2.5, "[Rp] refine everything within this radius of the planet").min(0.0);
    p.declare("tag_half_y", 1.0e30, "refinement only for |y| <= tag_half_y ...").min(0.0);
    p.declare("tag_x_max", 1.0e30, "... and x <= tag_x_max: the far field and the boundaries stay on the coarse grid");
    p.declare("pluto_match", 0.0, "1: refine until every cell is no coarser than the PLUTO cell of Gillet et al. (2025) at the same radius (geometric tagging only; the gradient keys and amr_extra_levels are ignored)").min(0.0).max(1.0);
    p.declare("pluto_match_base_dx", 0.256, "[Rp] base cell of the deck (must equal the geometry of [mesh]); level l has this / 2^l").min(0.0);
    p.declare("pluto_match_dx_inner", 0.002, "[Rp] PLUTO cell for |x| <= 1 (1000 uniform cells on [-1, 1])").min(0.0);
    p.declare("pluto_match_stretch", 1.2947097588988932e-3, "PLUTO stretching: dx(|x|) = dx_inner + stretch (|x| - 1), stretch = q - 1 of 2000 geometric cells from 1 to 20 (grid.out)").min(0.0);
    p.declare("pluto_match_tol", 1.0001, "a level is accepted when its cell <= tol x the PLUTO cell (1.0001: never coarser; 1.41: the nearest power of 2)").min(1.0);
    p.declare("pluto_match_r_inner", 0.9, "[Rp] no refinement inside this radius (the planet interior is imposed by the obstacle)").min(0.0);
    p.declare("shell_radius_0", 0.0, "[Rp] radial tagger: level 1 covers r <= this radius (0 = off; shell_radius_0 > 0 switches the radial tagger on)").min(0.0);
    p.declare("shell_radius_1", 0.0, "[Rp] radial tagger: level 2 covers r <= this radius (0 = off; shell_radius_0 > 0 switches the radial tagger on)").min(0.0);
    p.declare("shell_radius_2", 0.0, "[Rp] radial tagger: level 3 covers r <= this radius (0 = off; shell_radius_0 > 0 switches the radial tagger on)").min(0.0);
    p.declare("shell_radius_3", 0.0, "[Rp] radial tagger: level 4 covers r <= this radius (0 = off; shell_radius_0 > 0 switches the radial tagger on)").min(0.0);
    p.declare("amr_extra_levels", 0.0, "extra levels refined over the whole tagged region (with a base grid coarser by 2^amr_extra_levels)").min(0.0);
    p.declare("rho_tag_threshold", 0.12, "refine where the relative density jump across a cell exceeds this (0 switches the criterion off)").min(0.0);
    p.declare("rho_tag_min_rho", 1.0e-4, "no density-jump refinement below this density").min(0.0);
    p.declare("T_tag_threshold", 0.0, "refine where the relative temperature jump across a cell exceeds this (0 switches it off)").min(0.0);
    p.declare("T_tag_min_T", 1.0e-6, "no temperature-jump refinement below this temperature").min(0.0);
}

} // namespace Tulip
