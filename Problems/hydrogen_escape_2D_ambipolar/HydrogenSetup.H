#ifndef TULIP_HYDROGEN_SETUP_H
#define TULIP_HYDROGEN_SETUP_H

/**
 * @file HydrogenSetup.H
 * @brief Physical set-up of Gillet, Strugarek & Garcia Munoz (2025, A&A 696, A64), case M0.05, computed from the
 *        physical inputs of the deck so that no derived number is typed by hand.
 *
 * Inputs ([problem] section of tulip.params, CGS unless stated):
 *   L0_cgs             planet radius R_p = code length unit (0.55 R_J; 3.85e9 cm with R_J = 7e9 cm)
 *   rho0_cgs           code density unit (1.326e-10 g/cm^3: the base density stated in Sect. 2.3, PLUTO's UNIT_DENSITY)
 *   planet_mass_MJ     0.05 (Table 1)
 *   star_mass_g        1.98e33 (Sect. 2.3; the paper prints 1.98e30 g, a typo for one solar mass)
 *   orbit_AU           0.045 (Sect. 2.3)
 *   planet_base_density 0.15 [rho0] density at r = R_p (RHO_O of the production pluto.ini of Gillet et al. 2025; see below)
 *   planet_T_K         1100 (Sect. 2.3; T_PLANET of pluto.ini): neutral, p = n k T
 *   exp_decay_factor   20 (ALPHA_RHO of pluto.ini): rho = rho_b exp[20 (R_p/r - 1)] inside the planet and in the initial state
 *   planet_core_radius 0.7 [R_p] (init.c of the PLUTO run): the density is constant below this radius
 *   wind_mdot_msun_yr  50 x 2e-14 = 1e-12 (Sect. 2.2)
 *   wind_speed_kms     400 (Sect. 2.2)
 *   wind_T_K           1.5e6 (Sect. 2.2)
 *
 * Base of the atmosphere. Sect. 2.3 states rho = 1.326e-10 g/cm^3 and 12 microbar at the inner boundary (planet_base_density
 * = 1, planet_T_K = 1100 give 12.04 microbar). The production run of the paper used RHO_O = 0.15 (pluto.ini) and resets the
 * region r <= R_p at every step to the profile of its init.c, rho = RHO_O exp[ALPHA_RHO (1/r - 1)], p = rho T_PLANET (neutral),
 * constant density for r < 0.7: the gas sees 2.0e-11 g/cm^3 and 1.8 microbar at r = R_p. The data (data.0109.dbl, r < 1) and the
 * T-P profile of Fig. 3 (base at ~2 dyn/cm^2) agree with the run, not with the sentence of Sect. 2.3 (1.326e-10 g/cm^3 and
 * 12.1 microbar sit at r = 0.913 R_p of that profile). The defaults follow the run. Its pressure, rho T/KELVIN with the atomic
 * mass unit, is 0.8% above the n k T with the proton mass used here.
 *
 * Derived code units: V0 = sqrt(G M_p / R_p) (so that G M_p = 1), t0 = L0/V0, P0 = rho0 V0^2, n0 = rho0/m_p,
 * T0 = m_p V0^2 / k_B. Rotating frame: Omega = sqrt(G M_star / a^3) about the star (Sect. 2.1).
 */

#include "src/Core/ProblemParams.H"
#include "src/Core/Units.H"
#include <cmath>

namespace Tulip {

struct HydrogenSetup {
    // code units
    Real L0, rho0, V0, t0, P0, n0, T0;
    // orbit
    Real M_ratio;   ///< M_star / M_p (code: G M_star, since G M_p = 1)
    Real R_orbit;   ///< a / R_p
    Real Omega;     ///< sqrt(G M_star / a^3) in code units
    // planet base (inner boundary)
    Real r_planet;   ///< radius of the inner boundary (code units)
    Real rho_planet; ///< density at r = r_planet (code units)
    Real T_planet;   ///< temperature of the planet (code units, p = rho T for the neutral gas)
    Real p_planet;   ///< pressure at r = r_planet (code units)
    Real alpha_rho;  ///< rho = rho_planet exp[alpha_rho (r_planet/r - 1)] inside the planet and in the initial atmosphere
    Real r_core;     ///< below this radius the density inside the planet is constant (code units)
    // stellar wind at the orbital distance
    Real rho_wind_a; ///< wind density at r = a (code units)
    Real v_wind;     ///< wind speed (code units)
    Real T_wind;     ///< wind temperature (code units)
    Real wind_p_factor; ///< total wind pressure (ions + electrons) = wind_p_factor rho T_wind: 2 = T_i = T_e = T_wind, 1 = n k T_wind
};

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
HydrogenSetup hydrogenSetup(const ProblemParams& p) {
    constexpr Real G = PhysicalConstants::G_cgs, MJ = PhysicalConstants::M_jup_g, mp = PhysicalConstants::m_p_cgs, kB = PhysicalConstants::k_B_cgs;
    constexpr Real AU = 1.495978707e13, Msun = 1.98847e33, yr = 3.15576e7, pi = 3.14159265358979323846;
    HydrogenSetup s;
    s.L0 = p.get("L0_cgs", 3.85e9);
    s.rho0 = p.get("rho0_cgs", 1.326e-10);
    const Real Mp = p.get("planet_mass_MJ", 0.05) * MJ;
    s.V0 = std::sqrt(G * Mp / s.L0);
    s.t0 = s.L0 / s.V0;
    s.P0 = s.rho0 * s.V0 * s.V0;
    s.n0 = s.rho0 / mp;
    s.T0 = mp * s.V0 * s.V0 / kB;

    const Real Ms = p.get("star_mass_g", 1.98e33);
    const Real a = p.get("orbit_AU", 0.045) * AU;
    s.M_ratio = Ms / Mp;
    s.R_orbit = a / s.L0;
    s.Omega = std::sqrt(G * Ms / (a * a * a)) * s.t0;

    s.r_planet = p.get("planet_radius", 1.0);
    s.rho_planet = p.get("planet_base_density", 0.15);
    s.T_planet = p.get("planet_T_K", 1100.0) / s.T0;
    s.p_planet = s.rho_planet * s.T_planet;
    s.alpha_rho = p.get("exp_decay_factor", 20.0);
    s.r_core = p.get("planet_core_radius", 0.7);

    const Real Mdot = p.get("wind_mdot_msun_yr", 1.0e-12) * Msun / yr;   // [g/s]
    const Real vw = p.get("wind_speed_kms", 400.0) * 1.0e5;               // [cm/s]
    s.rho_wind_a = Mdot / (4.0 * pi * a * a * vw) / s.rho0;
    s.v_wind = vw / s.V0;
    s.T_wind = p.get("wind_T_K", 1.5e6) / s.T0;
    s.wind_p_factor = p.get("wind_pressure_factor", 2.0);
    return s;
}

/**
 * Density of the neutral gas inside the planet (r <= r_planet), the state the inner boundary imposes at every step as in the
 * PLUTO run of Gillet et al. (2025, init.c): rho_planet exp[alpha_rho (r_planet/r - 1)], constant below r_core; the pressure is
 * rho T_planet (isothermal; PLUTO's core pressure differs below r_core, many cells away from the surface).
 */
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real hydrogenPlanetDensity(const HydrogenSetup& s, Real r) {
    const Real rr = (r > s.r_core) ? r : s.r_core;
    return s.rho_planet * std::exp(s.alpha_rho * (s.r_planet / rr - 1.0));
}

/**
 * Stellar wind at a point (x, y) of the planet-centred rotating frame (star at (-a, 0)): constant radial speed v_w from
 * the star, density rho_w (a / r)^2 from the mass-loss rate, temperature T_w, and the velocity of the rotating frame
 * subtracted, u' = u - Omega e_z x r_star (Sect. 2.2: "We corrected vx and vy to take the rotating frame into account").
 * The returned pressure is the ION pressure p_i = n_i k T_i (the electrons are a separate fluid, electron_model = evolved, and take
 * the temperature of the ions at the boundary and in the initial state). The total pressure of the fully ionized wind (x_HI = 0)
 * is wind_pressure_factor rho T_w = p_i + p_e with p_i = p_e: wind_pressure_factor = 2 (default) is the wind at T_i = T_e = T_w
 * (total 2 n k T_w); wind_pressure_factor = 1 is the total pressure n k T_w found in the PLUTO data of Gillet et al. (2025)
 * (p/rho = T_w/T0 there, i.e. T_i = T_e = T_w/2 = 7.5e5 K under 2 n k T).
 */
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void hydrogenWind(const HydrogenSetup& s, Real x, Real y, Real& rho, Real& vx, Real& vy, Real& p) {
    const Real rx = x + s.R_orbit, ry = y;
    const Real r = std::sqrt(rx * rx + ry * ry);
    rho = s.rho_wind_a * (s.R_orbit / r) * (s.R_orbit / r);
    vx = s.v_wind * rx / r + s.Omega * ry;
    vy = s.v_wind * ry / r - s.Omega * rx;
    p = 0.5 * s.wind_p_factor * rho * s.T_wind;   // ion pressure; the electrons add the same
}

} // namespace Tulip

#endif // TULIP_HYDROGEN_SETUP_H
