#ifndef TULIP_UNITS_H
#define TULIP_UNITS_H

/**
 * @file Units.H
 * @brief Physical constants (CGS and SI, CODATA 2018), astronomical standards, and the optional unit-conversion helper
 *        CodeUnits.
 *
 * EVERYTHING INSIDE src/ IS IN CODE UNITS: the solver, the engines and the hooks never see a physical unit. The user converts
 * physical inputs to code units in the problem directory (initial state, rates, cross sections, ...). CodeUnits is a helper
 * that the problem may use for this; the core does not use it, does not store it and does not know which one a problem has.
 *
 * References:
 *   Tiesinga, Mohr, Newell & Taylor (2021), Rev. Mod. Phys. 93, 025010: CODATA 2018 recommended values.
 *   Prsa, Harmanec, Torres, et al. (2016), AJ 152, 41: IAU 2015 Resolution B3 nominal solar and planetary values (R_sun,
 *     R_jup, R_earth; the masses are the nominal GM divided by G).
 *   IAU 2012 Resolution B2: the astronomical unit, 149 597 870 700 m (exact). Year: Julian year, 365.25 d.
 */

#include "src/Core/Types.H"

namespace Tulip {

/**
 * @struct PhysicalConstants
 * @brief Fundamental physical constants in CGS and SI units (CODATA 2018).
 */
struct PhysicalConstants {
    // Universal Constants (CGS)
    static constexpr Real k_B_cgs     = 1.380649e-16;      ///< Boltzmann constant [erg / K]
    static constexpr Real m_u_cgs     = 1.6605390666e-24;  ///< Atomic mass unit [g]
    static constexpr Real m_p_cgs     = 1.67262192369e-24; ///< Proton mass [g]
    static constexpr Real m_e_cgs     = 9.1093837015e-28;  ///< Electron mass [g]
    static constexpr Real c_cgs       = 2.99792458e10;     ///< Speed of light in vacuum [cm / s]
    static constexpr Real G_cgs       = 6.67430e-8;        ///< Newton gravitational constant [cm^3 / (g * s^2)]
    static constexpr Real q_e_cgs     = 4.80320471e-10;    ///< Elementary charge [statC / esu]
    static constexpr Real eV_to_erg   = 1.602176634e-12;   ///< 1 eV in ergs [erg]
    static constexpr Real eV_to_Joule = 1.602176634e-19;   ///< 1 eV in Joules [J]
    static constexpr Real h_cgs       = 6.62607015e-27;    ///< Planck constant [erg s] (exact, SI 2019)
    static constexpr Real a0_cgs      = 5.29177210903e-9;  ///< Bohr radius [cm] (CODATA 2018)
    static constexpr Real alpha_fs    = 7.2973525693e-3;   ///< fine-structure constant (CODATA 2018)
    static constexpr Real Ry_eV       = 13.605693122994;   ///< Rydberg energy R_inf h c [eV] (CODATA 2018)
    static constexpr Real au_cm       = 1.495978707e13;    ///< astronomical unit [cm] (IAU 2012 Resolution B2, exact)
    static constexpr Real atm_cgs     = 1.01325e6;         ///< standard atmosphere [dyn cm^-2] (exact)

    // Universal Constants (SI)
    static constexpr Real k_B_SI      = 1.380649e-23;      ///< Boltzmann constant [J / K]
    static constexpr Real m_u_SI      = 1.6605390666e-27;  ///< Atomic mass unit [kg]
    static constexpr Real c_SI        = 2.99792458e8;      ///< Speed of light [m / s]
    static constexpr Real G_SI        = 6.67430e-11;       ///< Gravitational constant [m^3 / (kg * s^2)]
    static constexpr Real mu_0_SI     = 1.25663706212e-6;  ///< Magnetic permeability of vacuum mu_0 [N / A^2 = H / m] (4*pi*1e-7)

    // Astronomical Standards (CGS)
    static constexpr Real R_sun_cm    = 6.957e10;          ///< Solar radius [cm]
    static constexpr Real M_sun_g     = 1.9884e33;         ///< Solar mass [g]
    static constexpr Real R_jup_cm    = 7.1492e9;          ///< Jupiter equatorial radius [cm]
    static constexpr Real M_jup_g     = 1.89813e30;        ///< Jupiter mass [g]
    static constexpr Real R_earth_cm  = 6.3781e8;          ///< Earth equatorial radius [cm]
    static constexpr Real M_earth_g   = 5.9722e27;         ///< Earth mass [g]
    static constexpr Real AU_cm       = 1.495978707e13;    ///< Astronomical Unit [cm]
    static constexpr Real yr_s        = 3.15576e7;         ///< Year [s]
    static constexpr Real Gyr_s       = 3.15576e16;        ///< Gigayear [s]
};

/**
 * @class CodeUnits
 * @brief Conversion between CGS quantities and code units, for the use of the problem.
 *
 * Three base scales and a mass unit define the code units: length L0 [cm], mass density rho0 [g cm^-3], velocity v0 [cm s^-1]
 * and the mass m_unit [g] of a particle whose code mass is 1 (usually m_p or m_u). Everything else follows:
 *
 *   n0 = rho0 / m_unit      number density      [cm^-3]
 *   t0 = L0 / v0            time                [s]
 *   P0 = rho0 v0^2          pressure and energy density [erg cm^-3 = dyn cm^-2]
 *   e0 = m_unit v0^2        energy per particle [erg]
 *   T0 = e0 / k_B           temperature (k_B = 1 in code units: T_code = k_B T / e0) [K]
 *
 * and, for the quantities that enter hooks:
 *
 *   cross section        sigma_code = sigma_cm2 n0 L0                 (an optical depth n sigma L is invariant)
 *   photon flux          F_code = F_cgs / (n0 v0)                     (photons cm^-2 s^-1)
 *   volumetric rate      R_code = R_cgs t0 / n0                       (events cm^-3 s^-1)
 *   rate coefficient     k_code = k_cgs n0 t0                         (cm^3 s^-1, for a rate k n_a n_b)
 *   cooling rate         Lambda_code = Lambda_cgs t0 / P0             (erg cm^-3 s^-1)
 *   energy per particle  E_code = E_eV 1.602e-12 / e0
 *
 * Header only, no state besides the four scales. Example (physics.cpp):
 *     const CodeUnits u(3.85e9, 1.326e-10, 1.28e6, PhysicalConstants::m_p_cgs);
 *     chem.setSpectrum({u.energyEV(20.0)}, {u.photonFlux(1.0e13)});
 */
class CodeUnits {
public:
    CodeUnits(Real L0_cm, Real rho0_g_cm3, Real v0_cm_s, Real mass_unit_g = PhysicalConstants::m_u_cgs)
        : m_L0(L0_cm), m_rho0(rho0_g_cm3), m_v0(v0_cm_s), m_mass(mass_unit_g) {}

    // scales
    Real L0() const { return m_L0; }                         ///< length [cm]
    Real rho0() const { return m_rho0; }                     ///< mass density [g cm^-3]
    Real v0() const { return m_v0; }                         ///< velocity [cm s^-1]
    Real massUnit() const { return m_mass; }                 ///< mass of a code-mass-1 particle [g]
    Real n0() const { return m_rho0 / m_mass; }              ///< number density [cm^-3]
    Real t0() const { return m_L0 / m_v0; }                  ///< time [s]
    Real P0() const { return m_rho0 * m_v0 * m_v0; }         ///< pressure / energy density [erg cm^-3]
    Real e0() const { return m_mass * m_v0 * m_v0; }         ///< energy per particle [erg]
    Real T0() const { return e0() / PhysicalConstants::k_B_cgs; }   ///< temperature [K]

    // physical -> code
    Real length(Real cm) const { return cm / m_L0; }
    Real time(Real s) const { return s / t0(); }
    Real velocity(Real cm_s) const { return cm_s / m_v0; }
    Real density(Real g_cm3) const { return g_cm3 / m_rho0; }
    Real numberDensity(Real cm3_inv) const { return cm3_inv / n0(); }
    Real pressure(Real dyn_cm2) const { return dyn_cm2 / P0(); }
    Real temperature(Real kelvin) const { return kelvin / T0(); }
    Real energyErg(Real erg) const { return erg / e0(); }                       ///< energy per particle
    Real energyEV(Real eV) const { return eV * PhysicalConstants::eV_to_erg / e0(); }   ///< energy per particle
    Real crossSection(Real cm2) const { return cm2 * n0() * m_L0; }
    Real photonFlux(Real photons_cm2_s) const { return photons_cm2_s / (n0() * m_v0); }
    Real volumetricRate(Real events_cm3_s) const { return events_cm3_s * t0() / n0(); }
    Real rateCoefficient(Real cm3_s) const { return cm3_s * n0() * t0(); }
    Real coolingRate(Real erg_cm3_s) const { return erg_cm3_s * t0() / P0(); }
    Real speedOfLight() const { return PhysicalConstants::c_cgs / m_v0; }

    // code -> physical
    Real lengthCm(Real code) const { return code * m_L0; }
    Real timeS(Real code) const { return code * t0(); }
    Real velocityCmS(Real code) const { return code * m_v0; }
    Real densityGCm3(Real code) const { return code * m_rho0; }
    Real temperatureK(Real code) const { return code * T0(); }
    Real energyEVFromCode(Real code) const { return code * e0() / PhysicalConstants::eV_to_erg; }

private:
    Real m_L0, m_rho0, m_v0, m_mass;
};

} // namespace Tulip

#endif // TULIP_UNITS_H
