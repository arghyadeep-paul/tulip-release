#ifndef TULIP_ELECTRON_PRESSURE_H
#define TULIP_ELECTRON_PRESSURE_H

#pragma once

/**
 * @file ElectronPressure.H
 * @brief Thermodynamics of the electron fluid: entropy density S_e <-> pressure p_e <-> energy density e_e.
 *
 * Electrons are not a species of the registry. They are the massless, quasi-neutral closure fluid of the
 * ion plasma, with number density n_e = sum_s Z_s n_s = sum_s (Z_s / m_s) rho_s and bulk velocity u_+ (no current
 * perpendicular to the plasma flow at the order of the model). TULIP never resolves their dynamics: there is
 * no electron momentum equation, no electron thermal speed, no electron gyro- or plasma frequency. The only
 * electron variable that is evolved is the electron entropy density
 *
 *      S_e = p_e n_e^(1 - gamma_e) = K_e n_e ,     K_e = p_e / n_e^gamma_e ,
 *
 * which is advected with the electron number flux and obeys, for adiabatic electrons,
 *
 *      d_t S_e + div( K_e F_ne ) = 0 ,    F_ne = n_e u_+ .
 *
 * Heating Q_e adds (gamma_e - 1) n_e^(1 - gamma_e) Q_e to d_t S_e. The thermal energy density and the pressure follow
 * from S_e and the instantaneous n_e,
 *
 *      p_e = S_e n_e^(gamma_e - 1) ,       e_e = p_e / (gamma_e - 1) .
 *
 * Because S_e is evolved and e_e derived, the electron pressure is positive by construction (it cannot be
 * driven negative by a numerical truncation error), a uniform K_e stays exactly uniform, and no
 * non-conservative p_e div(u) term has to be discretized. All functions are valid where n_e > 0; for n_e = 0
 * (no charged species) every electron quantity is 0 (an exact test, not a threshold).
 *
 * References:
 *   Ressler, Tchekhovskoy, Quataert, Chandra & Gammie (2015), MNRAS 454, 1848: evolving the electron entropy instead of an
 *     electron energy equation.
 *   Pannekoek (1922), Bull. Astron. Inst. Netherlands 1, 107; Rosseland (1924), MNRAS 84, 720: the ambipolar electric field.
 */

#include "src/Core/Types.H"
#include "src/Core/Floors.H"

#include <AMReX_GpuQualifiers.H>
#include <AMReX_Extension.H>
#include <cmath>

namespace Tulip {

/// Electron model of a simulation (PhysicsConfig::electron_model, set in ProblemSetupPhysics; fixed at build time)
enum class ElectronModel {
    None,             ///< no electron pressure: no ambipolar force, no electron energy (default)
    Evolved,          ///< electron entropy evolved, ambipolar force -f_s grad(p_e), electron enthalpy in the total energy
    EqualTemperature  ///< T_e = T_i: every charged fluid carries its electrons, p_s = (1 + Z_s) n_s T; no electron variable
};

/// Electron pressure p_e = S_e n_e^(gamma_e - 1) (0 if n_e = 0)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real electronPressureFromEntropy(Real S_e, Real n_e, Real gamma_e) {
    return (n_e > Real(0.0)) ? S_e * std::pow(n_e, gamma_e - Real(1.0)) : Real(0.0);
}

/// Electron entropy density S_e = p_e n_e^(1 - gamma_e) (0 if n_e = 0)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real electronEntropyFromPressure(Real p_e, Real n_e, Real gamma_e) {
    return (n_e > Real(0.0)) ? p_e * std::pow(n_e, Real(1.0) - gamma_e) : Real(0.0);
}

/// Electron thermal energy density e_e = p_e / (gamma_e - 1)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real electronEnergyFromEntropy(Real S_e, Real n_e, Real gamma_e) {
    return electronPressureFromEntropy(S_e, n_e, gamma_e) / (gamma_e - Real(1.0));
}

/// Electron entropy density from the thermal energy density, S_e = (gamma_e - 1) e_e n_e^(1 - gamma_e)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real electronEntropyFromEnergy(Real e_e, Real n_e, Real gamma_e) {
    return electronEntropyFromPressure((gamma_e - Real(1.0)) * e_e, n_e, gamma_e);
}

/// Positivity repair of the electron entropy: p_e <= 0 where n_e > 0 is replaced by POSITIVITY_FLOOR (Floors.H).
/// Returns the repaired S_e; `repaired` is set to true if the value was changed.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real repairElectronEntropy(Real S_e, Real n_e, Real gamma_e, bool& repaired) {
    repaired = false;
    if (!(n_e > Real(0.0))) return Real(0.0);
    if (S_e <= Real(0.0)) {
        repaired = true;
        return electronEntropyFromPressure(POSITIVITY_FLOOR, n_e, gamma_e);
    }
    return S_e;
}

} // namespace Tulip

#endif // TULIP_ELECTRON_PRESSURE_H
