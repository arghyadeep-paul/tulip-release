#ifndef TULIP_EQUATION_OF_STATE_H
#define TULIP_EQUATION_OF_STATE_H

/**
 * @file EquationOfState.H
 * @brief Abstract interface class for species thermodynamic Equation of State (EOS).
 * 
 * Defines the polymorphic interface required to compute thermal pressure, internal energy density,
 * acoustic sound speed, temperature, and specific heat ratio \gamma for any fluid species.
 */

#include "src/Core/Types.H"
#include <memory>

namespace Tulip {

/**
 * @class EquationOfState
 * @brief Abstract base class defining thermodynamic operations for fluid species.
 *
 * Implements thermodynamic state relationships:
 * - Thermal pressure: p = p(rho, e)
 * - Internal energy density: e = e(rho, p)
 * - Acoustic sound speed: c_s = sqrt( (dp/drho)_s ) = sqrt( gamma * p / rho )
 * - Temperature: T = (p * m_s) / (rho * k_B)
 * - Ratio of specific heats: gamma = c_p / c_v
 */
class EquationOfState {
public:
    AMREX_GPU_HOST_DEVICE
    virtual ~EquationOfState() = default;

    /**
     * @brief Computes fluid thermal pressure p from mass density rho and internal energy density e.
     * For ideal gas: p = (gamma - 1) * e.
     * @param rho Fluid mass density rho
     * @param internal_energy_density Internal thermal energy density e (energy per unit volume)
     * @return Fluid pressure p
     */
    AMREX_GPU_HOST_DEVICE
    virtual Real pressure(Real rho, Real internal_energy_density) const = 0;

    /**
     * @brief Computes internal energy density e from mass density rho and pressure p.
     * For ideal gas: e = p / (gamma - 1).
     * @param rho Fluid mass density rho
     * @param pressure Fluid pressure p
     * @return Internal energy density e
     */
    AMREX_GPU_HOST_DEVICE
    virtual Real internalEnergyDensity(Real rho, Real pressure) const = 0;

    /**
     * @brief Computes acoustic sound speed c_s = sqrt(gamma * p / rho).
     * Represents the propagation speed of isentropic compressional acoustic waves.
     * @param rho Fluid mass density rho
     * @param pressure Fluid pressure p
     * @return Sound speed c_s
     */
    AMREX_GPU_HOST_DEVICE
    virtual Real soundSpeed(Real rho, Real pressure) const = 0;

    /**
     * @brief Computes fluid temperature T = (p * m_s) / (rho * k_B).
     * Derived from the ideal gas law p = n * k_B * T where number density n = rho / m_s.
     * @param rho Fluid mass density rho
     * @param pressure Fluid pressure p
     * @param mass Species mass m_s
     * @return Temperature T
     */
    AMREX_GPU_HOST_DEVICE
    virtual Real temperature(Real rho, Real pressure, Real mass) const = 0;

    /// Returns the adiabatic index (ratio of specific heats) gamma = c_p / c_v
    AMREX_GPU_HOST_DEVICE
    virtual Real gamma() const = 0;
};

} // namespace Tulip

#endif // TULIP_EQUATION_OF_STATE_H
