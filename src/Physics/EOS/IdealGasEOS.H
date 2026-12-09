#ifndef TULIP_IDEAL_GAS_EOS_H
#define TULIP_IDEAL_GAS_EOS_H

/**
 * @file IdealGasEOS.H
 * @brief Ideal gas thermodynamic Equation of State implementation.
 * 
 * Implements the standard ideal gas laws:
 * - Pressure: \f$ p = (\gamma - 1) e \f$
 * - Internal energy density: \f$ e = \frac{p}{\gamma - 1} \f$
 * - Sound speed: \f$ c_s = \sqrt{\frac{\gamma p}{\rho}} \f$
 * - Temperature: \f$ T = \frac{p m}{\rho k_B} \f$ (assuming normalized \f$ k_B = 1 \f$)
 */

#include "src/Physics/EOS/EquationOfState.H"
#include <cmath>

namespace Tulip {

/**
 * @class IdealGasEOS
 * @brief Ideal gas EOS implementation subclassing EquationOfState.
 */
class IdealGasEOS : public EquationOfState {
public:
    /**
     * @brief Constructs an IdealGasEOS with specified ratio of specific heats \gamma.
     * @param gamma_val Ratio of specific heats \gamma (default = 5/3 for monoatomic gas).
     */
    AMREX_GPU_HOST_DEVICE
    explicit IdealGasEOS(Real gamma_val = 5.0 / 3.0) : m_gamma(gamma_val) {}

    AMREX_GPU_HOST_DEVICE
    virtual ~IdealGasEOS() override = default;

    /// Computes pressure p = (\gamma - 1) * e
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    Real pressure(Real rho, Real internal_energy_density) const override {
        // In an ideal polytropic gas, pressure depends purely on internal energy density e
        amrex::ignore_unused(rho);
        return (m_gamma - 1.0) * internal_energy_density;
    }

    /// Computes internal energy density e = p / (\gamma - 1)
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    Real internalEnergyDensity(Real rho, Real pressure) const override {
        // Invert ideal gas law to obtain thermal energy per unit volume from pressure
        amrex::ignore_unused(rho);
        return pressure / (m_gamma - 1.0);
    }

    /// Computes acoustic sound speed c_s = \sqrt{\gamma p / \rho}
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    Real soundSpeed(Real rho, Real pressure) const override {
        // Protect against unphysical zero or negative density/pressure
        if (rho <= 0.0 || pressure <= 0.0) return 0.0;
        // Standard acoustic speed of sound in an ideal gas
        return std::sqrt(m_gamma * pressure / rho);
    }

    /// Computes fluid temperature T = (p * mass) / rho
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    Real temperature(Real rho, Real pressure, Real mass) const override {
        // Protect against evacuated vacuum cells
        if (rho <= 0.0 || pressure <= 0.0) return 0.0;
        // Thermal temperature T = (p * m) / (rho * k_B) with code units normalized such that k_B = 1
        return (pressure * mass) / rho;
    }

    /// Returns specific heat ratio \gamma
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    Real gamma() const override {
        // Ratio of specific heats C_p / C_v
        return m_gamma;
    }

private:
    Real m_gamma{5.0 / 3.0}; ///< Specific heat ratio \gamma (default 5/3)
};

} // namespace Tulip

#endif // TULIP_IDEAL_GAS_EOS_H
