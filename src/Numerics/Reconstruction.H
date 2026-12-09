#ifndef TULIP_RECONSTRUCTION_H
#define TULIP_RECONSTRUCTION_H

/**
 * @file Reconstruction.H
 * @brief High-resolution TVD spatial reconstruction and slope limiter utilities.
 * 
 * Provides the `LimiterType` enum (Minmod, VanLeer, MC) and the `SlopeLimiter` class with the GPU-launchable TVD
 * limiters used by the piecewise-linear (PLM) reconstruction of AmrMultifluidSolver.
 *
 * References:
 *   van Leer (1979), J. Comput. Phys. 32, 101: piecewise-linear (MUSCL) reconstruction.
 *   Roe (1986), Annu. Rev. Fluid Mech. 18, 337: minmod limiter.
 *   van Leer (1974), J. Comput. Phys. 14, 361: van Leer (harmonic) limiter.
 *   van Leer (1977), J. Comput. Phys. 23, 276: monotonized central (MC) limiter.
 */

#include "src/Core/Types.H"
#include <algorithm>
#include <cmath>

namespace Tulip {

/// tulip.boundary_slopes (read with the run parameters, SolverRuntimeParameters.cpp; used by the face fluxes, SolverRHS.cpp and
/// SolverDetail.H boundaryAwareFaceStates): second-order reconstruction at reflective and zero-gradient domain boundaries. Host only.
inline bool g_boundary_slopes = false;

/// Enumeration of supported Total Variation Diminishing (TVD) slope limiters
enum class LimiterType { Minmod, VanLeer, MC };

/**
 * @class SlopeLimiter
 * @brief Provides static GPU-launchable slope limiter formulas.
 */
class SlopeLimiter {
public:
    /// Minmod limiter: selects the slope with minimum absolute value if both have the same sign, else 0:
    /// phi(a, b) = sign(a) * max(0, min(|a|, b * sign(a)))
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    static Real minmod(Real a, Real b) {
        if (a * b <= 0.0) return 0.0;
        return (std::abs(a) < std::abs(b)) ? a : b;
    }

    /// Van Leer limiter: harmonic mean of forward/backward slopes 2ab / (a + b) if both have same sign:
    /// Equivalent to Sweby flux limiter phi(theta) = 2*theta / (1 + theta) for theta = a / b
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    static Real vanLeer(Real a, Real b) {
        if (a * b <= 0.0) return 0.0;
        return (2.0 * a * b) / (a + b);
    }

    /// Monotonized Central (MC) limiter:
    /// phi(a, b) = sign(a) * min(2|a|, 2|b|, (|a| + |b|) / 2)
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    static Real mc(Real a, Real b) {
        if (a * b <= 0.0) return 0.0;
        Real c = 2.0 * std::min(std::abs(a), std::abs(b));
        Real avg = 0.5 * (std::abs(a) + std::abs(b));
        Real lim = std::min(c, avg);
        return (a > 0.0) ? lim : -lim;
    }

    /// Master slope limit dispatcher evaluating left (dL) and right (dR) cell differences (VanLeer by default)
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    static Real limit(Real dL, Real dR, LimiterType type = LimiterType::VanLeer) {
        switch (type) {
            case LimiterType::Minmod:
                return minmod(dL, dR);
            case LimiterType::MC:
                return mc(dL, dR);
            case LimiterType::VanLeer:
            default:
                return vanLeer(dL, dR);
        }
    }
};

} // namespace Tulip

#endif // TULIP_RECONSTRUCTION_H
