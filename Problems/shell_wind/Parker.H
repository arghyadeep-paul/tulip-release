#ifndef SHELL_WIND_PARKER_H
#define SHELL_WIND_PARKER_H
/**
 * @file Parker.H (shell_wind)
 * @brief Transonic polytropic wind (Parker 1960, ApJ 132, 821, doi:10.1086/146985).
 *
 * p = K rho^gamma, gravity GM / r^2. Units of the solution: r0 (base radius), rho0 (base density), c0^2 = GM / (lambda r0) (base
 * sound speed squared). Steady flow conserves F = rho u r^2 and the Bernoulli sum B = u^2 / 2 + c^2 / (gamma - 1) - GM / r, with
 * c^2 = c0^2 (rho / rho0)^(gamma - 1). The transonic solution passes the sonic point r_s where u = c = c_s, c_s^2 = GM / (2 r_s);
 * its base speed is subsonic (the other root of the conditions has a supersonic base and is not used). parkerSonic returns false
 * where no such solution exists (it needs 1 < gamma < 3/2).
 */
#include "src/Core/Types.H"
#include <cmath>

namespace Tulip {

struct ParkerWind {
    Real lam{5.0}, gamma{1.1};   ///< GM / (r0 c0^2), adiabatic index (dimensionless solution)
    Real x{0.0};                 ///< c_s^2 / c0^2
    Real rs{0.0}, F{0.0}, B{0.0};///< sonic radius / r0, rho u r^2 / (rho0 c0 r0^2), Bernoulli / c0^2
};

/// Residual of the sonic conditions for x = c_s^2 / c0^2 (units r0, c0, rho0: GM = lam)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real parkerResidual(Real x, Real lam, Real g) {
    const Real rs = lam / (2.0 * x), rhos = std::pow(x, 1.0 / (g - 1.0)), F = rhos * std::sqrt(x) * rs * rs;
    const Real Bs = x * (0.5 + 1.0 / (g - 1.0)) - lam / rs;
    const Real B0 = 0.5 * F * F + 1.0 / (g - 1.0) - lam;
    return Bs - B0;
}

/// The transonic solution with a subsonic base: the root of parkerResidual with the largest r_s (smallest x) below the
/// sonic base (F < 1), by a scan in log x and bisection. Returns false if there is none.
AMREX_GPU_HOST_DEVICE inline bool parkerSonic(Real lam, Real g, ParkerWind& w) {
    w.lam = lam; w.gamma = g;
    const int n = 2000;
    Real x0 = 1.0e-8, f0 = parkerResidual(x0, lam, g);
    for (int i = 1; i <= n; ++i) {
        const Real x1 = std::pow(10.0, -8.0 + 8.0 * i / n), f1 = parkerResidual(x1, lam, g);
        if ((f0 < 0.0) != (f1 < 0.0)) {
            Real a = x0, b = x1, fa = f0;
            for (int it = 0; it < 200; ++it) {
                const Real m = 0.5 * (a + b), fm = parkerResidual(m, lam, g);
                if ((fm < 0.0) == (fa < 0.0)) { a = m; fa = fm; } else { b = m; }
            }
            const Real x = 0.5 * (a + b), rs = lam / (2.0 * x), F = std::pow(x, 1.0 / (g - 1.0)) * std::sqrt(x) * rs * rs;
            if (F < 1.0) {   // subsonic base (u0 / c0 = F)
                w.x = x; w.rs = rs; w.F = F; w.B = 0.5 * F * F + 1.0 / (g - 1.0) - lam;
                return true;
            }
        }
        x0 = x1; f0 = f1;
    }
    return false;
}

/// Density / rho0 of the wind at r / r0 (subsonic branch inside r_s, supersonic outside), by bisection in log rho
AMREX_GPU_HOST_DEVICE inline Real parkerDensity(const ParkerWind& w, Real r) {
    const Real g = w.gamma, gm1 = g - 1.0;
    auto f = [&](Real rho) { const Real u = w.F / (rho * r * r); return 0.5 * u * u + std::pow(rho, gm1) / gm1 - w.lam / r - w.B; };
    // the minimum of f in rho: u = c, rho*^(gamma + 1) = F^2 / r^4
    const Real rstar = std::pow(w.F * w.F / (r * r * r * r), 1.0 / (g + 1.0));
    const bool sub = (r < w.rs);
    Real a = std::log(rstar), b = sub ? std::log(rstar) + 80.0 : std::log(rstar) - 80.0;
    // f(rstar) <= 0 (0 at the sonic point); bisection between rstar and the far end (f > 0 there)
    for (int it = 0; it < 200; ++it) {
        const Real m = 0.5 * (a + b);
        if (f(std::exp(m)) <= 0.0) a = m; else b = m;
    }
    return std::exp(0.5 * (a + b));
}

} // namespace Tulip
#endif
