#ifndef SHELL_WIND_WIND_H
#define SHELL_WIND_WIND_H
/**
 * @file Wind.H (shell_wind)
 * @brief Tabulated steady wind (Parker.H) and the dipole. Units: base radius, base density and base sound speed are 1.
 */
#include "src/Core/ProblemInterface.H"
#include "Parker.H"

namespace ShellWind {

using amrex::Real;

struct Wind {
    static constexpr int kN = 8192;
    static constexpr Real kR0 = 0.6, kRatio = 5.0e-4;   ///< table points r = kR0 exp(i kRatio), up to r ~ 36
    Tulip::ParkerWind w;
    Real gamma{1.02}, gm{9.0}, dipole{0.0};
    const Real* lnrho{nullptr};

    /// Density and radial velocity of the field-free steady wind; below kR0 (deep inside the planet) the state at kR0
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void state(Real r, Real& rho, Real& u, Real& p) const {
        r = amrex::max(r, kR0);
        const Real y = std::log(r / kR0) / kRatio;
        const int i = amrex::max(0, amrex::min(kN - 2, static_cast<int>(y)));
        const Real f = y - i;
        rho = std::exp((1.0 - f) * lnrho[i] + f * lnrho[i + 1]);
        u = w.F / (rho * r * r);
        p = std::pow(rho, gamma) / gamma;
    }
};

} // namespace ShellWind
#endif
