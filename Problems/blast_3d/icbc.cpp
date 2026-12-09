/**
 * @file icbc.cpp
 * @brief Three-dimensional magnetized blast wave (Balsara & Spicer 1999, J. Comput. Phys. 149, 270; the 3D version of Gardiner &
 *        Stone 2008, J. Comput. Phys. 227, 4123, Sect. 5.5), set up as in the PLUTO test problem (Mignone et al. 2007, ApJS 170,
 *        228): p = 100 inside r0 = 0.125, p = 1 outside, rho = 1, |B| = 10.
 */
#include "src/Core/ProblemInterface.H"
#include <cmath>

namespace Tulip {

AMREX_GPU_HOST_DEVICE
void ProblemInitCell(Real x, Real y, Real z, int s,
                     SpeciesPrimitiveState& prim,
                     MagneticState& mag,
                     const ProblemParams& params) {
    amrex::ignore_unused(s, params);

    prim.rho = 1.0;
    prim.vx  = 0.0;
    prim.vy  = 0.0;
    prim.vz  = 0.0;

    Real r0 = 0.125;
    Real B0 = 10.0;
    Real inv_sqrt2 = 1.0 / std::sqrt(2.0);

#if (AMREX_SPACEDIM == 3)
    Real r = std::sqrt(x * x + y * y + z * z);
    prim.pressure = (r < r0) ? 100.0 : 1.0;

    mag.Bx  = B0 * inv_sqrt2;
    mag.By  = 0.0;
    mag.Bz  = B0 * inv_sqrt2;
    mag.psi = 0.0;
#else
    amrex::ignore_unused(z);
    Real r = std::sqrt(x * x + y * y);
    prim.pressure = (r < r0) ? 100.0 : 1.0;

    mag.Bx  = B0 * inv_sqrt2;
    mag.By  = B0 * inv_sqrt2;
    mag.Bz  = 0.0;
    mag.psi = 0.0;
#endif
}

AMREX_GPU_HOST_DEVICE
void ProblemUserBoundary(int idim, int side, Real x, Real y, Real z, Real time, int s,
                         SpeciesPrimitiveState& prim,
                         MagneticState& mag,
                         const ProblemParams& params) {
    amrex::ignore_unused(idim, side, x, y, z, time, s, prim, mag, params);
}

} // namespace Tulip
