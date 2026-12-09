/**
 * @file icbc.cpp
 * @brief Orszag-Tang vortex (Orszag & Tang 1979, J. Fluid Mech. 90, 129) with the normalization of Toth & Odstrcil (1996,
 *        J. Comput. Phys. 128, 82): rho = 25/9, p = 5/3, v = (-sin y, sin x), B = (-sin y, sin 2x) in [0, 2 pi]^2. The 3D build
 *        uses the three-dimensional version of Mignone, Tzeferacos & Bodo (2010, J. Comput. Phys. 229, 5896), as in PLUTO.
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

    prim.rho = 25.0 / 9.0;
    prim.pressure = 5.0 / 3.0;

#if (AMREX_SPACEDIM == 3)
    Real c0 = 0.8;
    prim.vx = 0.0;
    prim.vy = -std::sin(z);
    prim.vz =  std::sin(y);

    mag.Bx  = c0 * ( std::sin(y) + std::sin(z));
    mag.By  = c0 * (-2.0 * std::sin(2.0 * z) + std::sin(x));
    mag.Bz  = c0 * ( std::sin(x) + std::sin(y));
    mag.psi = 0.0;
#else
    amrex::ignore_unused(z);
    prim.vx = -std::sin(y);
    prim.vy =  std::sin(x);
    prim.vz = 0.0;

    mag.Bx  = -std::sin(y);
    mag.By  =  std::sin(2.0 * x);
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
