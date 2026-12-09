/**
 * @file icbc.cpp
 * @brief Advection of a weak magnetic field loop (Gardiner & Stone 2005, J. Comput. Phys. 205, 509): A_z = A0 (R - r) for r < R,
 *        A0 = 1e-3, R = 0.3, carried by the uniform flow (2, 1) across the periodic box.
 */
#include "src/Core/ProblemInterface.H"
#include <cmath>

namespace Tulip {

AMREX_GPU_HOST_DEVICE
void ProblemInitCell(Real x, Real y, Real z, int s,
                     SpeciesPrimitiveState& prim,
                     MagneticState& mag,
                     const ProblemParams& params) {
    amrex::ignore_unused(z, s, params);

    prim.rho = 1.0;
    prim.pressure = 1.0;
    prim.vx = 2.0;
    prim.vy = 1.0;
    prim.vz = 0.0;

    Real A0 = 1.0e-3;
    Real R  = 0.3;
    Real r = std::sqrt(x * x + y * y);

    mag.psi = 0.0;
    mag.Bz  = 0.0;

    if (r > 0.0 && r <= R) {
        mag.Bx = -A0 * (y / r);
        mag.By =  A0 * (x / r);
    } else {
        mag.Bx = 0.0;
        mag.By = 0.0;
    }
}

AMREX_GPU_HOST_DEVICE
void ProblemUserBoundary(int idim, int side, Real x, Real y, Real z, Real time, int s,
                         SpeciesPrimitiveState& prim,
                         MagneticState& mag,
                         const ProblemParams& params) {
    amrex::ignore_unused(idim, side, x, y, z, time, s, prim, mag, params);
}

} // namespace Tulip
