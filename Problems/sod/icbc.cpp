/**
 * @file icbc.cpp
 * @brief MHD shock tube of Brio & Wu (1988, J. Comput. Phys. 75, 400): gamma = 2, B_x = 0.75, (rho, p, B_y) = (1, 1, 1) for
 *        x < 0.5 and (0.125, 0.1, -1) elsewhere (the densities and pressures of the Sod (1978, J. Comput. Phys. 27, 1) tube).
 *        Its compound wave has no unique exact solution (Torrilhon 2003, J. Comput. Phys. 192, 73).
 */
#include "src/Core/ProblemInterface.H"

namespace Tulip {

AMREX_GPU_HOST_DEVICE
void ProblemInitCell(Real x, Real y, Real z, int s,
                     SpeciesPrimitiveState& prim,
                     MagneticState& mag,
                     const ProblemParams& params) {
    amrex::ignore_unused(y, z, s, params);

    prim.vx = 0.0;
    prim.vy = 0.0;
    prim.vz = 0.0;

    mag.Bx  = 0.75;
    mag.Bz  = 0.0;
    mag.psi = 0.0;

    if (x < 0.5) {
        prim.rho = 1.0;
        prim.pressure = 1.0;
        mag.By = 1.0;
    } else {
        prim.rho = 0.125;
        prim.pressure = 0.1;
        mag.By = -1.0;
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
