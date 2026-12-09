#include "src/Core/ProblemInterface.H"
#include <cmath>

namespace Tulip {

AMREX_GPU_HOST_DEVICE
void ProblemInitCell(Real x, Real y, Real z, int s,
                     SpeciesPrimitiveState& prim,
                     MagneticState& mag,
                     const ProblemParams& params) {
    amrex::ignore_unused(s, params, z);

    Real r2 = (x - 0.5) * (x - 0.5) + y * y;
    if (r2 <= 0.15 * 0.15) {
        prim.rho = 1.0;
        prim.vx = 0.0;
        prim.vy = 0.0;
        prim.vz = 0.0;
        prim.pressure = 1.0;

        mag.Bx = 0.0;
        mag.By = 0.5;
        mag.Bz = 0.0;
        mag.psi = 0.0;
    } else {
        prim.rho = 1.0;
        prim.vx = 3.0;
        prim.vy = 0.0;
        prim.vz = 0.0;
        prim.pressure = 1.0;

        mag.Bx = 0.0;
        mag.By = 0.5;
        mag.Bz = 0.0;
        mag.psi = 0.0;
    }
}

AMREX_GPU_HOST_DEVICE
bool ProblemObstacle(Real x, Real y, Real z, Real time, int s,
                     ObstacleState& obs, const ProblemParams& params) {
    amrex::ignore_unused(z, time, s, params);

    Real r2 = (x - 0.5) * (x - 0.5) + y * y;
    if (r2 <= 0.15 * 0.15) {
        obs.is_inside = true;
        obs.prim.rho = 1.0;
        obs.prim.vx = 0.0;
        obs.prim.vy = 0.0;
        obs.prim.vz = 0.0;
        obs.prim.pressure = 1.0;

        obs.mag.Bx = 0.0;
        obs.mag.By = 0.5;
        obs.mag.Bz = 0.0;
        obs.mag.psi = 0.0;
        return true;
    }
    obs.is_inside = false;
    return false;
}

AMREX_GPU_HOST_DEVICE
void ProblemUserBoundary(int idim, int side, Real x, Real y, Real z, Real time, int s,
                         SpeciesPrimitiveState& prim,
                         MagneticState& mag,
                         const ProblemParams& params) {
    amrex::ignore_unused(x, y, z, time, s, params);

    if (idim == 0 && side == 0) {
        // Inflow boundary at x = 0 (x_lo)
        prim.rho = 1.0;
        prim.vx = 3.0;
        prim.vy = 0.0;
        prim.vz = 0.0;
        prim.pressure = 1.0;

        mag.Bx = 0.0;
        mag.By = 0.5;
        mag.Bz = 0.0;
        mag.psi = 0.0;
    }
}

} // namespace Tulip
