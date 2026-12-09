/**
 * @file icbc.cpp
 * @brief Static gas, disc-shaped immersed body and box-wise refinement for the shadow verification.
 */

#include "src/Core/ProblemInterface.H"
#include <cmath>

namespace Tulip {

AMREX_GPU_HOST_DEVICE
void ProblemInitCell(Real x, Real y, Real z, int s, SpeciesPrimitiveState& prim, MagneticState& mag,
                     const ProblemParams& params) {
    amrex::ignore_unused(x, y, z);
    const Real rho0 = params.get("rho0", 1.0);
    const Real p0 = params.get("p0", 0.1);
    mag.Bx = 0.0; mag.By = 0.0; mag.Bz = 0.0; mag.psi = 0.0;
    const Real trace = 1.0e-5;
    prim.vx = 0.0; prim.vy = 0.0; prim.vz = 0.0;
    prim.rho = (s == 0) ? trace : rho0 - trace;
    prim.pressure = p0 * prim.rho / rho0;
}

// Opaque disc of radius disc_radius at (disc_x, disc_y); the surface state equals the ambient state
AMREX_GPU_HOST_DEVICE
bool ProblemObstacle(Real x, Real y, Real z, Real time, int s, ObstacleState& obs, const ProblemParams& params) {
    amrex::ignore_unused(z, time);
    const Real dx = x - params.get("disc_x", 1.0);
    const Real dy = y - params.get("disc_y", 1.0);
    if (dx * dx + dy * dy <= params.get("disc_radius", 0.15) * params.get("disc_radius", 0.15)) {
        obs.is_inside = true;
        obs.normal = Vector3{1.0, 0.0, 0.0};
        MagneticState m; SpeciesPrimitiveState p;
        ProblemInitCell(0.0, 0.0, 0.0, s, p, m, params);
        obs.prim = p;
        obs.mag = m;
        return true;
    }
    obs.is_inside = false;
    return false;
}

// Level 0 tags a box around the disc and a box downstream; level 1 tags a tight box around the disc only,
// so the downstream box is refined once and the disc twice.
AMREX_GPU_HOST_DEVICE
bool ProblemTagCell(int lev, Real x, Real y, Real z, const amrex::Array4<const Real>& cons,
                    int i, int j, int k, const ProblemParams& params) {
    amrex::ignore_unused(z, cons, i, j, k);
    auto inBox = [&](const char* kx0, const char* kx1, const char* ky0, const char* ky1) {
        return x >= params.get(kx0) && x <= params.get(kx1) && y >= params.get(ky0) && y <= params.get(ky1);
    };
    if (lev == 0) {
        return inBox("tag0_x0", "tag0_x1", "tag0_y0", "tag0_y1") || inBox("tag_down_x0", "tag_down_x1", "tag_down_y0", "tag_down_y1");
    }
    if (lev == 1) {
        return inBox("tag1_x0", "tag1_x1", "tag1_y0", "tag1_y1");
    }
    return false;
}

} // namespace Tulip
