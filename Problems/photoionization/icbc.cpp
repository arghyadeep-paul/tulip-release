/**
 * @file icbc.cpp
 * @brief Initial conditions and cell-level routines for Photoionization benchmark.
 */

#include "src/Core/ProblemInterface.H"
#include <cmath>

namespace Tulip {

AMREX_GPU_HOST_DEVICE
void ProblemInitCell(Real x, Real y, Real z, int s,
                     SpeciesPrimitiveState& prim,
                     MagneticState& mag,
                     const ProblemParams& params) {
    amrex::ignore_unused(x, y, z);

    Real rho_n0 = params.get("rho_n0", 1.0);
    Real p0     = params.get("p0", 0.1);

    mag.Bx  = 0.0;
    mag.By  = 0.0;
    mag.Bz  = 0.0;
    mag.psi = 0.0;

    Real trace_rho = 1.0e-5;
    if (s == 0) {
        // Trace ion fluid H+
        prim.rho      = trace_rho;
        prim.vx       = 0.0;
        prim.vy       = 0.0;
        prim.vz       = 0.0;
        prim.pressure = p0 * (trace_rho / rho_n0);
    } else {
        // Neutral fluid H
        prim.rho      = rho_n0 - trace_rho;
        prim.vx       = 0.0;
        prim.vy       = 0.0;
        prim.vz       = 0.0;
        prim.pressure = p0;
    }
}

AMREX_GPU_HOST_DEVICE
bool ProblemTagCell(int lev, Real x, Real y, Real z,
                    const amrex::Array4<const Real>& cons,
                    int i, int j, int k, const ProblemParams& params) {
    amrex::ignore_unused(z, cons, i, j, k);

    int max_tag_lev = static_cast<int>(params.get("amr_level_lock", 1.0));
    if (lev < max_tag_lev) {
        Real hw = params.get("amr_box_half_width", 0.5);
        if (std::abs(x) <= hw && std::abs(y) <= hw) {
            return true;
        }
    }
    return false;
}

} // namespace Tulip
