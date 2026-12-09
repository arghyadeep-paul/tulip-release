/**
 * @file icbc.cpp
 * @brief Problem initial conditions, boundary conditions, and geometric hooks template.
 *
 * All functions execute on GPU device kernels (AMREX_GPU_HOST_DEVICE).
 */

#include "src/Core/ProblemInterface.H"
#include "Config.H"
#include <cmath>

namespace Tulip {

// =============================================================================
// 1. Initial Conditions (Required)
// =============================================================================
/**
 * @brief Evaluates initial primitive variables and magnetic field for species s at cell (x, y, z).
 * 
 * @param x, y, z Spatial cell coordinates (dimensionless code units)
 * @param s       Species index (0 to num_species - 1)
 * @param[out] prim Primitive state (rho, vx, vy, vz, pressure)
 * @param[out] mag  Magnetic field (Bx, By, Bz, psi)
 * @param params  Runtime problem parameters parsed from [problem] section of tulip.params
 */
AMREX_GPU_HOST_DEVICE
void ProblemInitCell(Real x, Real y, Real z, int s,
                     SpeciesPrimitiveState& prim,
                     MagneticState& mag,
                     const ProblemParams& params) {
    amrex::ignore_unused(z);

    // Read problem parameters with fallback defaults
    Real rho_0 = params.get("rho_0", 1.0);
    Real p_0   = params.get("p_0", 1.0);
    Real B0    = params.get("B0", 0.0);

    // Initial magnetic field
    mag.Bx  = B0;
    mag.By  = 0.0;
    mag.Bz  = 0.0;
    mag.psi = 0.0;

    // Initial fluid state for species s
    if (s == 0) {
        // Species 0 (e.g. ionized fluid or background gas)
        prim.rho      = rho_0;
        prim.vx       = 0.0;
        prim.vy       = 0.0;
        prim.vz       = 0.0;
        prim.pressure = p_0;
    } else {
        // Species 1 (e.g. neutral fluid or trace component)
        prim.rho      = 0.1 * rho_0;
        prim.vx       = 0.0;
        prim.vy       = 0.0;
        prim.vz       = 0.0;
        prim.pressure = 0.1 * p_0;
    }
}

// =============================================================================
// 2. User-Defined Boundary Conditions (Optional: enabled when bc_* = userdef)
// =============================================================================
AMREX_GPU_HOST_DEVICE
void ProblemUserBoundary(int idim, int side, Real x, Real y, Real z, Real time, int s,
                         SpeciesPrimitiveState& prim,
                         MagneticState& mag,
                         const ProblemParams& params) {
    amrex::ignore_unused(idim, side, x, y, z, time, s, prim, mag, params);
    // Prescribe inflow / custom ghost-cell state here
}

// =============================================================================
// 3. Immersed Boundary / Internal Obstacle (Optional: set config.has_obstacle)
// =============================================================================
// To use it, uncomment the hook and set  config.has_obstacle = true;  in ProblemSetupPhysics (physics.cpp).
// AMREX_GPU_HOST_DEVICE
// bool ProblemObstacle(Real x, Real y, Real z, Real time, int s,
//                      ObstacleState& obs, const ProblemParams& params) {
//     amrex::ignore_unused(time, s);
//     Real r_obs = params.get("obstacle_radius", 1.0);
//     Real r = std::sqrt(x * x + y * y + z * z);
//
//     if (r <= r_obs) {
//         obs.is_inside = true;
//         obs.normal = (r > 1.0e-12) ? Vector3{x / r, y / r, z / r} : Vector3{1.0, 0.0, 0.0};
//         obs.prim.rho      = params.get("obs_rho", 1.0e-3);
//         obs.prim.pressure = params.get("obs_p", 1.0e-3);
//         obs.prim.vx = 0.0; obs.prim.vy = 0.0; obs.prim.vz = 0.0;
//         obs.mag.Bx = 0.0;  obs.mag.By = 0.0;  obs.mag.Bz = 0.0; obs.mag.psi = 0.0;
//         return true;
//     }
//     obs.is_inside = false;
//     return false;
// }

// =============================================================================
// 4. External Body Force / Gravity (Optional: set config.has_body_force)
// =============================================================================
// To use it, uncomment the hook and set  config.has_body_force = true;  in ProblemSetupPhysics (physics.cpp).
// AMREX_GPU_HOST_DEVICE
// void ProblemBodyForce(Real x, Real y, Real z, Real time, int s,
//                       Vector3& g, const ProblemParams& params) {
//     amrex::ignore_unused(time, s);
//     // Gravitational field g = -GM / r^2 * r_hat
//     Real GM = params.get("GM", 1.0);
//     Real r2 = x * x + y * y + z * z + 1.0e-6;
//     Real r = std::sqrt(r2);
//     Real g_mag = -GM / r2;
//     g.x = g_mag * (x / r);
//     g.y = g_mag * (y / r);
//     g.z = (AMREX_SPACEDIM == 3) ? g_mag * (z / r) : 0.0;
// }

// =============================================================================
// 5. Absorbing Layer Target (Optional: set config.has_absorbing_boundary)
// =============================================================================
// To use it, uncomment the hook and set  config.has_absorbing_boundary = true;  in ProblemSetupPhysics (physics.cpp).
// AMREX_GPU_HOST_DEVICE
// bool ProblemAbsorbingTarget(Real x, Real y, Real z, Real time, int s,
//                             SpeciesPrimitiveState& prim,
//                             MagneticState& mag,
//                             const ProblemParams& params) {
//     amrex::ignore_unused(x, y, z, time);
//     // Supply target reference state U_{s, ref} for sponge relaxation
//     prim.rho      = params.get("rho_ref", 1.0);
//     prim.pressure = params.get("p_ref", 1.0);
//     prim.vx = 0.0; prim.vy = 0.0; prim.vz = 0.0;
//     mag.Bx = 0.0; mag.By = 0.0; mag.Bz = 0.0; mag.psi = 0.0;
//     return true; // Return true to absorb species s, false to let it exit freely via Neumann
// }

// =============================================================================
// 6. AMR Mesh Refinement Tagging Criteria (Optional)
// =============================================================================
AMREX_GPU_HOST_DEVICE
bool ProblemTagCell(int lev, Real x, Real y, Real z,
                    const amrex::Array4<const Real>& cons,
                    int i, int j, int k, const ProblemParams& params) {
    amrex::ignore_unused(lev, x, y, z);
    // Density gradient tagging threshold
    Real thresh = params.get("amr_thresh", 0.15);
    auto jump = [&](Real rp, Real rm) { return amrex::Math::abs(rp - rm) / (amrex::min(rp, rm) + 1.0e-12) > thresh; };
    bool tag = jump(cons(i + 1, j, k, D_INDEX), cons(i - 1, j, k, D_INDEX));
#if (AMREX_SPACEDIM >= 2)
    tag = tag || jump(cons(i, j + 1, k, D_INDEX), cons(i, j - 1, k, D_INDEX));
#endif
#if (AMREX_SPACEDIM == 3)
    tag = tag || jump(cons(i, j, k + 1, D_INDEX), cons(i, j, k - 1, D_INDEX));
#endif
    return tag;
}

} // namespace Tulip
