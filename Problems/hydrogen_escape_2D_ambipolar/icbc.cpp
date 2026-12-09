/**
 * @file icbc.cpp
 * @brief 100% GPU device implementations for 2D exoplanet aeronomy.
 * 
 * Implements initial conditions, user boundary conditions, internal obstacle,
 * body forces, and AMR cell refinement tagging directly on GPU.
 */

#include "src/Core/ProblemInterface.H"
#include "HydrogenSetup.H"
#include <cmath>
#include <algorithm>

namespace Tulip {

// -----------------------------------------------------------------------------
// 1. Initial Conditions (GPU Device Kernel)
// -----------------------------------------------------------------------------
AMREX_GPU_HOST_DEVICE
void ProblemInitCell(Real x, Real y, Real z, int s,
                     SpeciesPrimitiveState& prim,
                     MagneticState& mag,
                     const ProblemParams& params) {
    // Hydrodynamics (the paper solves the Euler equations): no magnetic field
    const HydrogenSetup g = hydrogenSetup(params);
    const Real r_planet   = g.r_planet;
    const Real rho_planet = g.rho_planet;
    Real rho_wind, vx_wind, vy_wind, p_wind;
    hydrogenWind(g, x, y, rho_wind, vx_wind, vy_wind, p_wind);
    const Real vz_wind = 0.0;

    // The paper starts from the converged 1D solution; here an approximate hydrostatic atmosphere blended into the wind
    const Real exp_decay = g.alpha_rho;
    Real r_cutoff   = params.get("r_wind_cutoff", 3.5);

    Real r = std::sqrt(x * x + y * y + z * z);

    mag.Bx  = 0.0;
    mag.By  = 0.0;
    mag.Bz  = 0.0;
    mag.psi = 0.0;

    const Real T_code = g.T_planet;

    if (r <= r_planet) {
        // Planet interior: the state of the inner boundary (ProblemObstacle)
        if (s == 0) {
            prim.rho      = 1.0e-9;
            prim.vx       = 0.0;
            prim.vy       = 0.0;
            prim.vz       = 0.0;
            prim.pressure = 1.0e-9 * T_code;   // ion pressure; the electrons (evolved) take the ion temperature
        } else {
            prim.rho      = hydrogenPlanetDensity(g, r);
            prim.vx       = 0.0;
            prim.vy       = 0.0;
            prim.vz       = 0.0;
            prim.pressure = prim.rho * T_code;
        }
        return;
    }

    // Atmospheric hydrostatic profile
    Real exp_arg = exp_decay * (r_planet / r - 1.0);
    Real rho_atm = rho_planet * std::exp(std::clamp(exp_arg, static_cast<Real>(-40.0), static_cast<Real>(0.0)));
    Real x_HI    = std::exp(std::clamp(static_cast<Real>(r_planet / r - 1.0), static_cast<Real>(-40.0), static_cast<Real>(0.0)));
    Real x_e     = 1.0 - x_HI;

    // Smooth C^1 Hermite blend between planetary atmosphere and stellar wind
    Real w_wind = 0.0;
    Real r_inner = r_cutoff;
    Real r_outer = r_cutoff + 1.5;
    if (r >= r_outer) {
        w_wind = 1.0;
    } else if (r > r_inner) {
        Real xi = (r - r_inner) / (r_outer - r_inner);
        w_wind = xi * xi * (3.0 - 2.0 * xi);
    }

    if (s == 0) {
        // Species 0: Ionized hydrogen (H+)
        Real rho_atm_i = std::max(static_cast<Real>(1.0e-12), rho_atm * x_e);
        Real p_atm_i   = rho_atm_i * T_code;   // ion pressure n_i k T; the electrons (evolved) start at the same T (ProblemInitElectronTemperature default)

        prim.rho      = (1.0 - w_wind) * rho_atm_i + w_wind * rho_wind;
        prim.vx       = w_wind * vx_wind;
        prim.vy       = w_wind * vy_wind;
        prim.vz       = w_wind * vz_wind;
        prim.pressure = (1.0 - w_wind) * p_atm_i   + w_wind * p_wind;
    } else {
        // Species 1: Neutral hydrogen (H)
        Real rho_atm_n = std::max(static_cast<Real>(1.0e-12), rho_atm * x_HI);
        Real p_atm_n   = rho_atm_n * T_code;

        prim.rho      = (1.0 - w_wind) * rho_atm_n + w_wind * 1.0e-12;
        prim.vx       = 0.0;
        prim.vy       = 0.0;
        prim.vz       = 0.0;
        prim.pressure = (1.0 - w_wind) * p_atm_n   + w_wind * (1.0e-12 * T_code);
    }
}

// -----------------------------------------------------------------------------
// 2. User-Defined Boundary Conditions (GPU Device Kernel)
// -----------------------------------------------------------------------------
// The state of the stellar wind (Sect. 2.2 of Gillet et al. 2025) at the point (x, y) of the ghost cell: fully ionized, radial
// from the star, density from the mass-loss rate at the local distance, T_w, velocity corrected for the rotating frame
// (HydrogenSetup.H). It is the prescribed state of the inflow face x_min ('userdef') and of the gas that enters through the other
// faces ('open_inflow': in the rotating frame the wind also crosses y_max, where its y-velocity is -Omega a + v_w y / r < 0).
// The H+ fluid has the ion pressure of the wind (hydrogenWind); the electrons take the ion temperature (ProblemUserBoundaryElectronTemperature
// default); the neutral hydrogen is a trace.
AMREX_GPU_HOST_DEVICE
void ProblemUserBoundary(int idim, int side, Real x, Real y, Real z, Real time, int s,
                         SpeciesPrimitiveState& prim,
                         MagneticState& mag,
                         const ProblemParams& params) {
    amrex::ignore_unused(idim, side, z, time);

    const HydrogenSetup g = hydrogenSetup(params);
    Real rho_w, vx_w, vy_w, p_w;
    hydrogenWind(g, x, y, rho_w, vx_w, vy_w, p_w);
    mag.Bx = 0.0; mag.By = 0.0; mag.Bz = 0.0; mag.psi = 0.0;
    prim.vx = vx_w;
    prim.vy = vy_w;
    prim.vz = 0.0;
    if (s == 0) {
        prim.rho      = rho_w;
        prim.pressure = p_w;
    } else {
        // neutral hydrogen: x_HI = 0 in the paper; the multi-fluid model keeps a negligible neutral density
        // (1e-12 rho0, i.e. x_HI ~ 5e-4 of the wind) moving with the wind at its temperature
        prim.rho      = 1.0e-12;
        prim.pressure = 1.0e-12 * g.T_wind;
    }
}

// -----------------------------------------------------------------------------
// 3. Internal Obstacle (GPU Device Kernel)
// -----------------------------------------------------------------------------
AMREX_GPU_HOST_DEVICE
bool ProblemObstacle(Real x, Real y, Real z, Real time, int s,
                     ObstacleState& obs, const ProblemParams& params) {
    amrex::ignore_unused(time);
    Real r_planet = params.get("planet_radius", 1.0);
    Real r = std::sqrt(x * x + y * y + z * z);

    if (r <= r_planet) {
        obs.is_inside = true;
        if (r > 1.0e-12) {
            obs.normal = Vector3{x / r, y / r, (AMREX_SPACEDIM == 3) ? (z / r) : 0.0};
        } else {
            obs.normal = Vector3{1.0, 0.0, 0.0};
        }

        // Inner boundary (Sect. 2.3): u = 0, entirely neutral, T = 1100 K, and, as in the PLUTO run of the paper, the stratified
        // density rho_b exp[20 (R_p/r - 1)] reset at every step (rho_b = 0.15 rho0 at R_p: HydrogenSetup.H)
        const HydrogenSetup g = hydrogenSetup(params);
        const Real T_code = g.T_planet;
        obs.has_T_e = true;      // the electrons of the planet are at the planet temperature
        obs.T_e = T_code;

        if (s == 0) {
            // trace ions (the paper: entirely neutral), at the planet temperature
            obs.prim.rho      = 1.0e-9;
            obs.prim.vx       = 0.0;
            obs.prim.vy       = 0.0;
            obs.prim.vz       = 0.0;
            obs.prim.pressure = 1.0e-9 * T_code;   // ion pressure at the planet temperature
        } else {
            // Atmospheric reservoir
            obs.prim.rho      = hydrogenPlanetDensity(g, r);
            obs.prim.vx       = 0.0;
            obs.prim.vy       = 0.0;
            obs.prim.vz       = 0.0;
            obs.prim.pressure = obs.prim.rho * T_code;
        }
        return true;
    }

    obs.is_inside = false;
    return false;
}

// -----------------------------------------------------------------------------
// 4. AMR Cell Tagging (GPU Device Kernel)
// -----------------------------------------------------------------------------
AMREX_GPU_HOST_DEVICE
bool ProblemTagCell(int lev, Real x, Real y, Real z,
                    const amrex::Array4<const Real>& cons,
                    int i, int j, int k, const ProblemParams& params) {
    Real r = std::sqrt(x * x + y * y + z * z);

    // Only the region around the planet is refined: |y| <= tag_half_y and x <= tag_x_max (defaults: the whole domain). In a
    // domain extended far beyond the planet this keeps the far field, where the bow shock meets the boundaries, on the base grid.
    if (amrex::Math::abs(y) > params.get("tag_half_y", 1.0e30) || x > params.get("tag_x_max", 1.0e30)) return false;

    // shell_radius_0 > 0: concentric shells. Level l+1 covers r <= shell_radius_l (keys shell_radius_0 ... shell_radius_3; a
    // missing or zero radius ends the list), so the finest level sits around the planet and nothing else is refined. The planet
    // interior (r < pluto_match_r_inner) is not refined.
    if (params.get("shell_radius_0", 0.0) > 0.0) {
        if (r < params.get("pluto_match_r_inner", 0.9)) return false;
        const char* keys[4] = {"shell_radius_0", "shell_radius_1", "shell_radius_2", "shell_radius_3"};
        if (lev > 3) return false;
        return r <= params.get(keys[lev], 0.0);
    }

    // pluto_match = 1: refine until the cell is no coarser than the cell of the PLUTO run of Gillet et al. (2025) at the same
    // distance from the planet, and nothing else (no gradient tagging). The PLUTO grid (pluto_data/grid.out, 2000 + 1000 + 2000
    // cells per axis on [-20, 20]) has dx = pluto_match_dx_inner = 0.002 for |x| <= 1 and a geometric stretching of ratio q
    // outside, dx(|x|) = dx_inner + pluto_match_stretch (|x| - 1) with pluto_match_stretch = q - 1 = 1.2947e-3. TULIP cells are
    // isotropic: the target size at (x, y) is that of the PLUTO cell on the axis at the same radius r. The PLUTO grid is a
    // tensor product, dx(|x|) x dy(|y|): its cells are long and thin on the axes (dx(r) x 0.002) and finer than the target on the
    // diagonal (dx(r/sqrt 2) in both directions), so TULIP is up to ~1.4x coarser than PLUTO off the axes. The level dx_0 / 2^l (dx_0 = pluto_match_base_dx, the base
    // cell of the deck) is accepted when dx_0 / 2^l <= pluto_match_tol * target; the deck's base cell 0.256 gives exactly 0.002 at
    // level 7. The planet interior (r < pluto_match_r_inner) is not refined: its state is imposed by the obstacle.
    if (params.get("pluto_match", 0.0) > 0.5) {
        const Real r_in = params.get("pluto_match_r_inner", 0.9);
        if (r < r_in) return false;
        const Real h = params.get("pluto_match_dx_inner", 0.002)
                     + params.get("pluto_match_stretch", 1.2947097588988932e-3) * amrex::max(r - 1.0, static_cast<Real>(0.0));
        const Real tol = params.get("pluto_match_tol", 1.0001);
        Real d = params.get("pluto_match_base_dx", 0.256);
        int l_req = 0;
        while (d > tol * h && l_req < 30) { d *= 0.5; ++l_req; }
        return lev < l_req;
    }

    // amr_extra_levels (default 0) coarsens the base grid by 2^amr_extra_levels at the same resolution near the planet: the first
    // amr_extra_levels levels refine the whole region above, and the tagging below acts on the levels above them as it did
    // on the levels of the original base grid.
    const int extra = static_cast<int>(params.get("amr_extra_levels", 0.0));
    if (lev < extra) return true;
    const int lev_eff = lev - extra;

    // Hierarchical planetary concentric shells
    Real r_tag0 = params.get("planet_refine_radius", 2.5);
    if (lev_eff == 0 && r <= r_tag0) return true;
    if (lev_eff == 1 && r <= 1.35)   return true;

    // Helper lambda to compute fluid temperature T = p / rho
    auto get_temperature = [&](int ci, int cj, int ck) -> Real {
        Real rho = cons(ci, cj, ck, D_INDEX);
        if (rho <= 1.0e-12) return 0.0;
        Real mx = cons(ci, cj, ck, MX_INDEX);
        Real my = cons(ci, cj, ck, MY_INDEX);
        Real mz = cons(ci, cj, ck, MZ_INDEX);
        Real E  = cons(ci, cj, ck, ENG_INDEX);
        Real e_kin = 0.5 * (mx * mx + my * my + mz * mz) / rho;
        Real e_int = amrex::max(E - e_kin, static_cast<Real>(1.0e-12));
        constexpr Real gamma = 5.0 / 3.0;
        Real p = (gamma - 1.0) * e_int;
        return p / rho;
    };

    // 1. Temperature Gradient Tagging: |grad(T)| / min(T) > T_tag_threshold
    Real T_threshold = params.get("T_tag_threshold", 0.0);
    Real min_T       = params.get("T_tag_min_T", 1.0e-6);
    if (T_threshold > 0.0) {
        Real T_px = get_temperature(i + 1, j, k);
        Real T_mx = get_temperature(i - 1, j, k);
        if (T_px >= min_T && T_mx >= min_T) {
            Real diff_x = amrex::Math::abs(T_px - T_mx);
            Real denom_x = amrex::min(T_px, T_mx) + 1.0e-12;
            if (diff_x / denom_x > T_threshold) return true;
        }

        Real T_py = get_temperature(i, j + 1, k);
        Real T_my = get_temperature(i, j - 1, k);
        if (T_py >= min_T && T_my >= min_T) {
            Real diff_y = amrex::Math::abs(T_py - T_my);
            Real denom_y = amrex::min(T_py, T_my) + 1.0e-12;
            if (diff_y / denom_y > T_threshold) return true;
        }

#if (AMREX_SPACEDIM == 3)
        Real T_pz = get_temperature(i, j, k + 1);
        Real T_mz = get_temperature(i, j, k - 1);
        if (T_pz >= min_T && T_mz >= min_T) {
            Real diff_z = amrex::Math::abs(T_pz - T_mz);
            Real denom_z = amrex::min(T_pz, T_mz) + 1.0e-12;
            if (diff_z / denom_z > T_threshold) return true;
        }
#endif
    }

    // 2. Density gradient tagging above noise floor
    Real min_rho   = params.get("rho_tag_min_rho", 1.0e-4);
    Real threshold = params.get("rho_tag_threshold", 0.12);
    if (threshold > 0.0) {
        Real rho_px = cons(i + 1, j, k, D_INDEX);
        Real rho_mx = cons(i - 1, j, k, D_INDEX);
        Real rho_py = cons(i, j + 1, k, D_INDEX);
        Real rho_my = cons(i, j - 1, k, D_INDEX);

        if (rho_px >= min_rho && rho_mx >= min_rho) {
            Real diff_x = amrex::Math::abs(rho_px - rho_mx);
            Real denom_x = amrex::min(rho_px, rho_mx) + 1.0e-12;
            if (diff_x / denom_x > threshold) return true;
        }

        if (rho_py >= min_rho && rho_my >= min_rho) {
            Real diff_y = amrex::Math::abs(rho_py - rho_my);
            Real denom_y = amrex::min(rho_py, rho_my) + 1.0e-12;
            if (diff_y / denom_y > threshold) return true;
        }
    }

    return false;
}

} // namespace Tulip
