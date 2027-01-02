/**
 * @file icbc.cpp
 * @brief Solar wind - planetary magnetosphere interaction (generic test problem).
 *
 * Setup (normalised units: planet radius R_p = 1, rho_sw = 1, v_sw = 1):
 *   - Planet at the origin, treated as a fixed internal boundary (r <= R_p).
 *   - Magnetic field split B = B0 + B1:
 *       B0 : static planetary dipole (ProblemBackgroundField), Earth-like polarity
 *            (moment points south, field at the equator points north).
 *       B1 : evolved field = IMF + all perturbations. B1 = 0 inside the planet.
 *   - Solar wind enters through the x_lo face (userdef boundary) and flows towards +x,
 *     i.e. the Sun is at -x. All other faces are zero-gradient outflow.
 *   - Initial state: solar wind + IMF upstream of the plane x = x_front, a plasma
 *     at rest (with a dense plasmasphere-like profile) and B1 = 0 downstream. The IMF
 *     front is a tangential discontinuity, so div(B1) = 0 everywhere at t = 0.
 *
 * Geometry by dimension:
 *   - 3D : dipole axis along +z (north), IMF clock angle measured in the y-z plane from +z towards +y. The Sun is at -x, so
 *          +y points to dawn (GSM y = -y): a clock angle of 90 deg is a dawnward IMF.
 *   - 2D : noon-midnight meridional plane; code y is the dipole axis (north), the
 *          out-of-plane code z plays the role of the dawn-dusk direction, +z pointing to dusk. The dipole is
 *          the 2D line dipole (|B| ~ 1/r^2).
 *
 * Every function here runs on the device (AMREX_GPU_HOST_DEVICE); no I/O, no heap.
 */

#include "src/Core/ProblemInterface.H"
#include <cmath>

namespace Tulip {

namespace {

constexpr Real kGamma = 5.0 / 3.0;   // must match physics.cpp
constexpr Real kPi    = 3.14159265358979323846;

/// Derived solar-wind / IMF / dipole parameters (all evaluated from [problem]).
struct MagnetosphereParams {
    Real R_p;         // planet radius
    Real rho_sw;      // solar wind density
    Real v_sw;        // solar wind speed (along +x)
    Real p_sw;        // solar wind thermal pressure
    Real bn_imf;      // IMF component along the dipole (north) axis
    Real bt_imf;      // IMF dawn-dusk component: along +y in 3D (dawn), along +z in 2D (dusk)
    Real M;           // dipole moment magnitude (code units)
    Real r_core;      // dipole regularisation radius (inside the planet)
    Real rho_planet;  // density prescribed inside the planet / at its surface
    Real p_planet;    // pressure prescribed inside the planet
};

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
MagnetosphereParams getParams(const ProblemParams& params) {
    MagnetosphereParams mp;
    mp.R_p    = params.get("planet_radius", 1.0);
    mp.rho_sw = params.get("rho_sw", 1.0);
    mp.v_sw   = params.get("v_sw", 1.0);

    const Real mach_s = params.get("mach_sonic", 5.0);
    const Real mach_a = params.get("mach_alfven", 5.0);
    const Real clock  = params.get("imf_clock_deg", 180.0) * kPi / 180.0;

    // Sound speed c_s = v_sw / M_s  ->  p = rho c_s^2 / gamma
    mp.p_sw = mp.rho_sw * mp.v_sw * mp.v_sw / (kGamma * mach_s * mach_s);
    // Alfven speed v_A = |B| / sqrt(rho)  (code magnetic pressure is B^2 / 2)
    const Real b_imf = mp.v_sw * std::sqrt(mp.rho_sw) / mach_a;
    // Clock angle: 0 = northward, 180 = southward, 90 = along +y in 3D (dawnward), along +z in 2D (duskward)
    mp.bn_imf = b_imf * std::cos(clock);
    mp.bt_imf = b_imf * std::sin(clock);

    // Dipole strength: explicit moment, or derived from the requested magnetopause
    // standoff distance R_mp (pressure balance rho v^2 = (2 B_eq(R_mp))^2 / 2).
    const Real p_dyn = mp.rho_sw * mp.v_sw * mp.v_sw;
    const Real R_mp  = params.get("standoff", 3.0) * mp.R_p;
#if (AMREX_SPACEDIM == 3)
    const Real M_est = R_mp * R_mp * R_mp * std::sqrt(0.5 * p_dyn);   // B_eq = M / r^3
#else
    const Real M_est = R_mp * R_mp * std::sqrt(0.5 * p_dyn);          // B_eq = M / r^2
#endif
    mp.M = params.has("dipole_moment") ? params.get("dipole_moment") : M_est;

    mp.r_core     = params.get("dipole_core_radius", 0.5) * mp.R_p;
    mp.rho_planet = params.get("rho_planet", 10.0);
    mp.p_planet   = params.has("p_planet") ? params.get("p_planet") : mp.p_sw;
    return mp;
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real radius(Real x, Real y, Real z) {
    return std::sqrt(x * x + y * y + z * z);   // z = 0 in 2D
}

/// Upstream solar wind state (B1 = IMF).
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void solarWindState(const MagnetosphereParams& mp,
                    SpeciesPrimitiveState& prim, MagneticState& mag) {
    prim.rho      = mp.rho_sw;
    prim.vx       = mp.v_sw;
    prim.vy       = 0.0;
    prim.vz       = 0.0;
    prim.pressure = mp.p_sw;
    mag.Bx  = 0.0;
#if (AMREX_SPACEDIM == 3)
    mag.By  = mp.bt_imf;   // dawn-dusk (+y: dawn)
    mag.Bz  = mp.bn_imf;   // north
#else
    mag.By  = mp.bn_imf;   // north (in-plane dipole axis)
    mag.Bz  = mp.bt_imf;   // dawn-dusk (out of plane; +z: dusk)
#endif
    mag.psi = 0.0;
}

} // namespace

// =============================================================================
// Static background field B0: planetary dipole
// =============================================================================
/**
 * Dipole moment m = -M * n_hat (n_hat = north axis), Earth-like polarity.
 *   3D: B0 = [3 (m.r) r / r^2 - m] / r^3
 *   2D: B0 = [2 (m.r) r / r^2 - m] / r^2   (line dipole)
 * For r < r_core (deep inside the planet) the field is replaced by the uniform
 * interior field of a uniformly magnetised sphere / cylinder, B_in = (D-1) m / r_core^D,
 * which keeps B0 finite and divergence-free (continuous normal component).
 */
AMREX_GPU_HOST_DEVICE
void ProblemBackgroundField(Real x, Real y, Real z, Real time,
                            Vector3& B0, const ProblemParams& params) {
    amrex::ignore_unused(time);
    const MagnetosphereParams mp = getParams(params);
    const Real r  = radius(x, y, z);
    const Real rc = mp.r_core;

#if (AMREX_SPACEDIM == 3)
    if (r < rc) {
        B0.x = 0.0;
        B0.y = 0.0;
        B0.z = -2.0 * mp.M / (rc * rc * rc);
        return;
    }
    const Real r2 = r * r;
    const Real r5 = r2 * r2 * r;
    // m = -M z_hat
    B0.x = -3.0 * mp.M * z * x / r5;
    B0.y = -3.0 * mp.M * z * y / r5;
    B0.z = -3.0 * mp.M * z * z / r5 + mp.M / (r2 * r);
#else
    amrex::ignore_unused(z);
    if (r < rc) {
        B0.x = 0.0;
        B0.y = -mp.M / (rc * rc);
        B0.z = 0.0;
        return;
    }
    const Real r2 = r * r;
    const Real r4 = r2 * r2;
    // m = -M y_hat
    B0.x = -2.0 * mp.M * y * x / r4;
    B0.y = -2.0 * mp.M * y * y / r4 + mp.M / r2;
    B0.z = 0.0;
#endif
}

// =============================================================================
// Initial conditions
// =============================================================================
AMREX_GPU_HOST_DEVICE
void ProblemInitCell(Real x, Real y, Real z, int s,
                     SpeciesPrimitiveState& prim,
                     MagneticState& mag,
                     const ProblemParams& params) {
    amrex::ignore_unused(s);
    const MagnetosphereParams mp = getParams(params);
    const Real r       = radius(x, y, z);
    const Real x_front = params.get("x_front", -8.0);

    if (x < x_front) {
        // Upstream: solar wind carrying the IMF
        solarWindState(mp, prim, mag);
        return;
    }

    // Downstream: plasma at rest, B1 = 0 (total field = pure dipole).
    // Dense plasmasphere-like profile rho = rho_sw + (rho_planet - rho_sw) (R_p / r)^n
    // keeps the near-planet Alfven speed (and hence the time step) reasonable.
    const Real n_rho = params.get("rho_profile_index", 3.0);
    const Real ratio = mp.R_p / amrex::max(r, mp.R_p);
    prim.rho      = mp.rho_sw + (mp.rho_planet - mp.rho_sw) * std::pow(ratio, n_rho);
    prim.vx       = 0.0;
    prim.vy       = 0.0;
    prim.vz       = 0.0;
    prim.pressure = (r <= mp.R_p) ? mp.p_planet : mp.p_sw;
    mag.Bx  = 0.0;
    mag.By  = 0.0;
    mag.Bz  = 0.0;
    mag.psi = 0.0;
}

// =============================================================================
// Boundary conditions: solar wind inflow (any face set to 'userdef'; x_lo by default)
// =============================================================================
AMREX_GPU_HOST_DEVICE
void ProblemUserBoundary(int idim, int side, Real x, Real y, Real z, Real time, int s,
                         SpeciesPrimitiveState& prim,
                         MagneticState& mag,
                         const ProblemParams& params) {
    amrex::ignore_unused(idim, side, x, y, z, time, s);
    const MagnetosphereParams mp = getParams(params);
    solarWindState(mp, prim, mag);
}

// =============================================================================
// Planet: fixed internal boundary
// =============================================================================
AMREX_GPU_HOST_DEVICE
bool ProblemObstacle(Real x, Real y, Real z, Real time, int s,
                     ObstacleState& obs, const ProblemParams& params) {
    amrex::ignore_unused(time, s);
    const MagnetosphereParams mp = getParams(params);
    const Real r = radius(x, y, z);

    if (r <= mp.R_p) {
        obs.is_inside = true;
        obs.normal = (r > 1.0e-12) ? Vector3{x / r, y / r, z / r} : Vector3{1.0, 0.0, 0.0};
        obs.prim.rho      = mp.rho_planet;
        obs.prim.vx       = 0.0;
        obs.prim.vy       = 0.0;
        obs.prim.vz       = 0.0;
        obs.prim.pressure = mp.p_planet;
        // Perturbation field vanishes inside the planet: total field = dipole B0
        obs.mag.Bx  = 0.0;
        obs.mag.By  = 0.0;
        obs.mag.Bz  = 0.0;
        obs.mag.psi = 0.0;
        return true;
    }
    obs.is_inside = false;
    return false;
}

// =============================================================================
// AMR tagging (only used when amr.max_level > 0)
// =============================================================================
AMREX_GPU_HOST_DEVICE
bool ProblemTagCell(int lev, Real x, Real y, Real z,
                    const amrex::Array4<const Real>& cons,
                    int i, int j, int k, const ProblemParams& params) {
    amrex::ignore_unused(lev);
    // Always refine the inner magnetosphere
    if (radius(x, y, z) < params.get("tag_radius", 0.0)) return true;

    // Relative density jump in any direction (bow shock, magnetopause, tail)
    const Real thresh = params.get("amr_thresh", 0.3);
    const Real rc = cons(i, j, k, D_INDEX);
    Real jump = amrex::max(amrex::Math::abs(cons(i + 1, j, k, D_INDEX) - cons(i - 1, j, k, D_INDEX)),
                           amrex::Math::abs(cons(i, j + 1, k, D_INDEX) - cons(i, j - 1, k, D_INDEX)));
#if (AMREX_SPACEDIM == 3)
    jump = amrex::max(jump, amrex::Math::abs(cons(i, j, k + 1, D_INDEX) - cons(i, j, k - 1, D_INDEX)));
#endif
    return (jump / (rc + 1.0e-12) > thresh);
}

} // namespace Tulip
