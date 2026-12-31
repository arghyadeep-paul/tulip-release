/// Initial state (field-free steady wind), planet, gravity, dipole and refinement of shell_wind
#include "Wind.H"

extern AMREX_GPU_MANAGED ShellWind::Wind g_shell_wind;

namespace Tulip {

AMREX_GPU_HOST_DEVICE
void ProblemInitCell(Real x, Real y, Real z, int, SpeciesPrimitiveState& prim, MagneticState& mag, const ProblemParams&) {
    const Real r = amrex::max(std::sqrt(x * x + y * y + z * z), Real(1.0e-9));
    Real u;
    g_shell_wind.state(r, prim.rho, u, prim.pressure);
    prim.vx = u * x / r; prim.vy = u * y / r; prim.vz = u * z / r;
    mag = MagneticState{};                      // B1 = 0: the dipole is the background field
}

// The planet r < 1 holds the steady wind continued below the base. The shell takes its inner boundary from here as well.
AMREX_GPU_HOST_DEVICE
bool ProblemObstacle(Real x, Real y, Real z, Real, int s, ObstacleState& obs, const ProblemParams& params) {
    const Real r = std::sqrt(x * x + y * y + z * z);
    ProblemInitCell(x, y, z, s, obs.prim, obs.mag, params);
    obs.is_inside = r < 1.0;
    obs.normal = (r > 1.0e-9) ? Vector3{x / r, y / r, z / r} : Vector3{1.0, 0.0, 0.0};
    return obs.is_inside;
}

AMREX_GPU_HOST_DEVICE
void ProblemBodyForce(Real x, Real y, Real z, Real, int, Vector3& g, const ProblemParams&) {
    const Real r = amrex::max(std::sqrt(x * x + y * y + z * z), Real(0.5)), a = -g_shell_wind.gm / (r * r * r);
    g = Vector3{a * x, a * y, a * z};
}

// Dipole along z, strength g_shell_wind.dipole at the equator of the base; uniform inside r < 0.5
AMREX_GPU_HOST_DEVICE
void ProblemBackgroundField(Real x, Real y, Real z, Real, Vector3& B0, const ProblemParams&) {
    const Real m = g_shell_wind.dipole, r2 = x * x + y * y + z * z, r = std::sqrt(r2);
    if (r < 0.5) { B0 = Vector3{0.0, 0.0, 16.0 * m}; return; }
    const Real c = 3.0 * m * z / (r2 * r2 * r);
    B0 = Vector3{c * x, c * y, c * z - m / (r2 * r)};
}

AMREX_GPU_HOST_DEVICE
bool ProblemTagCell(int lev, Real x, Real y, Real z, const amrex::Array4<const Real>&, int, int, int, const ProblemParams& params) {
    if (lev < 0 || lev > 4) return false;
    const char* key[5] = {"refine_radius_l0", "refine_radius_l1", "refine_radius_l2", "refine_radius_l3", "refine_radius_l4"};
    const Real r2 = x * x + y * y + z * z, out = params.get(key[lev]), in = lev > 0 ? params.get("refine_inner") : Real(0.0);
    return r2 < out * out && r2 >= in * in;
}

} // namespace Tulip
