/**
 * @file physics.cpp (shell_wind)
 * @brief Transonic polytropic wind of one ionized gas from a planet with a dipole field. A dimensionless HYPOTHETICAL planet: the example
 * of the spherical shell ([shell] in tulip.params), which carries the finely resolved base of the atmosphere.
 *
 * Without the field the flow is Parker's steady wind (Parker.H) with a known mass-loss rate, 4 pi F. With the field the wind opens the
 * field lines at high latitude, and the closed lines at the equator hold a dead zone.
 */
#include "Wind.H"
#include <AMReX_ParmParse.H>

AMREX_GPU_MANAGED ShellWind::Wind g_shell_wind;
static amrex::Gpu::ManagedVector<amrex::Real> g_table;

namespace Tulip {

// Keys of the [problem] section of the deck
void ProblemDeclareParameters(ParameterSet& p) {
    p.group("planet and gas (dimensionless: base radius, density and sound speed are 1)");
    p.declare("gravity", 9.0, "G M / (r c^2) at the base; the scale height there is 1 / (gamma gravity)").min(0.0);
    p.declare("gamma", 1.02, "adiabatic index; a wind needs 1 < gamma < 1.5 and roughly gravity < 1 / (gamma - 1)").min(1.0).max(1.5);
    p.declare("dipole", 0.0, "field of the dipole at the equator of the base (Alfven speed there, density 1)").min(0.0);
    p.group("refinement: level l + 1 where refine_inner <= r < refine_radius_l<l> (0: none)");
    p.declare("refine_inner", 0.7, "the cells deep inside the planet are not refined").min(0.0);
    for (const char* k : {"refine_radius_l0", "refine_radius_l1", "refine_radius_l2", "refine_radius_l3", "refine_radius_l4"}) {
        p.declare(k, 0.0, "outer radius of the refined region of this level").min(0.0);
    }
}

void ProblemSetupPhysics(PhysicsConfig& config) {
    ShellWind::Wind& W = g_shell_wind;
    amrex::ParmParse pp("problem");
    pp.query("gravity", W.gm); pp.query("gamma", W.gamma); pp.query("dipole", W.dipole);
    if (!parkerSonic(W.gm, W.gamma, W.w)) amrex::Abort("shell_wind: no transonic wind with a subsonic base for this gravity and gamma");
    g_table.resize(ShellWind::Wind::kN);
    for (int i = 0; i < ShellWind::Wind::kN; ++i) {
        g_table[i] = std::log(parkerDensity(W.w, ShellWind::Wind::kR0 * std::exp(i * ShellWind::Wind::kRatio)));
    }
    W.lnrho = g_table.data();
    amrex::ExecOnFinalize([]() { g_table.clear(); g_table.shrink_to_fit(); });
    amrex::Print() << "shell_wind: sonic radius " << W.w.rs << ", mass-loss rate without the field " << 4.0 * M_PI * W.w.F << "\n";

    config.addSpecies("gas", 1.0, 1.0, W.gamma);
    config.has_obstacle = true;                 // the planet r < 1 (ProblemObstacle)
    config.has_body_force = true;               // its gravity (ProblemBodyForce)
    config.enable_background_field = W.dipole > 0.0;
}

} // namespace Tulip
