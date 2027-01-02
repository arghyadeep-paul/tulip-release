/**
 * @file physics.cpp
 * @brief Species setup for the solar wind - magnetosphere test: single-fluid ideal MHD.
 */

#include "src/Core/ProblemInterface.H"

namespace Tulip {

void ProblemSetupPhysics(PhysicsConfig& config) {
    // Single fully ionised proton plasma (charge fraction f_s = 1 -> classical MHD)
    config.addSpecies("plasma", 1.0, 1.0, 5.0 / 3.0);
    config.has_obstacle = true;              // the planet: fixed internal boundary (ProblemObstacle in icbc.cpp)
    config.enable_background_field = true;   // dipole carried as static B0 (ProblemBackgroundField in icbc.cpp)
}

// =============================================================================
// Keys of the [problem] section of tulip.params (an unknown key is an error; a key the deck omits takes the default below)
// =============================================================================
void ProblemDeclareParameters(ParameterSet& p) {
    p.group("planet and dipole (icbc.cpp)");
    p.declare("planet_radius", 1.0, "radius R_p of the planet (code length)").min(0.0);
    p.declare("standoff", 3.0, "target magnetopause standoff [R_p]: sets the dipole moment").min(0.0);
    p.declareOptional("dipole_moment", "dipole moment (code units); overrides the value derived from the standoff");
    p.declare("dipole_core_radius", 0.5, "the dipole field is regularised (uniform) for r < this [R_p]").min(0.0);
    p.declare("rho_planet", 10.0, "density inside the planet / at its surface").min(0.0);
    p.declareOptional("p_planet", "pressure inside the planet; default: the solar-wind pressure");
    p.declare("rho_profile_index", 3.0, "initial density around the planet: rho_planet (R_p / r)^n");
    p.group("solar wind and IMF (icbc.cpp)");
    p.declare("rho_sw", 1.0, "solar-wind density").min(0.0);
    p.declare("v_sw", 1.0, "solar-wind speed (along +x)").min(0.0);
    p.declare("mach_sonic", 5.0, "sonic Mach number of the solar wind").min(0.0);
    p.declare("mach_alfven", 5.0, "Alfven Mach number of the solar wind (sets the IMF strength)").min(0.0);
    p.declare("imf_clock_deg", 180.0, "IMF clock angle [deg]: 0 northward, 180 southward, 90 along +y in 3D (dawnward), along +z in 2D (duskward)");
    p.declare("x_front", -8.0, "initial position of the solar-wind / IMF front");
    p.group("refinement (icbc.cpp)");
    p.declare("tag_radius", 0.0, "refine everything within this radius of the planet (0: off)").min(0.0);
    p.declare("amr_thresh", 0.3, "refine where the relative density jump across a cell exceeds this").min(0.0);
}

} // namespace Tulip
