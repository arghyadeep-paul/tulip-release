/**
 * @file physics.cpp
 * @brief Shadow verification of the generic photoionization module on AMR grids.
 *
 * A collimated beam enters at x_min and crosses a static, transparent gas (cross section 0 by default) in
 * which an opaque disc (immersed body) is resolved on the finest AMR level. The disc casts a shadow; downstream
 * the beam crosses an additional fine patch. The coarse levels must see the area-averaged resolved shadow:
 * the plotfile field rad_flux at coarse resolution equals the block mean of a uniform-fine-grid run.
 * (compare_shadow.py in this directory performs the comparison.)
 *
 * [problem] keys (code units): incident_flux, cross_section (flat), photon_energy_eV, ionization_energy_eV.
 */

#include "src/Core/ProblemInterface.H"
#include <vector>

namespace Tulip {

void ProblemSetupPhysics(PhysicsConfig& config) {
    config.has_obstacle = true;
    config.enable_photoionization = true;
    config.addSpecies("H+", 1.0, 1.0, 5.0 / 3.0);
    config.addSpecies("H",  1.0, 0.0, 5.0 / 3.0);
}

void ProblemSetupPhotoionization(PhotoChemistry& chem, const ProblemParams& params) {
    // dimensionless benchmark: energies, fluxes and cross sections are code units; no photo-heating (see the outcome hook)
    chem.setSpectrum({params.get("photon_energy_eV", 20.0)}, {params.get("incident_flux", 1.0)});
    chem.addChannel("H", "H+", params.get("ionization_energy_eV", 13.6), {params.get("cross_section", 0.0)});
}

// No photo-heating: the gas stays static
void ProblemPhotoelectronOutcome(const PhotoQuery& query, const PhotoCellState& cell, PhotoOutcome& out, const ProblemParams& params) {
    amrex::ignore_unused(query, cell, params);
    out.eta = 0.0;
}

// Keys of the [problem] section of the deck (an unknown key is an error; the declared default applies if the deck omits a key)
void ProblemDeclareParameters(ParameterSet& p) {
    p.group("beam and gas");
    p.declare("incident_flux", 1.0, "photon flux of the beam entering at x_min (code units)");
    p.declare("cross_section", 0.0, "photoionization cross section (code units); 0: transparent gas, pure geometric shadow");
    p.declare("photon_energy_eV", 20.0, "energy of the single spectral bin [eV]");
    p.declare("ionization_energy_eV", 13.6, "ionization threshold of H [eV]");
    p.declare("rho0", 1.0, "density of the neutral gas (code units)").min(0.0);
    p.declare("p0", 0.1, "pressure of the gas (code units)").min(0.0);
    p.group("disc (immersed body)");
    p.declare("disc_x", 1.0, "x of the centre");
    p.declare("disc_y", 1.0, "y of the centre");
    p.declare("disc_radius", 0.15, "radius").min(0.0);
    p.group("refinement boxes: level 0 tags a box around the disc and a box downstream, level 1 a tight box around the disc");
    for (const char* k : {"tag0_x0", "tag0_x1", "tag0_y0", "tag0_y1", "tag_down_x0", "tag_down_x1", "tag_down_y0",
                          "tag_down_y1", "tag1_x0", "tag1_x1", "tag1_y0", "tag1_y1"}) {
        p.declare(k, 0.0, "edge of a tagged box (code length); see ProblemTagCell");
    }
}

} // namespace Tulip
