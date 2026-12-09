/**
 * @file physics.cpp
 * @brief Physics, species, and source configuration for the planar photoionization benchmark.
 *
 * A dimensionless benchmark of the generic photoionization module: a collimated beam enters at x_min and
 * ionizes a neutral hydrogen slab (H -> H+). The problem only defines the units, the spectrum and the
 * cross sections; transport, chemistry and conservation are handled by src/.
 */

#include "src/Core/ProblemInterface.H"
#include <AMReX_ParmParse.H>
#include <cmath>
#include <vector>

namespace Tulip {

void ProblemSetupPhysics(PhysicsConfig& config) {
    config.has_obstacle = false;

    // Generic photoionization module (see ProblemSetupPhotoionization below)
    config.enable_photoionization = true;

    config.addSpecies("H+", 1.0, 1.0, 5.0 / 3.0);
    config.addSpecies("H",  1.0, 0.0, 5.0 / 3.0);
}

/**
 * Units, spectrum and absorption channel.
 *
 * The benchmark is dimensionless: cross sections and fluxes are given directly in code units. Photon energies and the threshold
 * are given in eV in the deck and converted to code energies with energy_per_eV (see below).
 *
 * [problem] keys (all in code units unless noted):
 *   incident_flux           photon flux F0 of the beam
 *   photon_energy_eV        photon energy of the (single-bin) beam [eV]
 *   cross_section_threshold photoionization cross section of H at threshold
 *   kramers_index           sigma(E) = sigma_th (I / E)^index for E >= I  (default 3)
 *   ionization_energy_eV    threshold I of H -> H+ [eV]
 *   energy_per_eV           code energy of 1 eV per particle (0 switches the photo-heating off and keeps the energies as numbers)
 *
 * A user-defined N-bin spectrum can be given instead through the ParmParse arrays
 *   photoion.bin_energies  [eV], photoion.bin_fluxes (code units), photoion.bin_sigmas (code units)
 */
namespace {
/// Code energy of 1 eV: energy_per_eV, or 1 if the deck switches the photo-heating off (energy_per_eV = 0)
Real energyScale(const ProblemParams& params) {
    const Real e = params.get("energy_per_eV", 0.0);
    return (e > 0.0) ? e : Real(1.0);
}
} // namespace

void ProblemSetupPhotoionization(PhotoChemistry& chem, const ProblemParams& params) {
    const Real sc = energyScale(params);

    const Real I = params.get("ionization_energy_eV", 13.6) * sc;      // code energy
    const Real sigma_th = params.get("cross_section_threshold", 1.0);
    const Real index = params.get("kramers_index", 3.0);

    std::vector<Real> energy{params.get("photon_energy_eV", 20.0) * sc};
    std::vector<Real> flux{params.get("incident_flux", 1.0)};
    chem.setSpectrum(energy, flux);
    std::vector<Real> sigma = chem.sigmaTable([=](Real E) { return (E >= I) ? sigma_th * std::pow(I / E, index) : 0.0; });

    amrex::ParmParse pp("photoion");
    std::vector<Real> be, bf, bs;
    pp.queryarr("bin_energies", be);
    pp.queryarr("bin_fluxes", bf);
    pp.queryarr("bin_sigmas", bs);
    if (!be.empty()) {
        if (bf.size() != be.size() || bs.size() != be.size()) {
            amrex::Abort("photoion.bin_energies, bin_fluxes and bin_sigmas must have the same length");
        }
        for (auto& e : be) e *= sc;
        chem.setSpectrum(be, bf);
        sigma = bs;
    }

    chem.addChannel("H", "H+", I, sigma);
}

// The photoelectron energy heats the gas only if energy_per_eV > 0 (with 0 the benchmark has no photo-heating: the gas stays static)
void ProblemPhotoelectronOutcome(const PhotoQuery& query, const PhotoCellState& cell, PhotoOutcome& out, const ProblemParams& params) {
    amrex::ignore_unused(query, cell);
    static const Real eta = (params.get("energy_per_eV", 0.0) > 0.0) ? Real(1.0) : Real(0.0);
    out.eta = eta;
}

// Keys of the [problem] section of the deck (an unknown key is an error; the declared default applies if the deck omits a key)
void ProblemDeclareParameters(ParameterSet& p) {
    p.group("beam and gas");
    p.declare("incident_flux", 1.0, "photon flux of the beam entering at x_min (code units)");
    p.declare("photon_energy_eV", 20.0, "energy of the single spectral bin [eV]");
    p.declare("ionization_energy_eV", 13.6, "ionization threshold of H [eV]");
    p.declare("cross_section_threshold", 1.0, "photoionization cross section of H at threshold (code units)");
    p.declare("kramers_index", 3.0, "sigma(E) = sigma_th (I/E)^index");
    p.declare("energy_per_eV", 0.0, "code energy per eV and particle; 0 switches the photo-heating off");
    p.declare("rho_n0", 1.0, "density of the neutral gas (code units)").min(0.0);
    p.declare("p0", 0.1, "pressure of the gas (code units)").min(0.0);
    p.group("refinement");
    p.declareInt("amr_level_lock", 1, "finest level that is refined around the front").min(0);
    p.declare("amr_box_half_width", 0.5, "half width of the refined box (code length)").min(0.0);
}

} // namespace Tulip
