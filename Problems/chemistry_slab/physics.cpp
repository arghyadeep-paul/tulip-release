/**
 * @file physics.cpp
 * @brief chemistry_slab: a closed box of gas at rest irradiated from x = 0 by the star of a chemistry file (any file of chemistry/,
 *        named by the deck). Every process comes from the file; the problem sets the electron model, the code units and the
 *        initial state: every element in its neutral ground state at the abundances of the deck, a trace seed in the other
 *        species. The box is closed (walls), so every element is conserved; the gas heats and ionizes towards photochemical
 *        equilibrium, cell by cell, behind the column of gas between the cell and x = 0 (README.txt).
 */
#include "src/Core/ProblemInterface.H"
#include "src/Core/Units.H"
#include "src/Physics/Chemistry/ChemistryModel.H"
#include "SlabSetup.H"
#include <AMReX_GpuDevice.H>
#include <AMReX_Print.H>
#include <cctype>
#include <cmath>
#include <map>
#include <sstream>
#include <string>

namespace Slab {

AMREX_DEVICE_GLOBAL_VARIABLE(Setup, g_setup);

namespace {
constexpr Real k_B = 1.380649e-16;    // erg K^-1 (CODATA 2018, exact)

/// Abundance of an element relative to H: the deck key abund_<element> (H: 1)
Real abundance(const Tulip::ProblemParams& p, const std::string& el) {
    if (el == "H") return 1.0;
    std::string key = "abund_" + el;
    for (auto& c : key) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (!p.has(key.c_str())) amrex::Abort("chemistry_slab: the chemistry file has the element " + el + " but the deck has no key problem." + key);
    return p.get(key.c_str(), 0.0);
}

Setup makeSetup(const Tulip::ProblemParams& p) {
    const Tulip::Chem::ChemistryModel* chem = Tulip::Chem::ChemistryModel::get();
    if (!chem) amrex::Abort("chemistry_slab: needs a chemistry file (tulip.params, [chemistry] file = ...)");
    const auto& sp = chem->data().species;
    const Tulip::CodeUnits& u = chem->units();
    Setup s;
    s.ns = static_cast<int>(sp.size());
    const Real nH = p.get("n_h_cm3", 1.0e8), T = p.get("t_k", 8000.0), seed = p.get("seed_fraction", 1.0e-8);
    std::map<std::string, int> ground;          // the neutral ground-state species of every element
    for (int k = 0; k < s.ns; ++k) {
        if (sp[k].elements.size() != 1 || sp[k].elements.begin()->second != 1) amrex::Abort("chemistry_slab: species " + sp[k].name + " is not an atom or atomic ion");
        if (sp[k].Z == 0.0 && sp[k].level_eV == 0.0) ground[sp[k].elements.begin()->first] = k;
    }
    std::ostringstream os;
    os << "chemistry_slab: n_H = " << nH << " cm^-3, T = " << T << " K; initial number densities [cm^-3]:";
    for (int k = 0; k < s.ns; ++k) {
        const std::string el = sp[k].elements.begin()->first;
        if (!ground.count(el)) amrex::Abort("chemistry_slab: the element " + el + " has no neutral ground-state species");
        int others = 0;
        for (int q = 0; q < s.ns; ++q) others += (q != ground[el] && sp[q].elements.begin()->first == el);
        const Real n_el = abundance(p, el) * nH;
        const Real n = (k == ground[el]) ? n_el * (1.0 - seed * others) : n_el * seed;
        s.rho[k] = n * sp[k].mass_u * Tulip::Chem::Const::m_u / u.rho0();
        s.p[k] = (1.0 + sp[k].Z) * n * k_B * T / u.P0();      // a charged fluid carries the pressure of its electrons (EqualTemperature)
        os << " " << sp[k].name << " " << n;
    }
    amrex::Print() << os.str() << "\n";
    return s;
}
} // namespace

const Setup& hostSetup(const Tulip::ProblemParams& p) {
    static const Setup s = [&] {
        Setup x = makeSetup(p);
#if defined(AMREX_USE_GPU)
        amrex::Gpu::memcpy_from_host_to_device_global_async(g_setup, &x, sizeof(Setup));
        amrex::Gpu::streamSynchronize();
#else
        g_setup = x;
#endif
        return x;
    }();
    return s;
}

} // namespace Slab

namespace Tulip {

// Every process of the chemistry file is switched on; the file must have the four kinds of blocks (the run stops otherwise).
// The charged fluids carry their electrons at the temperature of the ions (the electron model of the template networks).
void ProblemSetupPhysics(PhysicsConfig& config) {
    config.electron_model = ElectronModel::EqualTemperature;
    config.enable_chemical_reactions = true;
    config.enable_photoionization = true;
    config.enable_radiative_cooling = true;
    config.enable_collisional_coupling = true;
}

// Code units: the length of the box, the mass density of the hydrogen, 10 km/s, the atomic mass unit
CodeUnits ProblemCodeUnits(const ProblemParams& params) {
    return CodeUnits(params.get("length_cm", 1.0e10), params.get("n_h_cm3", 1.0e8) * PhysicalConstants::m_u_cgs, 1.0e6, PhysicalConstants::m_u_cgs);
}

void ProblemSetupSources(SourceManager& sm, const ProblemParams& params) {
    amrex::ignore_unused(sm);
    Slab::hostSetup(params);     // computed here, before any kernel uses it
}

void ProblemDeclareParameters(ParameterSet& p) {
    p.group("the box (code units: length_cm, n_h_cm3 m_u, 10 km/s)");
    p.declare("length_cm", 1.0e10, "[cm] length of the box along the rays (x)").min(0.0);
    p.declare("n_h_cm3", 1.0e8, "[cm^-3] number density of hydrogen nuclei").min(0.0);
    p.declare("t_k", 8000.0, "[K] initial temperature").min(0.0);
    p.declare("orbit_au", 0.05, "[au] distance from the star: the [spectrum] of the chemistry files of chemistry/ reads it").min(0.0);
    p.declare("seed_fraction", 1.0e-8, "NUMERICAL: initial fraction of each element in each of its other species").min(0.0);
    p.group("abundances relative to H (number); a key is needed for every element of the chemistry file");
    p.declare("abund_he", 0.0851, "He/H (Asplund et al. 2009, as the primordial network)").min(0.0);
    p.declare("abund_d", 2.0e-5, "D/H (protosolar, Geiss & Gloeckler 1998)").min(0.0);
    p.declare("abund_c", 2.884e-4, "C/H (Asplund et al. 2021: log eps = 8.46)").min(0.0);
    p.declare("abund_o", 4.898e-4, "O/H (Asplund et al. 2021: 8.69)").min(0.0);
    p.declare("abund_mg", 3.548e-5, "Mg/H (Asplund et al. 2021: 7.55)").min(0.0);
    p.declare("abund_ca", 1.995e-6, "Ca/H (Asplund et al. 2021: 6.30)").min(0.0);
    p.declare("abund_fe", 2.884e-5, "Fe/H (Asplund et al. 2021: 7.46)").min(0.0);
}

} // namespace Tulip
