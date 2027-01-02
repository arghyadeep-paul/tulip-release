/**
 * @file physics.cpp (electron_test)
 * @brief Species set, electron model and the electron-species exchange of the electron verification problem.
 *
 * Species (selected at run time):  A = ion (mass 1, Z = 1);  B = second ion (mass problem.mass_b, charge
 * problem.charge_b) if problem.nspecies = 2;  N = neutral (mass 1) if problem.with_neutral = 1.
 */

#include "src/Core/ProblemInterface.H"
#include <AMReX_ParmParse.H>
#include <string>

#ifndef ELECTRON_TEST_MODEL
#define ELECTRON_TEST_MODEL Evolved   // an enumerator of ElectronModel: None, Evolved or EqualTemperature
#endif

namespace Tulip {

void ProblemSetupPhysics(PhysicsConfig& config) {
    amrex::ParmParse pp("problem");
    int nsp = 1, with_neutral = 0;
    double mass_b = 4.0, charge_b = 1.0, gamma_i = 5.0 / 3.0;
    pp.query("nspecies", nsp);
    pp.query("with_neutral", with_neutral);
    pp.query("mass_b", mass_b);
    pp.query("charge_b", charge_b);
    pp.query("gamma_i", gamma_i);

    config.addSpecies("A", 1.0, 1.0, gamma_i);
    if (nsp > 1) config.addSpecies("B", mass_b, charge_b, gamma_i);
    if (with_neutral) config.addSpecies("N", 1.0, 0.0, gamma_i);

    // The electron model is fixed when the problem is built. The default is the evolved electrons; the variants without electrons
    // and with T_e = T_i are built with  make ELECTRON_MODEL=None  /  make ELECTRON_MODEL=EqualTemperature  (GNUmakefile; each variant
    // has its own build directory and executable, tests/verify_electron_model.py uses them)
    config.electron_model = ElectronModel::ELECTRON_TEST_MODEL;
    config.has_body_force = true;
    double nu_in = 0.0;
    pp.query("nu_in", nu_in);
    config.enable_collisional_coupling = (nu_in > 0.0);
}

/// Constant collision frequency problem.nu_in of the ion-neutral pair (test model of the engine)
AMREX_GPU_HOST_DEVICE
Real ProblemCollisionRate(int s1, int s2, Real rho1, Real rho2, const Vector3& u1, const Vector3& u2, Real T1, Real T2,
                          Real v_rel, const ProblemParams& params) {
    amrex::ignore_unused(s1, s2, rho1, rho2, u1, u2, T1, T2, v_rel);
    return params.get("nu_in", 0.0);
}

/// Thermal exchange coefficient C_es [energy / (volume time temperature)] between the electrons and species s:
/// constant frequencies problem.nu_ei (ions, per ion) and problem.nu_en (neutrals, per neutral): C = nu n_s.
/// This is a test model of the exchange; a production problem uses the Spitzer rate (Templates).
Real ProblemElectronExchangeRate(int s, const ElectronCellState& cell, const ProblemParams& params) {
    const Real nu = (cell.Z[s] > 0.0) ? params.get("nu_ei", 0.0) : params.get("nu_en", 0.0);
    return nu * cell.n[s];
}

// =============================================================================
// Keys of the [problem] section of tulip.params (an unknown key is an error; a key the deck omits takes the default below).
// The deck uses problem.<key> lines (ParmParse names); the modes are those of icbc.cpp.
// =============================================================================
void ProblemDeclareParameters(ParameterSet& p) {
    p.group("species (physics.cpp, icbc.cpp)");
    p.declareInt("nspecies", 1, "number of ion species: 1 (A) or 2 (A and B)").min(1).max(2);
    p.declareInt("with_neutral", 0, "1 adds a neutral species N").min(0).max(1);
    p.declare("mass_b", 4.0, "mass of the second ion B").min(0.0);
    p.declare("charge_b", 1.0, "charge state of the second ion B");
    p.declare("gamma_i", 5.0 / 3.0, "adiabatic index of the ions").min(1.0);
    p.declare("gamma_e", 5.0 / 3.0, "adiabatic index of the electrons of the initial state (must equal config.gamma_e)").min(1.0);
    p.declare("fA", 1.0, "mass fraction of species A in the initial state");
    p.declare("fB", 0.0, "mass fraction of species B");
    p.declare("fN", 0.0, "mass fraction of the neutral N");
    p.group("initial state");
    p.declareInt("mode", 0, "0 ion-acoustic wave, 1 shock tube, 2 Orszag-Tang, 3 hydrostatic atmosphere, 4 checkerboard in the electron temperature, 5 uniform plasma with T_e != T_i (relaxation), 6 two-temperature entropy wave, 7 ion-neutral-electron wave").min(0).max(7);
    p.declare("rho0", 1.0, "reference density").min(0.0);
    p.declare("Ti", 1.0, "ion temperature");
    p.declare("Te", 1.0, "electron temperature");
    p.declare("amp", 1.0e-3, "amplitude of the wave (modes 0 and 6)");
    p.declare("nwave", 1.0, "number of wavelengths in the box (modes 0, 6 and 7)");
    p.declare("p_factor", 1.0, "multiplies the pressure: 1 for none / evolved, 1 + Z for EqualTemperature (total pressure of the fluid with its electrons)");
    p.declare("Bx", 0.0, "magnetic field components");
    p.declare("By", 0.0, "");
    p.declare("Bz", 0.0, "");
    p.declare("xmin", 0.0, "left end of the box (shock tube discontinuity at the middle)");
    p.declare("xmax", 1.0, "right end of the box");
    p.declare("rho_L", 1.0, "shock tube (mode 1): density left");
    p.declare("rho_R", 0.125, "shock tube: density right");
    p.declare("Ti_L", 1.0, "shock tube: ion temperature left");
    p.declare("Ti_R", 0.8, "shock tube: ion temperature right");
    p.declare("Te_L", 1.0, "shock tube: electron temperature left");
    p.declare("Te_R", 0.8, "shock tube: electron temperature right");
    p.declare("gy", 0.0, "acceleration along -y (body force; mode 3, the atmosphere, needs gy > 0)");
    p.declare("chk", 0.5, "mode 4: amplitude of the 2-dx checkerboard in the electron temperature");
    p.declare("dxc", 1.0, "mode 4: cell size (the checkerboard changes sign from cell to cell)");
    p.group("electron-species exchange (ProblemElectronExchangeRate)");
    p.declare("nu_ei", 0.0, "electron-ion collision frequency per ion").min(0.0);
    p.declare("nu_en", 0.0, "electron-neutral collision frequency per neutral").min(0.0);
    p.declare("nu_in", 0.0, "ion-neutral collision frequency (constant, MultiFluidCollisionEngine; ProblemCollisionRate)").min(0.0);
    p.group("modes 6 and 7");
    p.declare("u0", 1.0, "mode 6: velocity of the advected structure");
    for (const char* q : {"rho", "vx", "p"})
        for (const char* sp : {"A", "N"}) {
            p.declare(std::string("s_") + q + "_" + sp, 0.0, "mode 7: coefficient of sin(kx) of species " + std::string(sp));
            p.declare(std::string("c_") + q + "_" + sp, 0.0, "mode 7: coefficient of cos(kx) of species " + std::string(sp));
        }
    p.declare("s_Te", 0.0, "mode 7: coefficient of sin(kx) of the electron temperature");
    p.declare("c_Te", 0.0, "mode 7: coefficient of cos(kx) of the electron temperature");
    p.group("refinement boxes (ProblemTagCell); give tag_x0 to switch them on");
    p.declareOptional("tag_x0", "level 0: lower x of the tagged box (the other three edges follow)");
    p.declare("tag_x1", 0.0, "level 0: upper x"); p.declare("tag_y0", 0.0, "level 0: lower y"); p.declare("tag_y1", 0.0, "level 0: upper y");
    p.declareOptional("tag1_x0", "level 1: lower x of the tagged box (the other three edges follow)");
    p.declare("tag1_x1", 0.0, "level 1: upper x"); p.declare("tag1_y0", 0.0, "level 1: lower y"); p.declare("tag1_y1", 0.0, "level 1: upper y");
    p.declareOptional("amr_thresh", "density-jump refinement threshold (default 0.1) when no box is given");
}

} // namespace Tulip
