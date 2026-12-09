/**
 * @file test_chemistry_file.cpp
 * @brief Unit tests of the TULIP chemistry file (src/Physics/Chemistry): the rate laws against their formulas, the hydrogen
 *        network of Problems/hydrogen_escape_2D against the numbers of its sources (spectrum, cross sections, photoelectron fits of
 *        Gillet et al. 2023), the on-the-spot sharing of recombination photons, the momentum symmetry of the collision laws, and
 *        the rejection of wrong files (run with --reject <case>: the case must stop with its message; tests/run_unit_tests.sh).
 */
#include "src/Physics/Chemistry/ChemistryModel.H"
#include "src/Core/ProblemInterface.H"
#include "src/Physics/Radiation/PhotoChemistry.H"
#include <AMReX.H>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <string>

using namespace Tulip;
using namespace Tulip::Chem;

namespace {
int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::cout << (ok ? "  [PASS] " : "  [FAIL] ") << what << "\n";
    if (!ok) ++g_fail;
}
bool close(double a, double b, double rtol) { return std::fabs(a - b) <= rtol * std::max(std::fabs(a), std::fabs(b)); }

std::string writeFile(const std::string& name, const std::string& text) {
    const std::string path = "test_chem_" + name + ".chem";
    std::ofstream(path) << text;
    return path;
}

const char* kHead = "[network]\nformat = 2\ntitle = test\n"
                    "[species H]\nmass = 1.008\ncharge = 0\ngamma = 5/3\nelement = H\nref = r\n"
                    "[species Hp]\nmass = 1.008\ncharge = 1\ngamma = 5/3\nelement = H\nref = r\n"
                    "[species He]\nmass = 4.0026\ncharge = 0\ngamma = 5/3\nelement = He\nref = r\n"
                    "[species Hep]\nmass = 4.0026\ncharge = 1\ngamma = 5/3\nelement = He\nref = r\n";

void testLaws() {
    std::cout << "rate laws against their formulas\n";
    const double Ts[] = {50.0, 3.0e3, 1.0e4, 2.0e6};
    for (double T : Ts) {
        RateLaw L;
        L.id = static_cast<int>(Law::Power); L.p[0] = 2.59e-13; L.p[1] = -0.7; L.p[2] = 1.0e4;
        check(close(evalLaw(L, T), 2.59e-13 * std::pow(T / 1.0e4, -0.7), 1e-14), "POWER at T = " + std::to_string(T));
        L.id = static_cast<int>(Law::Kooij); L.p[0] = 1.75e-11; L.p[1] = -0.75; L.p[2] = 128000.0; L.p[3] = 300.0;
        check(close(evalLaw(L, T), 1.75e-11 * std::pow(T / 300.0, -0.75) * std::exp(-128000.0 / T), 1e-14), "KOOIJ");
        L.id = static_cast<int>(Law::KooijCen); L.p[0] = 7.5e-19; L.p[1] = 0.0; L.p[2] = 118348.0; L.p[3] = 1.0;
        check(close(evalLaw(L, T), 7.5e-19 * std::exp(-118348.0 / T) / (1.0 + std::sqrt(T / 1.0e5)), 1e-14), "KOOIJ_CEN");
        L.id = static_cast<int>(Law::HuiGnedin); L.p[0] = 2 * 2.753e-14; L.p[1] = 1.5; L.p[2] = 2.740; L.p[3] = 0.407; L.p[4] = 2.242; L.p[5] = 2 * 631515.0;
        const double lam = 2 * 631515.0 / T;
        check(close(evalLaw(L, T), 2 * 2.753e-14 * std::pow(lam, 1.5) / std::pow(1.0 + std::pow(lam / 2.740, 0.407), 2.242), 1e-14), "HUI_GNEDIN");
        L.id = static_cast<int>(Law::Dielectronic); L.p[0] = 1.24e-13; L.p[1] = -1.5; L.p[2] = 470000.0; L.p[3] = 0.3; L.p[4] = 94000.0;
        check(close(evalLaw(L, T), 1.24e-13 * std::pow(T, -1.5) * std::exp(-470000.0 / T) * (1.0 + 0.3 * std::exp(-94000.0 / T)), 1e-14), "DIELECTRONIC");
        // EXCITATION with the exact prefactor and Ry: 8.629e-6 T^-1/2 exp(-dE/kT) Upsilon / g
        const double a = 2.0 * std::sqrt(Const::pi) * std::pow(PhysicalConstants::a0_cgs, 2) * PhysicalConstants::alpha_fs * PhysicalConstants::c_cgs;
        L.id = static_cast<int>(Law::Excitation); L.p[0] = a; L.p[1] = PhysicalConstants::Ry_eV; L.p[2] = 19.81; L.p[3] = 1.0;
        L.p[4] = 1.0; L.p[5] = 0.06703; L.p[6] = -2.673e-6; L.p[7] = -0.03584; L.p[8] = -3.880e-4;
        const double ups = 0.06703 * std::exp(-2.673e-6 * T) - 0.03584 * std::exp(-3.880e-4 * T);
        check(close(evalLaw(L, T), 8.629132e-6 / std::sqrt(T) * std::exp(-19.81 / (Const::k_B_eV * T)) * ups, 1e-6), "EXCITATION = 8.629e-6 T^-1/2 ...");
    }
}

void testHydrogenFile() {
    std::cout << "hydrogen network (Problems/hydrogen_escape_2D/hydrogen.chem)\n";
    ProblemParams prm;
    prm.set("orbit_AU", 0.045);
    const ChemistryData d = readChemistryFile("Problems/hydrogen_escape_2D/hydrogen.chem", prm);
    check(d.species.size() == 2 && d.reactions.size() == 2 && d.bins.size() == 20 && d.absorbers.size() == 1, "2 species, 2 reactions, 20 bins, 1 absorber");
    check(close(d.bins[0].E_eV, 318.18 + 13.6, 1e-15), "bin 0: photon energy E0 + 13.6 eV");
    check(close(d.bins[0].flux, 5.765e-3 * 44.85 / (0.045 * 0.045), 1e-12), "bin 0: SOLID flux scaled to 0.045 au");
    check(close(d.absorbers[0].sigma[19], 5.847e-18, 1e-15), "bin 19: H cross section of the table");
    check(d.species[0].thermal == 2.0 && d.species[1].thermal == 1.0, "H+ carries its electron (thermal = 2)");

    // the model, with the code units of the problem: the photoelectron outcome
    ChemistryModel::load("Problems/hydrogen_escape_2D/hydrogen.chem", prm, CodeUnits(3.85e9, 1.326e-10, 1.2826863e6, PhysicalConstants::m_p_cgs));
    const ChemistryModel& m = *ChemistryModel::get();
    PhotoCellState cell;
    PhotoQuery q;
    for (int b = 0; b < 20; ++b) {
        PhotoOutcome o;
        q.bin = b; q.channel = 0;
        cell.x_e = 1.0;
        m.photoelectronOutcome(q, cell, o);
        check(o.eta == 1.0 && o.yield[0] == 0.0, "fully ionized gas: eta = 1, Phi = 0, bin " + std::to_string(b));
    }
    for (int b = 12; b < 20; ++b) for (double xe : {1e-4, 1e-3, 0.05, 0.5}) {
        PhotoOutcome o; q.bin = b; cell.x_e = xe; m.photoelectronOutcome(q, cell, o);
        check(o.eta == 1.0, "E0 < 10.2 eV: eta = 1 (bin " + std::to_string(b) + ")");
    }
    for (int b = 10; b < 20; ++b) for (double xe : {1e-4, 1e-3, 0.05, 0.5}) {
        PhotoOutcome o; q.bin = b; cell.x_e = xe; m.photoelectronOutcome(q, cell, o);
        check(o.yield[0] == 0.0, "E0 < 13.6 eV: Phi = 0 (bin " + std::to_string(b) + ")");
    }
    PhotoOutcome o; q.bin = 0; cell.x_e = 1.0e-4; m.photoelectronOutcome(q, cell, o);
    check(o.yield[0] > 12.0 && o.yield[0] < 15.0 && o.eta > 0.08 && o.eta < 0.16, "soft X-rays in neutral gas: Phi ~ 13.5, eta ~ 13 %");
    // the collision law of the file (RESONANT, Schunk & Nagy 2009, Table 4.5): nu_in = 2.65e-10 n_H T_r^1/2 (1 - 0.083 log10 T_r)^2,
    // the engine's nu = nu_in t0 (rho1 + rho2) / rho2 (H+ is the first fluid)
    const CollisionTable& t = m.collisionTable();
    const double nu = collisionRate(t, 0, 1, 0.3, 0.7, 1.0, 1.0, 2.0);
    const double Tr = (t.T0 > t.T_min) ? t.T0 : t.T_min, n_H = 0.7 / t.m_code[1] * t.n0, f = 1.0 - 0.083 * std::log10(Tr);
    const double nu_in = 2.65e-10 * n_H * std::sqrt(Tr) * f * f;
    check(close(nu, nu_in * t.t0 * (0.3 + 0.7) / 0.7, 1e-12), "RESONANT H+ - H: nu = nu_in t0 (rho1 + rho2) / rho2");
}

void testCollisionSymmetry() {
    std::cout << "collision laws: rho_1 nu_12 = rho_2 nu_21\n";
    CollisionTable t{};
    t.n0 = 1.0e10; t.T0 = 1.0e4; t.V0 = 1.0e6; t.t0 = 1.0; t.T_min = 1.0;
    t.sp[0] = CollisionSpecies{1.008 * Const::m_u, 1.008, 1.0, 0.0};
    t.sp[1] = CollisionSpecies{4.0026 * Const::m_u, 4.0026, 0.0, 1.383 * std::pow(PhysicalConstants::a0_cgs, 3)};
    t.m_code[0] = 1.008; t.m_code[1] = 4.0026;
    for (int id : {static_cast<int>(CollLaw::Langevin), static_cast<int>(CollLaw::Resonant), static_cast<int>(CollLaw::HardSphere)}) {
        CollisionLaw L; L.id = id; L.p[0] = (id == static_cast<int>(CollLaw::Langevin)) ? 2.21 : 1.0e-10; L.p[1] = 0.08;
        t.law[0][1] = t.law[1][0] = L;
        t.ion_first[0][1] = t.ion_first[1][0] = 0;
        // the engine's nu is symmetric (nu mu_rho = rho_1 nu_12 = rho_2 nu_21)
        const double a = collisionRate(t, 0, 1, 0.2, 0.9, 1.3, 0.7, 1.5), b = collisionRate(t, 1, 0, 0.9, 0.2, 0.7, 1.3, 1.5);
        check(close(a, b, 1e-13), "law " + std::to_string(id) + ": nu(s1, s2) = nu(s2, s1)");
    }
}

void testOnSpot() {
    std::cout << "ONSPOT: the photons of the parent are shared by n sigma\n";
    const std::string f = writeFile("onspot", std::string(kHead) +
        "[bin b]\nenergy = 50\nflux = 1\nref = r\n"
        "[photoionization H]\nproduct = Hp\ncross_section = CONST 2e-18\nthreshold = 13.6\nref = r\n"
        "[photoionization He]\nproduct = Hep\ncross_section = CONST 6e-18\nthreshold = 24.6\nref = r\n"
        "[reaction rec]\nequation = Hep + e- => He + hv\nrate = POWER 1e-12, 0, 1\nphoton_energy = 30\nref = r\n"
        "[reaction]\nequation = H + hv => Hp + e-\nrate = ONSPOT rec\nref = r\n"
        "[reaction]  # a comment after a header\nequation = He + hv => Hep + e-   # and after a value\n"
        "rate = ONSPOT \\\n  rec\nref = r\n");
    ProblemParams prm;
    const ChemistryData d = readChemistryFile(f, prm);
    check(d.reactions[1].onspot_sigma == 2e-18 && d.reactions[2].onspot_sigma == 6e-18, "cross sections at the photon energy");
    check(close(d.reactions[1].eenergy_eV, 30.0 - 13.6, 1e-14), "electron_energy defaults to E - threshold");
    std::remove(f.c_str());
}

void testAtomicLaws() {
    std::cout << "atomic-data laws (RR_BADNELL, DR_BADNELL, VORONOV, KINGDON_FERLAND) against their formulas\n";
    for (double T : {30.0, 3.0e3, 1.0e4, 2.0e6}) {
        const std::string Ts = " at T = " + std::to_string(T);
        RateLaw L;
        // Badnell (2006) RR, O+ -> O (Z = 8, N = 7, ground level)
        L.id = static_cast<int>(Law::RrBadnell);
        const double A = 6.622e-11, B = 0.6109, T0 = 4.136, T1 = 4.214e6, C = 0.4093, T2 = 8.770e4;
        L.p[0] = A; L.p[1] = B; L.p[2] = T0; L.p[3] = T1; L.p[4] = C; L.p[5] = T2;
        const double Bp = B + C * std::exp(-T2 / T);
        const double rr = A / (std::sqrt(T / T0) * std::pow(1 + std::sqrt(T / T0), 1 - Bp) * std::pow(1 + std::sqrt(T / T1), 1 + Bp));
        check(close(evalLaw(L, T), rr, 1e-13), "RR_BADNELL" + Ts);
        // Badnell DR, O+ -> O: 4 pairs, the other pairs zero
        RateLaw D;
        D.id = static_cast<int>(Law::DrBadnell);
        const double c[4] = {5.629e-8, 2.550e-7, 6.173e-4, 1.627e-4}, E[4] = {5.395e3, 1.770e4, 1.671e5, 2.687e5};
        double dr = 0.0;
        for (int i = 0; i < 4; ++i) { D.p[2 * i] = c[i]; D.p[2 * i + 1] = E[i]; dr += c[i] * std::exp(-E[i] / T); }
        check(close(evalLaw(D, T), dr * std::pow(T, -1.5), 1e-13), "DR_BADNELL" + Ts);
        // Voronov (1997), O I: dE 13.6, P 0, A 3.59e-8, X 0.073, K 0.34 (cfit.f)
        RateLaw V;
        V.id = static_cast<int>(Law::Voronov);
        V.p[0] = 13.6; V.p[1] = 0.0; V.p[2] = 3.59e-8; V.p[3] = 0.073; V.p[4] = 0.34;
        const double U = 13.6 / (Const::k_B_eV * T);
        const double vor = U > 700 ? 0.0 : 3.59e-8 / (0.073 + U) * std::pow(U, 0.34) * std::exp(-U);
        check(vor == 0.0 ? evalLaw(V, T) == 0.0 : close(evalLaw(V, T), vor, 1e-13), "VORONOV (P = 0)" + Ts);
        V.p[0] = 8.2; V.p[1] = 1.0; V.p[2] = 1.88e-7; V.p[3] = 0.376; V.p[4] = 0.25;   // Si I, P = 1
        const double U2 = 8.2 / (Const::k_B_eV * T);
        const double vor2 = U2 > 700 ? 0.0 : 1.88e-7 * (1 + std::sqrt(U2)) / (0.376 + U2) * std::pow(U2, 0.25) * std::exp(-U2);
        check(vor2 == 0.0 ? evalLaw(V, T) == 0.0 : close(evalLaw(V, T), vor2, 1e-13), "VORONOV (P = 1)" + Ts);
        // Kingdon & Ferland (1996), Mg + H+ -> Mg+ + H: a 9.76e-3, b 3.14, c 55.54, d -1.12, 5e3 - 3e4 K, no exponential factor
        RateLaw K;
        K.id = static_cast<int>(Law::KingdonFerland);
        K.p[0] = 9.76e-3; K.p[1] = 3.14; K.p[2] = 55.54; K.p[3] = -1.12; K.p[4] = 5.0e3; K.p[5] = 3.0e4; K.p[6] = 0.023;
        const double t = std::min(std::max(T, 5.0e3), 3.0e4) / 1.0e4;
        const double kf = 9.76e-12 * std::pow(t, 3.14) * (1 + 55.54 * std::exp(-1.12 * t)) * std::exp(-0.023e4 / T);
        check(close(evalLaw(K, T), kf, 1e-13), "KINGDON_FERLAND (clamped to T1 - T2 inside, exponential at T)" + Ts);
    }
    // the same laws read from a file, and an O+ + H file reaction with them
    const std::string f = writeFile("atomic", std::string(kHead) +
        "[reaction rr]\nequation = Hp + e- => H\nrate = RR_BADNELL 8.318E-11 0.7472 2.965E+00 7.001E+05 0 0\nref = r\n"
        "[reaction dr]\nequation = Hep + e- => He\nrate = DR_BADNELL 1.417E-03 4.6e5, 2.235E-04 5.5e5\nref = r\n"
        "[reaction ci]\nequation = H + e- => Hp + e- + e-\nrate = VORONOV 13.6 0 2.91E-08 0.2320 0.39\nref = r\n"
        "[reaction ct]\nequation = Hep + H => He + Hp\nrate = KINGDON_FERLAND 7.47e-6 2.06 9.93 -3.89 6e3 1e5 0\n"
        "temperature = pair\ninherit = Hep=He H=Hp\nref = r\n");
    ProblemParams prm;
    const ChemistryData d = readChemistryFile(f, prm);
    check(d.reactions.size() == 4 && d.reactions[1].law.p.size() == 4 && d.reactions[3].law.p.size() == 7, "the four laws are read, DR_BADNELL with 2 pairs");
    std::remove(f.c_str());
}

void testVernerTotal() {
    std::cout << "VERNER_TOTAL: Verner's phfit2 against VERNER and an independent port (chemistry/tools/verner_phfit2.py)\n";
    std::string bins;
    const double Es[] = {6.2, 8.0, 12.0, 14.0, 17.0, 20.0, 30.0, 70.0, 300.0, 400.0, 600.0, 900.0};
    for (double E : Es) bins += "[bin b" + std::to_string(static_cast<int>(E)) + "]\nenergy = " + std::to_string(E) + "\nflux = 1\nref = r\n";
    const std::string f = writeFile("verner", std::string(kHead) + bins +
        "[photoionization H]\nproduct = Hp\ncross_section = VERNER_TOTAL 1 1\nthreshold = 13.6\nref = r\n"
        "[photoionization He]\nproduct = Hep\ncross_section = VERNER_TOTAL 26 26\nthreshold = 6\nref = r\n"
        "[photoionization Hep]\nproduct = He\ncross_section = VERNER_TOTAL 20 20\nthreshold = 6\nref = r\n"
        "[photoionization Hp]\nproduct = H\ncross_section = VERNER_TOTAL 8 8\nthreshold = 13.6\nref = r\n");
    ProblemParams prm;
    const ChemistryData d = readChemistryFile(f, prm);
    auto sig = [&](int a, double E) { for (size_t b = 0; b < d.bins.size(); ++b) if (d.bins[b].E_eV == E) return d.absorbers[a].sigma[b]; return -1.0; };
    for (double E : {14.0, 20.0, 70.0, 300.0}) {
        const double x = E / 4.298e-1, F = (x - 1) * (x - 1) * std::pow(x, 0.5 * 2.963 - 5.5) * std::pow(1 + std::sqrt(x / 3.288e1), -2.963);
        check(close(sig(0, E), 5.475e4 * 1e-18 * F, 1e-12), "H: VERNER_TOTAL 1 1 = VERNER of H at " + std::to_string(E) + " eV");
    }
    // python3 chemistry/tools/verner_phfit2.py phfit2.f --sigma Z N E ... [Mb]
    const struct { int a; double E, mb; } ref[] = {
        {1, 8.0, 5.6586548996}, {1, 30.0, 4.7630052806}, {1, 300.0, 1.1811472906}, {1, 900.0, 1.0585955851},     // Fe I (3d, 3p, 2p)
        {2, 6.2, 6.7705119640}, {2, 30.0, 1.6022935535e-1}, {2, 400.0, 2.3160758897},                          // Ca I (3d absent)
        {3, 14.0, 2.5117010556}, {3, 30.0, 1.0945570898e1}, {3, 600.0, 4.1808212727e-1}};                     // O I (above the K edge)
    for (const auto& r : ref) check(close(sig(r.a, r.E), r.mb * 1e-18, 1e-6), "absorber " + std::to_string(r.a) + " at " + std::to_string(r.E) + " eV: phfit2 port");
    std::remove(f.c_str());
}

int reject(const std::string& c) {
    std::string body;
    const std::string R = "[reaction]\nequation = ";
    if (c == "noref") body = "[constants]\nx = 1\n";
    else if (c == "element") body = R + "H => Hep + e-\nrate = CONST 1\ntemperature = none\nref = r\n";
    else if (c == "charge") body = R + "H => Hp\nrate = CONST 1\ntemperature = none\nref = r\n";
    else if (c == "law") body = R + "Hp + e- => H\nrate = ARRHENIUS 1 2 3\nref = r\n";
    else if (c == "nparams") body = R + "Hp + e- => H\nrate = KOOIJ 1 2 3\nref = r\n";
    else if (c == "rule") body = R + "Hp + He => H + Hep\nrate = CONST 1\ntemperature = pair\nref = r\n";
    else if (c == "name") body = "[constants]\nref = r\nx = 2*nonsense\n";
    else if (c == "temp") body = R + "Hp + He => H + Hep\nrate = CONST 1\ninherit = Hp=H He=Hep\nref = r\n";
    else if (c == "key") body = R + "Hp + e- => H\nrate = POWER 1 -0.5 1\ntemp = te\nref = r\n";
    else if (c == "twice") body = R + "Hp + e- => H\nrate = POWER 1 -0.5 1\nrate = POWER 1 -0.5 1\nref = r\n";
    else if (c == "line") body = R + "Hp + e- => H\nPOWER 1 -0.5 1\nref = r\n";
    else if (c == "block") body = "[reactions]\nequation = Hp + e- => H\n";
    else if (c == "format") body = "";
    else if (c == "drpairs") body = R + "Hp + e- => H\nrate = DR_BADNELL 1e-3 4e5 2e-4\nref = r\n";
    else if (c == "kfrange") body = R + "Hp + e- => H\nrate = KINGDON_FERLAND 1 0 0 0 1e4 1e3 0\nref = r\n";
    else if (c == "vernerzn") body = "[bin b]\nenergy = 20\nflux = 1\nref = r\n[photoionization H]\nproduct = Hp\ncross_section = VERNER_TOTAL 1 2\nthreshold = 13.6\nref = r\n";
    else if (c == "clamp") body = R + "Hp + e- => H\nrate = POWER 1 -0.5 1\nclamp_T = 10 1e5\nref = Smith (2000)\n";
    else return 2;
    std::string head = kHead;
    if (c == "format") head.replace(head.find("format = 2"), 10, "format = 1");
    const std::string f = writeFile("reject_" + c, head + body);
    ProblemParams prm;
    readChemistryFile(f, prm);
    return 0;   // not reached when the file is rejected
}
} // namespace

int main(int argc, char* argv[]) {
    if (argc >= 3 && std::string(argv[1]) == "--reject") {
        amrex::Initialize(argc, argv, false);
        return reject(argv[2]);
    }
    amrex::Initialize(argc, argv, false);
    testLaws();
    testHydrogenFile();
    testCollisionSymmetry();
    testOnSpot();
    testAtomicLaws();
    testVernerTotal();
    amrex::Finalize();
    std::cout << (g_fail == 0 ? "ALL PASS" : std::to_string(g_fail) + " FAILED") << "\n";
    return g_fail == 0 ? 0 : 1;
}
