/**
 * @file test_photo_engine.cpp
 * @brief Verification of the generic photoionization engine (PhotoChemistry + PhotoionizationEngine).
 *
 *  1. Absorbed photon rate equals sum_b F_b (1 - exp(-alpha_b dx)) / dx for thin and thick cells.
 *  2. Mass, momentum and energy conservation of the right-hand side (with a multi-charge-state chain
 *     H -> H+, He -> He+ -> He++, a pure absorber, secondary ionizations and a photoelectron model).
 *  3. Channel bookkeeping: rate coefficients of the conversions against independent closed forms.
 *  4. Radiation pressure: momentum f = Ndot E_b / c along +x and its work on the absorber.
 *  5. Heat recipients (channel PhotoHeating): default number-density weights, custom ProblemEnergyRouting, evolved electrons.
 *  6. Energy-budget guard of the photoelectron outcome: clipping keeps sum Y I <= (1 - eta) E0.
 *  7. Single-cell CVODE integration against a high-order reference solution of the same ODE.
 *  8. A nearly empty absorber (rho < 1e-100 of the cell density) is inert: the right-hand side stays finite when its momentum is
 *     changed by an increment of the difference-quotient Jacobian, and the CVODE integration of the cell succeeds.
 */

#include <AMReX.H>
#include <AMReX_Print.H>

#include "src/Core/Types.H"
#include "src/Core/Species.H"
#include "src/Core/ProblemInterface.H"
#include "src/Numerics/SundialsOdeSolver.H"
#include "src/Physics/Sources/PhotoionizationEngine.H"

#include <cmath>
#include <iostream>
#include <memory>
#include <vector>

using namespace Tulip;

static int g_failed = 0;
#define CHECK(cond, msg) do { if (!(cond)) { std::cerr << "  [FAIL] " << msg << " (line " << __LINE__ << ")\n"; ++g_failed; } } while (0)
static bool close(Real a, Real b, Real tol) {
    return std::abs(a - b) <= tol * std::max({Real(1.0e-300), std::abs(a), std::abs(b)});
}

// ---------------------------------------------------------------------------------------------
// Problem hooks of this test (strong definitions override the weak defaults)
// ---------------------------------------------------------------------------------------------
static Real g_eta = 0.6;
static const Real kE = 0.5;             // code energy of 1 eV in this test (the module itself is in code units)
static Real g_yield_per_energy = 0.02 / kE;   // secondary ionizations of channel 0 per code energy of E0 (0.02 per eV)
static bool g_custom_heat = false;

namespace Tulip {
void ProblemPhotoelectronOutcome(const PhotoQuery& q, const PhotoCellState& cell, PhotoOutcome& out, const ProblemParams&) {
    amrex::ignore_unused(cell);
    out.eta = g_eta;
    out.yield[0] = g_yield_per_energy * q.excess_energy;   // secondary ionizations of H, whichever channel absorbed
}
bool ProblemEnergyRouting(EnergyChannel channel, const ElectronCellState& cell, EnergyRouting& r, const ProblemParams&) {
    if (!g_custom_heat || channel != EnergyChannel::PhotoHeating) return false;
    for (int s = 0; s < cell.num_species; ++s) r.w[s] = 0.0;
    r.w[1] = 3.0; r.w[2] = 1.0;   // H and He share the heat 3 : 1
    return true;
}
} // namespace Tulip

// ---------------------------------------------------------------------------------------------
struct Setup {
    SpeciesRegistry reg;
    std::shared_ptr<PhotoChemistry> chem;
    std::shared_ptr<PhotoionizationEngine> eng;
    amrex::Geometry geom;
    Real dx{1.0};
    int nb{3};
    std::vector<Real> flux{2.0, 1.5, 0.5};
};

static Setup makeSetup(bool rad_pressure = false) {
    Setup S;
    auto eos = std::make_shared<IdealGasEOS>(5.0 / 3.0);
    S.reg.addSpecies(Species(0, "H+",   1.0, 1.0, true,  eos));
    S.reg.addSpecies(Species(1, "H",    1.0, 0.0, false, eos));
    S.reg.addSpecies(Species(2, "He",   4.0, 0.0, false, eos));
    S.reg.addSpecies(Species(3, "He+",  4.0, 1.0, true,  eos));
    S.reg.addSpecies(Species(4, "He++", 4.0, 2.0, true,  eos));

    S.chem = std::make_shared<PhotoChemistry>();
    auto& c = *S.chem;
    c.setSpeedOfLight(100.0);
    c.enableRadiationPressure(rad_pressure);
    c.setSpectrum({20.0 * kE, 30.0 * kE, 60.0 * kE}, S.flux);   // photon energies 20, 30, 60 eV
    c.addChannel("H",  "H+",   13.6 * kE, {3.0, 2.0, 0.5});        // 0
    c.addChannel("He", "He+",  24.6 * kE, {0.0, 4.0, 1.0});        // 1
    c.addChannel("He+", "He++", 54.4 * kE, {0.0, 0.0, 0.3});       // 2
    c.addAbsorber("He", 10.0 * kE, {0.1, 0.1, 0.1});               // 3: pure absorber on He
    c.finalize(S.reg);

    amrex::RealBox rb({AMREX_D_DECL(0.0, 0.0, 0.0)}, {AMREX_D_DECL(1.0, 1.0, 1.0)});
    amrex::Array<int, AMREX_SPACEDIM> per{AMREX_D_DECL(0, 0, 0)};
    S.geom = amrex::Geometry(amrex::Box(amrex::IntVect(0), amrex::IntVect(AMREX_D_DECL(7, 7, 7))), &rb, 0, per.data());
    S.dx = S.geom.CellSize(0);
    ProblemParams prm;
    S.eng = std::make_shared<PhotoionizationEngine>(S.chem, prm);
    S.eng->setLevelGeometry(0, S.geom);
    return S;
}

// flat state: per species (rho, mx, my, mz, E), B(4), optional electron energy
static std::vector<Real> makeState(const SpeciesRegistry& reg, const std::vector<Real>& rho, bool with_ee = false) {
    const int ns = reg.numSpecies();
    std::vector<Real> y(ns * NUM_ODE_VARS + NUM_MAG_VARS + (with_ee ? 1 : 0), 0.0);
    for (int s = 0; s < ns; ++s) {
        const Real u[3] = {0.3 + 0.1 * s, -0.2 + 0.05 * s, 0.1};
        const Real p = 0.2 + 0.1 * s;
        y[s * NUM_ODE_VARS + D_INDEX] = rho[s];
        y[s * NUM_ODE_VARS + MX_INDEX] = rho[s] * u[0];
        y[s * NUM_ODE_VARS + MY_INDEX] = rho[s] * u[1];
        y[s * NUM_ODE_VARS + MZ_INDEX] = rho[s] * u[2];
        y[s * NUM_ODE_VARS + ENG_INDEX] = p / (5.0 / 3.0 - 1.0) + 0.5 * rho[s] * (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
    }
    if (with_ee) y[ns * NUM_ODE_VARS + NUM_MAG_VARS] = 0.1;
    return y;
}

static Real sumRate(const std::vector<Real>& d, int ns, int comp) {
    Real s = 0.0;
    for (int k = 0; k < ns; ++k) s += d[k * NUM_ODE_VARS + comp];
    return s;
}

int main(int argc, char* argv[]) {
    amrex::Initialize(argc, argv);
    {

        // -------------------------------------------------- 1. absorbed photons: thin and thick cells
        {
            Setup S = makeSetup();
            const std::vector<Real> rho_thin  = {1.0e-12, 1.0e-12, 1.0e-12, 1.0e-12, 1.0e-12};
            const std::vector<Real> rho_thick = {0.1, 3.0, 2.0, 0.5, 0.2};
            for (const auto& rho : {rho_thin, rho_thick}) {
                auto y = makeState(S.reg, rho);
                PhotoCellRates r = S.eng->cellRates(S.reg, y.data(), S.flux.data(), 0, 0, 0, 0);
                // independent closed form: alpha_b = sum_c n_parent sigma_cb
                Real expect = 0.0;
                for (int b = 0; b < 3; ++b) {
                    Real alpha = 0.0;
                    for (int c = 0; c < S.chem->numChannels(); ++c) {
                        const auto& ch = S.chem->channel(c);
                        alpha += rho[ch.i_parent] / S.reg.getSpecies(ch.i_parent).mass * ch.sigma[b];
                    }
                    expect += S.flux[b] * (-std::expm1(-alpha * S.dx)) / S.dx;
                }
                CHECK(close(r.absorbed, expect, 1.0e-13), "absorbed photon rate " << r.absorbed << " vs closed form " << expect);
            }
            std::cout << "  [PASS] 1. absorbed photon rate = sum_b F_b (1 - e^{-alpha dx}) / dx (thin and thick cells)\n";
        }

        // -------------------------------------------------- 2./3. conservation and channel bookkeeping
        {
            Setup S = makeSetup();
            const std::vector<Real> rho = {0.05, 1.2, 0.8, 0.1, 0.02};
            auto y = makeState(S.reg, rho);
            std::vector<Real> d(y.size(), 0.0);
            PhotoCellRates r;
            S.eng->evaluateWithFlux(S.reg, y.data(), S.flux.data(), 0, 0, 0, 0, d.data(), &r);
            const int ns = 5;
            CHECK(std::abs(sumRate(d, ns, D_INDEX)) < 1.0e-14, "mass conserved: " << sumRate(d, ns, D_INDEX));
            CHECK(std::abs(sumRate(d, ns, MX_INDEX)) < 1.0e-14, "x-momentum conserved");
            CHECK(std::abs(sumRate(d, ns, MY_INDEX)) < 1.0e-14, "y-momentum conserved");
            CHECK(std::abs(sumRate(d, ns, MZ_INDEX)) < 1.0e-14, "z-momentum conserved");
            // total energy changes only by the heat
            CHECK(close(sumRate(d, ns, ENG_INDEX), r.heating, 1.0e-12), "energy rate " << sumRate(d, ns, ENG_INDEX) << " equals heat " << r.heating);
            CHECK(r.heating > 0.0 && r.ionizations > r.absorbed * 0.0, "positive heating");

            // independent heat: sum_b sum_c Ndot_bc eta E0 e, Ndot_bc = F_b a_c g
            Real heat = 0.0;
            for (int b = 0; b < 3; ++b) {
                std::vector<Real> a(4, 0.0);
                Real alpha = 0.0;
                for (int c = 0; c < 4; ++c) {
                    const auto& ch = S.chem->channel(c);
                    a[c] = ch.sigma[b] > 0.0 ? rho[ch.i_parent] / S.reg.getSpecies(ch.i_parent).mass * ch.sigma[b] : 0.0;
                    alpha += a[c];
                }
                if (alpha <= 0.0) continue;
                const Real xo = alpha * S.dx;
                const Real g = -std::expm1(-xo) / xo;
                for (int c = 0; c < 4; ++c) {
                    const Real E0 = std::max(0.0, S.chem->energy(b) - S.chem->channel(c).threshold);
                    heat += S.flux[b] * g * a[c] * g_eta * E0;
                }
            }
            CHECK(close(r.heating, heat, 1.0e-13), "heating " << r.heating << " vs independent " << heat);

            // conversion coefficients: He -> He+ (channel 1) has only primary events; He+ -> He++ (channel 2) too
            Real k_He = 0.0, k_HeII = 0.0;
            for (int b = 0; b < 3; ++b) {
                Real alpha = 0.0;
                for (int c = 0; c < 4; ++c) {
                    const auto& ch = S.chem->channel(c);
                    alpha += ch.sigma[b] > 0.0 ? rho[ch.i_parent] / S.reg.getSpecies(ch.i_parent).mass * ch.sigma[b] : 0.0;
                }
                if (alpha <= 0.0) continue;
                const Real g = -std::expm1(-alpha * S.dx) / (alpha * S.dx);
                k_He += S.flux[b] * g * S.chem->channel(1).sigma[b];
                k_HeII += S.flux[b] * g * S.chem->channel(2).sigma[b];
            }
            // He loses rho_He k_He; He+ gains that and loses rho_He+ k_HeII; He++ gains rho_He+ k_HeII
            CHECK(close(d[2 * NUM_ODE_VARS + D_INDEX], -rho[2] * k_He, 1.0e-12), "He mass rate");
            CHECK(close(d[3 * NUM_ODE_VARS + D_INDEX], rho[2] * k_He - rho[3] * k_HeII, 1.0e-12), "He+ mass rate");
            CHECK(close(d[4 * NUM_ODE_VARS + D_INDEX], rho[3] * k_HeII, 1.0e-12), "He++ mass rate");
            // momentum transfer carries the parent's specific momentum
            const Real u_He = y[2 * NUM_ODE_VARS + MX_INDEX] / rho[2];
            CHECK(close(d[2 * NUM_ODE_VARS + MX_INDEX], -rho[2] * k_He * u_He, 1.0e-12), "momentum follows the converted mass");
            std::cout << "  [PASS] 2./3. mass, momentum, energy conservation; heat and charge-state chain closed forms\n";
        }

        // -------------------------------------------------- 4. radiation pressure
        {
            Setup S = makeSetup(true);
            const std::vector<Real> rho = {0.05, 1.2, 0.8, 0.1, 0.02};
            auto y = makeState(S.reg, rho);
            std::vector<Real> d(y.size(), 0.0);
            PhotoCellRates r;
            S.eng->evaluateWithFlux(S.reg, y.data(), S.flux.data(), 0, 0, 0, 0, d.data(), &r);
            // expected force: sum over channels (primary photons only) Ndot_bc E_b / c
            Real fx = 0.0, work = 0.0;
            for (int b = 0; b < 3; ++b) {
                Real alpha = 0.0; std::vector<Real> a(4, 0.0);
                for (int c = 0; c < 4; ++c) {
                    const auto& ch = S.chem->channel(c);
                    a[c] = ch.sigma[b] > 0.0 ? rho[ch.i_parent] / S.reg.getSpecies(ch.i_parent).mass * ch.sigma[b] : 0.0;
                    alpha += a[c];
                }
                if (alpha <= 0.0) continue;
                const Real g = -std::expm1(-alpha * S.dx) / (alpha * S.dx);
                for (int c = 0; c < 4; ++c) {
                    const Real f = S.flux[b] * g * a[c] * S.chem->energy(b) / 100.0;
                    fx += f;
                    const int ip = S.chem->channel(c).i_parent;
                    work += f * y[ip * NUM_ODE_VARS + MX_INDEX] / rho[ip];
                }
            }
            CHECK(close(sumRate(d, 5, MX_INDEX), fx, 1.0e-12), "radiation force " << sumRate(d, 5, MX_INDEX) << " vs " << fx);
            CHECK(close(sumRate(d, 5, ENG_INDEX), r.heating + work, 1.0e-12), "energy = heat + work of the radiation force");
            std::cout << "  [PASS] 4. radiation pressure: force Ndot E_b / c and its work\n";
        }

        // -------------------------------------------------- 5. heat recipients
        {
            // pure absorber only: heat is the only energy change (no conversions) -> check the partition directly
            SpeciesRegistry reg;
            auto eos = std::make_shared<IdealGasEOS>(5.0 / 3.0);
            reg.addSpecies(Species(0, "H+", 1.0, 1.0, true, eos));
            reg.addSpecies(Species(1, "H",  1.0, 0.0, false, eos));
            reg.addSpecies(Species(2, "He", 4.0, 0.0, false, eos));
            auto chem = std::make_shared<PhotoChemistry>();
            chem->setSpectrum({20.0 * kE}, {1.0});
            chem->addAbsorber("H", 10.0 * kE, {2.0});
            chem->finalize(reg);
            amrex::RealBox rb({AMREX_D_DECL(0.0, 0.0, 0.0)}, {AMREX_D_DECL(1.0, 1.0, 1.0)});
            amrex::Array<int, AMREX_SPACEDIM> per{AMREX_D_DECL(0, 0, 0)};
            amrex::Geometry geom(amrex::Box(amrex::IntVect(0), amrex::IntVect(AMREX_D_DECL(3, 3, 3))), &rb, 0, per.data());
            const Real flux[1] = {1.0};
            const std::vector<Real> rho = {0.3, 1.0, 0.6};
            for (int mode = 0; mode < 3; ++mode) {
                const bool ee = (mode == 2);
                g_custom_heat = (mode == 1);
                reg.setElectronModel(ee, 5.0 / 3.0);   // evolved electrons: the default recipient of the photo-heating
                PhotoionizationEngine eng(chem, ProblemParams());
                eng.setLevelGeometry(0, geom);
                auto y = makeState(reg, rho, ee);
                std::vector<Real> d(y.size(), 0.0);
                PhotoCellRates r;
                eng.evaluateWithFlux(reg, y.data(), flux, 0, 0, 0, 0, d.data(), &r);
                if (mode == 0) {
                    const Real n_tot = 0.3 + 1.0 + 0.6 / 4.0;
                    CHECK(close(d[0 * NUM_ODE_VARS + ENG_INDEX], r.heating * 0.3 / n_tot, 1.0e-12), "default partition: H+");
                    CHECK(close(d[1 * NUM_ODE_VARS + ENG_INDEX], r.heating * 1.0 / n_tot, 1.0e-12), "default partition: H");
                    CHECK(close(d[2 * NUM_ODE_VARS + ENG_INDEX], r.heating * (0.6 / 4.0) / n_tot, 1.0e-12), "default partition: He");
                } else if (mode == 1) {
                    CHECK(std::abs(d[0 * NUM_ODE_VARS + ENG_INDEX]) < 1.0e-15, "custom partition: H+ gets nothing");
                    CHECK(close(d[1 * NUM_ODE_VARS + ENG_INDEX], 0.75 * r.heating, 1.0e-12), "custom partition 3:1: H");
                    CHECK(close(d[2 * NUM_ODE_VARS + ENG_INDEX], 0.25 * r.heating, 1.0e-12), "custom partition 3:1: He");
                } else {
                    const int iee = 3 * NUM_ODE_VARS + NUM_MAG_VARS;
                    CHECK(close(d[iee], r.heating, 1.0e-12), "electron-energy mode: heat goes to the electron energy");
                    CHECK(std::abs(sumRate(d, 3, ENG_INDEX)) < 1.0e-15, "electron-energy mode: species energies untouched");
                }
            }
            g_custom_heat = false;
            std::cout << "  [PASS] 5. heat recipients: default number weights, custom hook, electron-energy mode\n";
        }

        // -------------------------------------------------- 6. energy-budget guard
        {
            Setup S = makeSetup();
            const std::vector<Real> rho = {0.05, 1.2, 0.8, 0.1, 0.02};
            auto y = makeState(S.reg, rho);
            const Real saved = g_yield_per_energy;
            g_yield_per_energy = 1.0;   // far above the budget (1 - eta) E0 / threshold per code energy = 0.059
            std::vector<Real> d(y.size(), 0.0);
            PhotoCellRates r;
            S.eng->evaluateWithFlux(S.reg, y.data(), S.flux.data(), 0, 0, 0, 0, d.data(), &r);
            CHECK(S.eng->energyClipCount() > 0, "the over-budget yields are clipped");
            CHECK(S.eng->energyClipMaxFraction() > 0.9, "the clip fraction is reported: " << S.eng->energyClipMaxFraction());
            CHECK(close(sumRate(d, 5, ENG_INDEX), r.heating, 1.0e-12), "energy still conserved after clipping");
            // with the budget respected there is no clipping
            g_yield_per_energy = saved;
            Setup S2 = makeSetup();
            auto y2 = makeState(S2.reg, rho);
            std::vector<Real> d2(y2.size(), 0.0);
            S2.eng->evaluateWithFlux(S2.reg, y2.data(), S2.flux.data(), 0, 0, 0, 0, d2.data());
            CHECK(S2.eng->energyClipCount() == 0, "no clipping when the hook respects the budget");
            std::cout << "  [PASS] 6. energy-budget guard clips over-budget secondary yields and reports it\n";
        }

        // -------------------------------------------------- 7. CVODE integration of one cell
        {
            g_yield_per_energy = 0.0; g_eta = 0.0;   // no secondary ionizations and no heating for the analytic reference
            // H only, no heating: d rho_H / dt = -F (1 - exp(-sigma rho_H dx)) / dx  (one bin, sigma = 0.5)
            SpeciesRegistry reg;
            auto eos = std::make_shared<IdealGasEOS>(5.0 / 3.0);
            reg.addSpecies(Species(0, "H+", 1.0, 1.0, true, eos));
            reg.addSpecies(Species(1, "H",  1.0, 0.0, false, eos));
            auto chem = std::make_shared<PhotoChemistry>();
            chem->setSpectrum({20.0}, {0.2});
            chem->addChannel("H", "H+", 13.6, {0.5});
            chem->finalize(reg);
            amrex::RealBox rb({AMREX_D_DECL(0.0, 0.0, 0.0)}, {AMREX_D_DECL(1.0, 1.0, 1.0)});
            amrex::Array<int, AMREX_SPACEDIM> per{AMREX_D_DECL(0, 0, 0)};
            amrex::Geometry geom(amrex::Box(amrex::IntVect(0), amrex::IntVect(AMREX_D_DECL(0, 0, 0))), &rb, 0, per.data());
            auto eng = std::make_shared<PhotoionizationEngine>(chem, ProblemParams());
            eng->setLevelGeometry(0, geom);
            const Real F[1] = {0.2};
            eng->setCellFlux(F);

            auto y = makeState(reg, {1.0e-6, 1.0});
            const Real T = 8.0;
            std::vector<std::shared_ptr<SourceTerm>> src = {eng};
            SundialsOdeSolver ode;
            const bool ok = ode.solveCell(y.data(), static_cast<int>(y.size()), T, reg, src, 1.0e-10, std::vector<Real>(static_cast<int>(y.size()), 1.0e-14), 50000);
            CHECK(ok, "CVODE succeeds");

            // reference: RK4 with small steps on the scalar equation
            Real rho = 1.0;
            const int n = 200000;
            const Real h = T / n;
            auto f = [&](Real r) { return -0.2 * (-std::expm1(-0.5 * r * 1.0)) / 1.0; };
            for (int i = 0; i < n; ++i) {
                const Real k1 = f(rho), k2 = f(rho + 0.5 * h * k1), k3 = f(rho + 0.5 * h * k2), k4 = f(rho + h * k3);
                rho += h * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0;
            }
            const Real rho_H = y[1 * NUM_ODE_VARS + D_INDEX];
            const Real rho_Hp = y[0 * NUM_ODE_VARS + D_INDEX];
            CHECK(close(rho_H, rho, 1.0e-7), "CVODE H density " << rho_H << " vs reference " << rho);
            CHECK(close(rho_H + rho_Hp, 1.0 + 1.0e-6, 1.0e-10), "total mass conserved by the integration");
            // momentum: the child inherits the parent's specific momentum, total conserved
            const Real mx_tot = y[0 * NUM_ODE_VARS + MX_INDEX] + y[1 * NUM_ODE_VARS + MX_INDEX];
            const auto y0 = makeState(reg, {1.0e-6, 1.0});
            CHECK(close(mx_tot, y0[0 * NUM_ODE_VARS + MX_INDEX] + y0[1 * NUM_ODE_VARS + MX_INDEX], 1.0e-9), "total momentum conserved");
            std::cout << "  [PASS] 7. CVODE single-cell integration matches the reference solution (H = " << rho_H << ")\n";
        }

        // -------------------------------------------------- 8. a depleted absorber is inert
        {
            g_yield_per_energy = 0.0; g_eta = 0.0;
            SpeciesRegistry reg;
            auto eos = std::make_shared<IdealGasEOS>(5.0 / 3.0);
            reg.addSpecies(Species(0, "H+", 1.0, 1.0, true, eos));
            reg.addSpecies(Species(1, "H",  1.0, 0.0, false, eos));
            auto chem = std::make_shared<PhotoChemistry>();
            chem->setSpectrum({20.0}, {1.0e5});
            chem->addChannel("H", "H+", 13.6, {6.4e-3});
            chem->finalize(reg);
            amrex::RealBox rb({AMREX_D_DECL(0.0, 0.0, 0.0)}, {AMREX_D_DECL(1.0, 1.0, 1.0)});
            amrex::Array<int, AMREX_SPACEDIM> per{AMREX_D_DECL(0, 0, 0)};
            amrex::Geometry geom(amrex::Box(amrex::IntVect(0), amrex::IntVect(AMREX_D_DECL(63, 63, 0))), &rb, 0, per.data());
            auto eng = std::make_shared<PhotoionizationEngine>(chem, ProblemParams());
            eng->setLevelGeometry(0, geom);
            const Real F[1] = {1.0e5};
            eng->setCellFlux(F);
            const Real rho_H = 1.0e-200;
            auto y = makeState(reg, {1.0e5, rho_H});
            std::vector<Real> f(y.size(), 0.0);
            y[1 * NUM_ODE_VARS + MX_INDEX] += 1.0e-20;   // the increment of a difference-quotient Jacobian: |u| = 1e180
            eng->evaluateWithFlux(reg, y.data(), F, 0, 0, 0, 0, f.data());
            bool finite = true;
            for (Real v : f) finite = finite && std::isfinite(v);
            CHECK(finite, "right-hand side finite for a depleted absorber with a changed momentum");
            auto y2 = makeState(reg, {1.0e5, rho_H});
            std::vector<std::shared_ptr<SourceTerm>> src = {eng};
            SundialsOdeSolver ode;
            std::vector<Real> atol(y2.size(), 1.0e-12);
            for (int s = 0; s < 2; ++s) atol[s * NUM_ODE_VARS + D_INDEX] = 1.0e-7;
            CHECK(ode.solveCell(y2.data(), static_cast<int>(y2.size()), 3.9e-4, reg, src, 1.0e-6, atol, 50000), "CVODE integrates a cell with a depleted absorber");
            std::cout << "  [PASS] 8. an absorber below 1e-100 of the cell density is inert (finite right-hand side, CVODE succeeds)\n";
        }
    }
    amrex::Finalize();
    if (g_failed == 0) std::cout << "ALL PHOTO ENGINE TESTS PASSED\n";
    else std::cout << g_failed << " CHECK(S) FAILED\n";
    return g_failed == 0 ? 0 : 1;
}
