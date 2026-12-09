/**
 * @file test_electron_model.cpp
 * @brief Verification of the electron model and of the generic electron couplings of the stiff sources.
 *
 *  1. Electron thermodynamics: S_e <-> p_e <-> e_e round trips, positivity repair (Floors.H, ElectronPressure.H).
 *  2. Global positivity rule: repairDensity / repairPressure, vacuum handling of the state view.
 *  3. PlasmaRiemann: the electron pressure enters the plasma fast speed as gamma_e p_e / rho_b and nothing else.
 *  4. ElectronThermalExchangeSource: exact energy conservation and agreement with a reference ODE solution (ion + neutral).
 *  5. EnergyRouting: built-in recipients of every channel, hook override, normalization.
 *  6. ElectronBookkeeping: recombination keeps T_e constant and conserves the total thermal energy exactly.
 *  7. ReactionNetwork: mass, momentum and energy conservation of a mass-balanced reaction with heat, rate through the hook.
 *  8. ChargeExchangeSource: no net mass transfer for equal masses, exact momentum and energy exchange; the network reaction
 *     H+ + H -> H + H+ with inherit gives the same rates, with the centre-of-mass rule exactly half of them.
 *  9. MultiFluidCollisionEngine: thermal relaxation rate of Burgers (1969) / Schunk & Nagy (2009) for unequal masses.
 * 10. CVODE tolerances: relative accuracy of a trace species (cellAbsTolerances), comparison with the analytic solution.
 * 11. electron_model = equal_e_i_temp: temperatures, routing weights, energy-conserving ionization / recombination bookkeeping;
 *     the network charge exchange with inherit equals ChargeExchangeSource (the electrons stay behind, the pool).
 * 12. Shared derived quantities of a stiff evaluation (StiffEvaluationCache): bit-identical rates, no stale values, nesting.
 * 14. Explicit Heun-Euler pre-step (tulip.ode_optimise): accepted for a slow cell and equal to CVODE within the tolerances,
 *     rejected (state unchanged) for a stiff cell, conservation of mass, momentum and energy.
 * 15. CVODE linear algebra (tulip.cvode_fast_lu, tulip.cvode_reuse_jacobian): the fast LU and TULIP's difference-quotient
 *     Jacobian give results identical bit for bit to SUNLinSol_Dense and CVODE's Jacobian; a neighbouring cell reuses the
 *     Jacobian (result within the tolerances, conservative), a cell outside the gate does not.
 */

#include <AMReX.H>
#include <AMReX_Print.H>

#include "src/Core/Types.H"
#include "src/Core/Species.H"
#include "src/Core/Floors.H"
#include "src/Core/ProblemInterface.H"
#include "src/Numerics/PlasmaRiemann.H"
#include "src/Numerics/SundialsOdeSolver.H"
#include "src/Physics/Closures/ElectronPressure.H"
#include "src/Physics/Sources/ElectronBookkeeping.H"
#include "src/Physics/Sources/ElectronThermalExchangeSource.H"
#include "src/Physics/Sources/EnergyRouting.H"
#include "src/Physics/Sources/MultiFluidCollisionEngine.H"
#include "src/Physics/Sources/MultiFluidReactionEngine.H"
#include "src/Physics/Sources/ReactionSources.H"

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
static Real g_Cei = 0.0, g_Cen = 0.0;   // exchange coefficients per particle
static bool g_custom_routing = false;
static Real g_rate0 = 0.0;              // rate of reaction 0
static Real g_nu = 0.0;                 // collision frequency of the pair (0, 1)

namespace Tulip {
Real ProblemElectronExchangeRate(int s, const ElectronCellState& cell, const ProblemParams&) {
    return ((cell.Z[s] > 0.0) ? g_Cei : g_Cen) * cell.n[s];
}
bool ProblemEnergyRouting(EnergyChannel channel, const ElectronCellState& cell, EnergyRouting& r, const ProblemParams&) {
    if (!g_custom_routing || channel != EnergyChannel::RadiativeCooling) return false;
    r.w_e = 1.0;
    for (int s = 0; s < cell.num_species; ++s) r.w[s] = (s == 1) ? 3.0 : 0.0;   // 1 : 3 electrons : species 1
    return true;
}
Real ProblemReactionRate(int rxn_id, const ElectronCellState&, const ProblemParams&) { return rxn_id == 0 ? g_rate0 : 0.0; }
AMREX_GPU_HOST_DEVICE
Real ProblemCollisionRate(int, int, Real, Real, const Vector3&, const Vector3&, Real, Real, Real, const ProblemParams&) { return g_nu; }
} // namespace Tulip


/// Constant energy rate on one channel, routed with routeEnergy (stiff source integrated by CVODE in the tests)
class ConstantRoutedSource : public SourceTerm {
public:
    ConstantRoutedSource(EnergyChannel ch, Real rate, const ProblemParams& params) : m_ch(ch), m_rate(rate), m_params(params) {}
    bool isStiff() const override { return true; }
    void computeRHS(const SpeciesRegistry& registry, const Real* y, Real* dydt, Real) const override {
        const StateVectorView st(y, registry.numSpecies());
        routeEnergy(dydt, m_ch, makeElectronCellState(st, registry), m_params, m_rate);
    }
    std::string name() const override { return "ConstantRoutedSource"; }
private:
    EnergyChannel m_ch; Real m_rate; ProblemParams m_params;
};

static SpeciesRegistry makeRegistry(bool electrons, Real gamma_e = 5.0 / 3.0) {
    SpeciesRegistry reg;
    auto eos = std::make_shared<IdealGasEOS>(5.0 / 3.0);
    reg.addSpecies(Species(0, "H+", 1.0, 1.0, true, eos));
    reg.addSpecies(Species(1, "N",  1.0, 0.0, false, eos));
    reg.addSpecies(Species(2, "He++", 4.0, 2.0, true, eos));
    reg.setElectronModel(electrons, gamma_e);
    return reg;
}

/// Flat ODE state: per species (rho, mx, my, mz, E) from (rho, u, p), B = 0, optional electron energy
static std::vector<Real> makeState(const SpeciesRegistry& reg, const std::vector<Real>& rho, const std::vector<Real>& p,
                                   Real e_e, bool with_ee) {
    const int ns = reg.numSpecies();
    std::vector<Real> y(ns * NUM_ODE_VARS + NUM_MAG_VARS + (with_ee ? 1 : 0), 0.0);
    for (int s = 0; s < ns; ++s) {
        const Real u[3] = {0.3 + 0.1 * s, -0.2 + 0.05 * s, 0.1};
        y[s * NUM_ODE_VARS + D_INDEX] = rho[s];
        y[s * NUM_ODE_VARS + MX_INDEX] = rho[s] * u[0];
        y[s * NUM_ODE_VARS + MY_INDEX] = rho[s] * u[1];
        y[s * NUM_ODE_VARS + MZ_INDEX] = rho[s] * u[2];
        y[s * NUM_ODE_VARS + ENG_INDEX] = p[s] / (5.0 / 3.0 - 1.0) + 0.5 * rho[s] * (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
    }
    if (with_ee) y[ns * NUM_ODE_VARS + NUM_MAG_VARS] = e_e;
    return y;
}

static Real totalComp(const std::vector<Real>& v, int ns, int comp) {
    Real s = 0.0;
    for (int k = 0; k < ns; ++k) s += v[k * NUM_ODE_VARS + comp];
    return s;
}

int main(int argc, char* argv[]) {
    amrex::Initialize(argc, argv);
    {
        // -------------------------------------------------- 1. electron thermodynamics
        {
            const Real ge = 5.0 / 3.0;
            for (Real n_e : {0.01, 1.0, 37.0}) {
                const Real p = 0.37, S = electronEntropyFromPressure(p, n_e, ge);
                CHECK(close(electronPressureFromEntropy(S, n_e, ge), p, 1.0e-14), "p -> S -> p");
                CHECK(close(electronEnergyFromEntropy(S, n_e, ge), p / (ge - 1.0), 1.0e-14), "e_e = p / (gamma_e - 1)");
                CHECK(close(electronEntropyFromEnergy(p / (ge - 1.0), n_e, ge), S, 1.0e-14), "e -> S");
                // isentropic compression n -> 2 n: S doubles with K_e = S / n_e fixed, and p scales as n^gamma_e
                CHECK(close(electronPressureFromEntropy(2.0 * S, 2.0 * n_e, ge), p * std::pow(2.0, ge), 1.0e-13), "isentropic p ~ n^gamma_e");
            }
            CHECK(electronPressureFromEntropy(5.0, 0.0, ge) == 0.0 && electronEntropyFromPressure(5.0, 0.0, ge) == 0.0, "n_e = 0: no electrons");
            bool rep = false;
            Real S = repairElectronEntropy(-1.0, 2.0, ge, rep);
            CHECK(rep && close(electronPressureFromEntropy(S, 2.0, ge), POSITIVITY_FLOOR, 1.0e-13), "negative S_e -> p_e = floor");
            S = repairElectronEntropy(3.0, 2.0, ge, rep);
            CHECK(!rep && S == 3.0, "positive S_e untouched");
            S = repairElectronEntropy(-1.0, 0.0, ge, rep);
            CHECK(!rep && S == 0.0, "n_e = 0: nothing to repair");
            std::cout << "  [PASS] 1. electron entropy / pressure / energy round trips and positivity repair\n";
        }

        // -------------------------------------------------- 2. global positivity rule
        {
            CHECK(repairDensity(-3.0) == POSITIVITY_FLOOR && repairDensity(0.0) == 0.0 && repairDensity(2.0) == 2.0, "density rule");
            CHECK(repairPressure(-1.0) == POSITIVITY_FLOOR && repairPressure(0.0) == POSITIVITY_FLOOR && repairPressure(0.5) == 0.5, "pressure rule");
            const SpeciesRegistry reg = makeRegistry(false);
            auto y = makeState(reg, {1.0, 1.0, 1.0}, {-0.1, 0.2, 0.0}, 0.0, false);
            const StateVectorView st(y.data(), 3);
            // species 0: negative internal energy -> p = floor; species 2: zero internal energy -> p = floor
            CHECK(st.getSpeciesPrimitive(0, reg).pressure == POSITIVITY_FLOOR, "negative pressure repaired in the state view");
            CHECK(close(st.getSpeciesPrimitive(1, reg).pressure, 0.2, 1.0e-13), "positive pressure untouched");
            CHECK(st.getSpeciesPrimitive(2, reg).pressure == POSITIVITY_FLOOR, "zero pressure of a populated cell repaired");
            y[1 * NUM_ODE_VARS + D_INDEX] = 0.0;
            CHECK(st.getSpeciesTemperature(1, reg) == 0.0, "temperature of a vacuum species is 0 (no arbitrary floor)");
            std::cout << "  [PASS] 2. positivity rule (density < 0, pressure <= 0, vacuum untouched)\n";
        }

        // -------------------------------------------------- 2b. cell repair of all species together: T_gas of the healthy species
        {
            // species: 0 ion (m 1, carries its electron: tp 2), 1 neutral (m 4, gamma 7/5), 2 neutral (m 1), 3 ion (m 4, tp 3),
            // 4 vacuum, 5 inside a body (inactive)
            const int ns = 6;
            Real u[kMaxSpecies][NUM_FLUID_VARS] = {};
            const Real tp_m[] = {2.0, 0.25, 1.0, 0.75, 1.0, 1.0}, gam[] = {5.0 / 3.0, 7.0 / 5.0, 5.0 / 3.0, 5.0 / 3.0, 5.0 / 3.0, 5.0 / 3.0};
            const int active[] = {1, 1, 1, 1, 1, 0};
            auto set = [&](int s, Real rho, Real vx, Real p) {
                u[s][D_INDEX] = rho; u[s][MX_INDEX] = rho * vx; u[s][MY_INDEX] = 0.0; u[s][MZ_INDEX] = 0.0;
                u[s][ENG_INDEX] = 0.5 * rho * vx * vx + p / (gam[s] - 1.0);
            };
            set(0, 0.5, 3.0, -1.0e-3);            // e_int < 0 (cold fast ion)
            set(1, 2.0, 1.0, 0.5 * 0.25 * 2.0);   // T = 0.5
            set(2, 1.0, 1.0, 1.0 * 2.0);          // T = 2
            set(3, -1.0e-6, 1.0, 1.0);            // negative density
            set(5, 1.0, 0.0, -1.0);               // inactive: left alone
            const Real T1 = 0.5, T2 = 2.0, C1 = 0.25 * 2.0 / 0.4, C2 = 1.0 / (2.0 / 3.0);
            const Real T_expect = (C1 * T1 + C2 * T2) / (C1 + C2);
            int outcome[kMaxSpecies];
            Real u5[NUM_ODE_VARS]; for (int c = 0; c < NUM_ODE_VARS; ++c) u5[c] = u[5][c];
            const Real mx0 = u[0][MX_INDEX];
            const Real T_gas = repairCellSpecies(ns, u, active, tp_m, gam, outcome);
            auto T_of = [&](int s) {
                const Real ke = 0.5 * u[s][MX_INDEX] * u[s][MX_INDEX] / u[s][D_INDEX];
                return (gam[s] - 1.0) * (u[s][ENG_INDEX] - ke) / (tp_m[s] * u[s][D_INDEX]);
            };
            CHECK(close(T_gas, T_expect, 1.0e-13), "T_gas = heat-capacity weighted temperature of the healthy species");
            CHECK(outcome[0] == kRepairPressureGas && close(T_of(0), T_expect, 1.0e-12) && u[0][MX_INDEX] == mx0 && u[0][D_INDEX] == 0.5,
                  "e_int <= 0: the species gets T_gas, density and momentum kept");
            CHECK(outcome[3] == kRepairDensity && u[3][D_INDEX] == POSITIVITY_FLOOR && u[3][MX_INDEX] == 0.0 && close(T_of(3), T_expect, 1.0e-12),
                  "rho < 0: floor density at rest, at T_gas");
            CHECK(outcome[1] == kRepairNone && close(T_of(1), T1, 1.0e-13) && outcome[2] == kRepairNone && close(T_of(2), T2, 1.0e-13),
                  "healthy species untouched");
            CHECK(outcome[4] == kRepairNone && u[4][D_INDEX] == 0.0 && u[4][ENG_INDEX] == 0.0, "vacuum untouched");
            bool same = outcome[5] == kRepairNone;
            for (int c = 0; c < NUM_ODE_VARS; ++c) same = same && (u[5][c] == u5[c]);
            CHECK(same, "inactive species (immersed body) untouched");
            // no healthy species: the floor
            Real w[kMaxSpecies][NUM_FLUID_VARS] = {};
            w[0][D_INDEX] = 1.0; w[0][ENG_INDEX] = -0.4;   // at rest: the floor pressure is not lost to round-off of the kinetic energy
            const int act1[] = {1};
            const Real T0 = repairCellSpecies(1, w, act1, tp_m, gam, outcome);
            CHECK(T0 == 0.0 && outcome[0] == kRepairPressureFloor && close((gam[0] - 1.0) * w[0][ENG_INDEX], POSITIVITY_FLOOR, 1.0e-13),
                  "no healthy species: p = POSITIVITY_FLOOR");
            std::cout << "  [PASS] 2b. cell repair: the gas temperature of the healthy species (floor only without any)\n";
        }

        // -------------------------------------------------- 3. electron pressure in the plasma fast speed only
        {
            SpeciesPrimitiveState L, R;
            L.rho = 1.0; L.pressure = 0.6; L.vx = 0.2;
            R.rho = 0.8; R.pressure = 0.5; R.vx = 0.1;
            MagneticState mL{0.5, 0.3, 0.0, 0.0}, mR{0.5, 0.2, 0.0, 0.0};
            const Real gam = 5.0 / 3.0, ch = 2.0, ge = 5.0 / 3.0, pe_L = 0.4, pe_R = 0.35;
            const Vector3 B0{0.0, 0.0, 0.0};
            const PlasmaFaceResult r0 = PlasmaRiemann::solve(L, R, gam, gam, mL, mR, Direction::X, ch, B0);
            const PlasmaFaceResult r1 = PlasmaRiemann::solve(L, R, gam, gam, mL, mR, Direction::X, ch, B0, ge * pe_L, ge * pe_R);
            // expected fast speed with a^2 = (gamma p + gamma_e p_e) / rho (Bn is the GLM-corrected normal field, shared)
            const Real Bn = 0.5;
            const Real B2L = Bn * Bn + 0.3 * 0.3, B2R = Bn * Bn + 0.2 * 0.2;
            const Real cfL = PlasmaRiemann::fastMagnetosonicSpeed(std::sqrt((gam * 0.6 + ge * pe_L) / 1.0), B2L / 1.0, Bn * Bn / 1.0);
            const Real cfR = PlasmaRiemann::fastMagnetosonicSpeed(std::sqrt((gam * 0.5 + ge * pe_R) / 0.8), B2R / 0.8, Bn * Bn / 0.8);
            CHECK(close(r1.cf_L, cfL, 1.0e-13) && close(r1.cf_R, cfR, 1.0e-13), "cf includes gamma_e p_e / rho_b");
            CHECK(r1.cf_L > r0.cf_L && r1.cf_R > r0.cf_R, "ion-acoustic speed exceeds the ion sound speed");
            // with a zero electron pressure the solver is unchanged (bit identity of the default arguments)
            const PlasmaFaceResult r2 = PlasmaRiemann::solve(L, R, gam, gam, mL, mR, Direction::X, ch, B0, 0.0, 0.0);
            CHECK(r2.cf_L == r0.cf_L && r2.poynting == r0.poynting && r2.maxwell[1] == r0.maxwell[1], "ge_pe = 0 reproduces the solver exactly");
            // supersonic left-going / right-going flow: the fluxes are the upwind physical fluxes, independent of p_e
            SpeciesPrimitiveState Lf = L, Rf = R; Lf.vx = 50.0; Rf.vx = 50.0;
            const PlasmaFaceResult s0 = PlasmaRiemann::solve(Lf, Rf, gam, gam, mL, mR, Direction::X, ch, B0);
            const PlasmaFaceResult s1 = PlasmaRiemann::solve(Lf, Rf, gam, gam, mL, mR, Direction::X, ch, B0, ge * pe_L, ge * pe_R);
            CHECK(close(s0.poynting, s1.poynting, 1.0e-14) && close(s0.maxwell[0], s1.maxwell[0], 1.0e-14), "supersonic: fluxes do not depend on p_e");
            std::cout << "  [PASS] 3. plasma fast speed includes gamma_e p_e / rho_b; fluxes unchanged otherwise\n";
        }

        // -------------------------------------------------- 4. electron-species thermal exchange
        {
            SpeciesRegistry reg = makeRegistry(true);
            const Real ge = 5.0 / 3.0;
            // H+ (T_i = 0.5), N (T_n = 0.2), He++ (T = 0.3), electrons T_e = 2
            const std::vector<Real> rho = {1.0, 0.5, 0.4};
            const std::vector<Real> p = {1.0 * 0.5, 0.5 * 0.2, (0.4 / 4.0) * 0.3};
            const Real n_e = 1.0 + 2.0 * 0.4 / 4.0;
            const Real e_e0 = n_e * 2.0 / (ge - 1.0);
            g_Cei = 0.7; g_Cen = 0.3;
            auto y = makeState(reg, rho, p, e_e0, true);
            const int neq = static_cast<int>(y.size());
            auto exch = std::make_shared<ElectronThermalExchangeSource>(ProblemParams());
            std::vector<std::shared_ptr<SourceTerm>> src = {exch};
            const int iee = 3 * NUM_ODE_VARS + NUM_MAG_VARS;
            const Real E0 = totalComp(y, 3, ENG_INDEX) + y[iee];
            std::vector<Real> y0 = y;
            SundialsOdeSolver ode;
            const Real T = 1.5;
            const bool ok = ode.solveCell(y.data(), neq, T, reg, src, 1.0e-11, std::vector<Real>(neq, 1.0e-14), 50000);
            CHECK(ok, "CVODE succeeds");
            const Real E1 = totalComp(y, 3, ENG_INDEX) + y[iee];
            CHECK(std::abs(E1 - E0) < 1.0e-9 * E0, "energy conservation of the exchange: " << (E1 - E0) / E0);
            for (int s = 0; s < 3; ++s) {
                CHECK(y[s * NUM_ODE_VARS + D_INDEX] == y0[s * NUM_ODE_VARS + D_INDEX], "densities unchanged");
                CHECK(y[s * NUM_ODE_VARS + MX_INDEX] == y0[s * NUM_ODE_VARS + MX_INDEX], "momenta unchanged");
            }
            // reference: RK4 of  de_e/dt = -sum_s C_s (T_e - T_s),  dE_s/dt = +C_s (T_e - T_s)  (internal energies; kinetic part constant)
            struct St { Real e_e, e_s[3]; };
            const Real nn[3] = {1.0, 0.5, 0.1}, Cs[3] = {g_Cei * 1.0, g_Cen * 0.5, g_Cei * 0.1};
            auto rhs = [&](const St& s, St& d) {
                const Real Te = (ge - 1.0) * s.e_e / n_e;
                d.e_e = 0.0;
                for (int k = 0; k < 3; ++k) {
                    const Real Ts = (5.0 / 3.0 - 1.0) * s.e_s[k] / nn[k];
                    const Real Q = Cs[k] * (Te - Ts);
                    d.e_s[k] = Q; d.e_e -= Q;
                }
            };
            St s{e_e0, {p[0] / (2.0 / 3.0), p[1] / (2.0 / 3.0), p[2] / (2.0 / 3.0)}};
            const int nstep = 20000; const Real h = T / nstep;
            for (int i = 0; i < nstep; ++i) {
                St k1, k2, k3, k4, t;
                rhs(s, k1);
                t = {s.e_e + 0.5 * h * k1.e_e, {s.e_s[0] + 0.5 * h * k1.e_s[0], s.e_s[1] + 0.5 * h * k1.e_s[1], s.e_s[2] + 0.5 * h * k1.e_s[2]}}; rhs(t, k2);
                t = {s.e_e + 0.5 * h * k2.e_e, {s.e_s[0] + 0.5 * h * k2.e_s[0], s.e_s[1] + 0.5 * h * k2.e_s[1], s.e_s[2] + 0.5 * h * k2.e_s[2]}}; rhs(t, k3);
                t = {s.e_e + h * k3.e_e, {s.e_s[0] + h * k3.e_s[0], s.e_s[1] + h * k3.e_s[1], s.e_s[2] + h * k3.e_s[2]}}; rhs(t, k4);
                s.e_e += h / 6.0 * (k1.e_e + 2 * k2.e_e + 2 * k3.e_e + k4.e_e);
                for (int k = 0; k < 3; ++k) s.e_s[k] += h / 6.0 * (k1.e_s[k] + 2 * k2.e_s[k] + 2 * k3.e_s[k] + k4.e_s[k]);
            }
            CHECK(close(y[iee], s.e_e, 1.0e-8), "electron energy against the reference ODE solution: " << y[iee] << " vs " << s.e_e);
            const StateVectorView st(y.data(), 3);
            for (int k = 0; k < 3; ++k) {
                const Real pk = st.getSpeciesPrimitive(k, reg).pressure;
                CHECK(close(pk, (5.0 / 3.0 - 1.0) * s.e_s[k], 1.0e-7), "species " << k << " internal energy against the reference");
            }
            // monotone relaxation: electrons cooled, all species heated (T_e > T_s initially)
            CHECK(y[iee] < e_e0, "the hot electrons lose energy");
            // with the exchange switched off nothing changes (exact zero rate)
            g_Cei = 0.0; g_Cen = 0.0;
            std::vector<Real> d(neq, 0.0);
            evaluateStiffRates(reg, src, nullptr, y0.data(), d.data(), 0.0, neq);
            bool all_zero = true; for (Real v : d) all_zero = all_zero && (v == 0.0);
            CHECK(all_zero, "C = 0: all rates vanish identically");
            std::cout << "  [PASS] 4. thermal exchange: exact energy conservation, agreement with the reference ODE (ion + He++ + neutral)\n";
        }

        // -------------------------------------------------- 5. energy routing
        {
            const std::vector<Real> rho = {1.0, 0.5, 0.4};
            const std::vector<Real> p = {0.5, 0.1, 0.03};
            for (int mode = 0; mode < 3; ++mode) {
                const bool electrons = (mode >= 1);
                g_custom_routing = (mode == 2);
                SpeciesRegistry reg = makeRegistry(electrons);
                auto y = makeState(reg, rho, p, 0.9, electrons);
                const StateVectorView st(y.data(), 3);
                const ElectronCellState cell = makeElectronCellState(st, reg);
                const int neq = static_cast<int>(y.size());
                const int iee = 3 * NUM_ODE_VARS + NUM_MAG_VARS;
                std::vector<Real> d(neq, 0.0);
                routeEnergy(d.data(), EnergyChannel::PhotoHeating, cell, ProblemParams(), 2.0);
                if (!electrons) {
                    const Real nt = cell.n_heavy;
                    CHECK(close(d[0 * NUM_ODE_VARS + ENG_INDEX], 2.0 * cell.n[0] / nt, 1.0e-13) &&
                          close(d[2 * NUM_ODE_VARS + ENG_INDEX], 2.0 * cell.n[2] / nt, 1.0e-13), "PhotoHeating without electrons: by number density");
                } else {
                    CHECK(d[iee] == 2.0 && totalComp(d, 3, ENG_INDEX) == 0.0, "PhotoHeating with electrons: all to the electrons");
                }
                std::fill(d.begin(), d.end(), 0.0);
                routeEnergy(d.data(), EnergyChannel::RadiativeCooling, cell, ProblemParams(), -4.0);
                if (mode == 0) {
                    const Real pt = cell.p[0] + cell.p[1] + cell.p[2];
                    CHECK(close(d[0 * NUM_ODE_VARS + ENG_INDEX], -4.0 * cell.p[0] / pt, 1.0e-13) &&
                          close(totalComp(d, 3, ENG_INDEX), -4.0, 1.0e-13), "RadiativeCooling without electrons: by pressure, total = -Lambda");
                } else if (mode == 1) {
                    CHECK(d[iee] == -4.0 && totalComp(d, 3, ENG_INDEX) == 0.0, "RadiativeCooling with electrons: from the electrons");
                } else {
                    CHECK(close(d[iee], -1.0, 1.0e-13) && close(d[1 * NUM_ODE_VARS + ENG_INDEX], -3.0, 1.0e-13) &&
                          d[0 * NUM_ODE_VARS + ENG_INDEX] == 0.0, "custom hook 1 : 3, normalized to the total loss");
                }
            }
            g_custom_routing = false;
            std::cout << "  [PASS] 5. energy routing: defaults per channel, hook override, normalization\n";
        }

        // -------------------------------------------------- 5b. energy routing mode heat_capacity (common temperature)
        {
            SpeciesRegistry reg;   // different adiabatic indices of the species and of the electrons
            reg.addSpecies(Species(0, "H+", 1.0, 1.0, true, std::make_shared<IdealGasEOS>(5.0 / 3.0)));
            reg.addSpecies(Species(1, "N",  1.0, 0.0, false, std::make_shared<IdealGasEOS>(1.4)));
            reg.addSpecies(Species(2, "He++", 4.0, 2.0, true, std::make_shared<IdealGasEOS>(1.2)));
            const Real ge = 1.3;
            ProblemParams params; params.set(kEnergyRoutingModeKey, 1.0);
            for (int electrons = 0; electrons <= 1; ++electrons) {
                reg.setElectronModel(electrons == 1, ge);
                auto y = makeState(reg, {1.0, 0.5, 0.4}, {0.5, 0.1, 0.03}, 0.9, electrons == 1);
                const StateVectorView st(y.data(), 3);
                const ElectronCellState cell = makeElectronCellState(st, reg);
                const int iee = 3 * NUM_ODE_VARS + NUM_MAG_VARS;
                for (EnergyChannel ch : {EnergyChannel::PhotoHeating, EnergyChannel::RadiativeCooling,
                                         EnergyChannel::ReactionHeat, EnergyChannel::ElectronLoss}) {
                    for (Real Q : {2.0, -2.0}) {
                        std::vector<Real> d(y.size(), 0.0);
                        routeEnergy(d.data(), ch, cell, params, Q);
                        Real dT[4]; int nc = 0; Real tot = 0.0, C = 0.0;
                        for (int sp = 0; sp < 3; ++sp) {
                            const Real Cs = cell.n[sp] / (cell.gamma[sp] - 1.0);
                            dT[nc++] = d[sp * NUM_ODE_VARS + ENG_INDEX] / Cs;
                            tot += d[sp * NUM_ODE_VARS + ENG_INDEX]; C += Cs;
                        }
                        if (electrons) {
                            const Real Ce = cell.n_e / (ge - 1.0);
                            dT[nc++] = d[iee] / Ce; tot += d[iee]; C += Ce;
                        }
                        bool equal = true;
                        for (int k = 0; k < nc; ++k) equal = equal && close(dT[k], Q / C, 1.0e-13);
                        CHECK(equal && close(tot, Q, 1.0e-13),
                              "heat_capacity routing: equal dT = Q / sum C for all " << nc << " components (channel " << int(ch) << ", Q = " << Q << ")");
                    }
                }
                CHECK(close(cell.gamma[1], 1.4, 1.0e-15) && (electrons ? close(cell.gamma_e, ge, 1.0e-15) : cell.gamma_e == 0.0),
                      "ElectronCellState carries the adiabatic indices");
            }
            // precedence: the problem hook wins over the mode
            reg.setElectronModel(true, ge);
            g_custom_routing = true;
            auto y = makeState(reg, {1.0, 0.5, 0.4}, {0.5, 0.1, 0.03}, 0.9, true);
            const StateVectorView st(y.data(), 3);
            const ElectronCellState cell = makeElectronCellState(st, reg);
            std::vector<Real> d(y.size(), 0.0);
            routeEnergy(d.data(), EnergyChannel::RadiativeCooling, cell, params, -4.0);
            CHECK(close(d[3 * NUM_ODE_VARS + NUM_MAG_VARS], -1.0, 1.0e-13), "the hook has precedence over the mode");
            g_custom_routing = false;
            std::cout << "  [PASS] 5b. energy routing mode heat_capacity: equal temperature change of all components, all channels, hook precedence\n";
        }

        // -------------------------------------------------- 5c. heat_capacity routing integrated by CVODE: common temperature
        {
            const Real ge = 1.4, T0 = 0.5;
            SpeciesRegistry reg = makeRegistry(true, ge);
            ProblemParams on; on.set(kEnergyRoutingModeKey, 1.0);
            const std::vector<Real> rho = {1.0, 0.5, 0.4};                 // n = 1, 0.5, 0.1 (masses 1, 1, 4); n_e = 1 + 2 * 0.1
            const Real n_e = 1.2, C_tot = (1.0 + 0.5 + 0.1) / (5.0 / 3.0 - 1.0) + n_e / (ge - 1.0);
            SundialsOdeSolver ode;
            for (EnergyChannel ch : {EnergyChannel::PhotoHeating, EnergyChannel::RadiativeCooling}) {
                const Real Q = (ch == EnergyChannel::PhotoHeating) ? 0.8 : -0.8, t = 0.4;
                auto y = makeState(reg, rho, {1.0 * T0, 0.5 * T0, 0.1 * T0}, n_e * T0 / (ge - 1.0), true);
                const int neq = static_cast<int>(y.size());
                std::vector<std::shared_ptr<SourceTerm>> src = {std::make_shared<ConstantRoutedSource>(ch, Q, on)};
                const Real E0 = totalComp(y, 3, ENG_INDEX) + y[3 * NUM_ODE_VARS + NUM_MAG_VARS];
                CHECK(ode.solveCell(y.data(), neq, t, reg, src, 1.0e-11, std::vector<Real>(neq, 1.0e-14), 50000, nullptr, nullptr), "CVODE succeeds");
                const StateVectorView st(y.data(), 3);
                const ElectronCellState c = makeElectronCellState(st, reg);
                const Real T_expect = T0 + Q * t / C_tot;
                CHECK(close(c.T[0], T_expect, 1.0e-8) && close(c.T[1], T_expect, 1.0e-8) && close(c.T[2], T_expect, 1.0e-8) &&
                      close(c.T_e, T_expect, 1.0e-8),
                      (Q > 0 ? "heating" : "cooling") << ": T_H+ = " << c.T[0] << ", T_N = " << c.T[1] << ", T_He++ = " << c.T[2] << ", T_e = "
                      << c.T_e << " all equal to " << T_expect);
                const Real E1 = totalComp(y, 3, ENG_INDEX) + y[3 * NUM_ODE_VARS + NUM_MAG_VARS];
                CHECK(close(E1 - E0, Q * t, 1.0e-9), "energy change equals Q t");
            }
            // the default routing of the same heating leaves the species cold and heats the electrons only
            {
                auto y = makeState(reg, rho, {1.0 * T0, 0.5 * T0, 0.1 * T0}, n_e * T0 / (ge - 1.0), true);
                std::vector<std::shared_ptr<SourceTerm>> src = {std::make_shared<ConstantRoutedSource>(EnergyChannel::PhotoHeating, 0.8, ProblemParams())};
                ode.solveCell(y.data(), static_cast<int>(y.size()), 0.4, reg, src, 1.0e-11, std::vector<Real>(static_cast<int>(y.size()), 1.0e-14), 50000, nullptr, nullptr);
                const StateVectorView st(y.data(), 3);
                const ElectronCellState c = makeElectronCellState(st, reg);
                CHECK(close(c.T[0], T0, 1.0e-10) && c.T_e > T0 * 1.1, "default routing: only the electrons are heated (T_e = " << c.T_e << ")");
            }
            std::cout << "  [PASS] 5c. heat_capacity routing through CVODE: heating and cooling keep a common temperature of electrons, ions and neutrals\n";
        }

        // -------------------------------------------------- 6. destroyed electrons carry their energy (recombination)
        {
            SpeciesRegistry reg;
            auto eos = std::make_shared<IdealGasEOS>(5.0 / 3.0);
            reg.addSpecies(Species(0, "H+", 1.0, 1.0, true, eos));
            reg.addSpecies(Species(1, "H",  1.0, 0.0, false, eos));
            reg.setElectronModel(true, 5.0 / 3.0);
            const Real ge = 5.0 / 3.0;
            const Real T_e0 = 3.0;
            auto y = makeState(reg, {0.8, 0.3}, {0.8 * 0.5, 0.3 * 0.2}, 0.8 * T_e0 / (ge - 1.0), true);
            const int neq = static_cast<int>(y.size());
            const int iee = 2 * NUM_ODE_VARS + NUM_MAG_VARS;
            auto rec = std::make_shared<RecombinationSource>(1.5);   // d n_H / dt = k n_e n_H+
            std::vector<std::shared_ptr<SourceTerm>> src = {rec};
            ElectronBookkeeping eb{ProblemParams()};
            const Real E0 = totalComp(y, 2, ENG_INDEX) + y[iee];
            const Real M0 = totalComp(y, 2, D_INDEX), Px0 = totalComp(y, 2, MX_INDEX);
            SundialsOdeSolver ode;
            const bool ok = ode.solveCell(y.data(), neq, 0.6, reg, src, 1.0e-11, std::vector<Real>(neq, 1.0e-14), 50000, nullptr, &eb);
            CHECK(ok, "CVODE succeeds");
            const Real n_e1 = y[0 * NUM_ODE_VARS + D_INDEX];
            CHECK(n_e1 < 0.8 && n_e1 > 0.0, "ions recombine");
            {
                const StateVectorView st6(y.data(), 2);
                ElectronCellState c6 = makeElectronCellState(st6, reg);
                EnergyRouting r6;
                defaultEnergyRouting(EnergyChannel::ElectronLoss, c6, r6, 1.0);
                CHECK(r6.w_e == 1.0 && r6.w[0] == 0.0 && r6.w[1] == 0.0, "default ElectronLoss recipients with evolved electrons: the electrons");
                c6.electrons_evolved = false;
                defaultEnergyRouting(EnergyChannel::ElectronLoss, c6, r6, 1.0);
                CHECK(r6.w_e == 0.0 && close(r6.w[0], c6.dof[0] * c6.n[0] / (c6.gamma[0] - 1.0), 1.0e-13) &&
                      close(r6.w[1], c6.dof[1] * c6.n[1] / (c6.gamma[1] - 1.0), 1.0e-13),
                      "default ElectronLoss gain without evolved electrons: the species by heat capacity");
            }
            // default routing of ElectronLoss: the thermal energy of the destroyed electrons stays in the electron gas, so the
            // electron energy density is unchanged by the loss of electrons alone (and T_e = (gamma_e - 1) e_e / n_e rises)
            CHECK(close(y[iee], 0.8 * T_e0 / (ge - 1.0), 1.0e-7), "default: the energy of the destroyed electrons stays in the electron gas: e_e = " << y[iee]);
            CHECK(y[iee] / n_e1 > T_e0 / (ge - 1.0), "default: the same energy on fewer electrons raises T_e");
            CHECK(close(totalComp(y, 2, ENG_INDEX) + y[iee], E0, 1.0e-9), "total thermal + kinetic energy conserved");
            CHECK(close(totalComp(y, 2, D_INDEX), M0, 1.0e-10) && close(totalComp(y, 2, MX_INDEX), Px0, 1.0e-10), "mass and momentum conserved");
            // common-temperature mode: the energy of the destroyed electrons is shared by all components with their heat capacities,
            // so the electron gas keeps only its share and its energy density falls
            {
                auto y3 = makeState(reg, {0.8, 0.3}, {0.8 * 0.5, 0.3 * 0.2}, 0.8 * T_e0 / (ge - 1.0), true);
                ProblemParams hc;
                hc.set(kEnergyRoutingModeKey, 1.0);
                ElectronBookkeeping eb_hc{hc};
                CHECK(ode.solveCell(y3.data(), neq, 0.6, reg, src, 1.0e-11, std::vector<Real>(neq, 1.0e-14), 50000, nullptr, &eb_hc), "CVODE succeeds (heat_capacity)");
                CHECK(y3[iee] < 0.8 * T_e0 / (ge - 1.0) * (1.0 - 1.0e-6), "heat_capacity: the electron gas keeps only its heat-capacity share of the destroyed electrons' energy");
                CHECK(close(totalComp(y3, 2, ENG_INDEX) + y3[iee], E0, 1.0e-9), "heat_capacity: total energy conserved");
            }
            // without the bookkeeping the electron energy would not change either, but the heavy species would not receive the
            // energy of the destroyed electrons in any mode: the two rules differ only in where it goes
            auto y2 = makeState(reg, {0.8, 0.3}, {0.8 * 0.5, 0.3 * 0.2}, 0.8 * T_e0 / (ge - 1.0), true);
            ode.solveCell(y2.data(), neq, 0.6, reg, src, 1.0e-11, std::vector<Real>(neq, 1.0e-14), 50000, nullptr, nullptr);
            CHECK(close(y2[iee], 0.8 * T_e0 / (ge - 1.0), 1.0e-12), "without the rule e_e stays constant");
            std::cout << "  [PASS] 6. recombination: the energy of destroyed electrons stays in the electron gas (default) or is shared (heat_capacity), energy conserved\n";
        }

        // -------------------------------------------------- 7. reaction network: A + B -> C
        {
            SpeciesRegistry reg;
            auto eos = std::make_shared<IdealGasEOS>(5.0 / 3.0);
            reg.addSpecies(Species(0, "A", 1.0, 1.0, true, eos));    // ion, mass 1
            reg.addSpecies(Species(1, "B", 3.0, 0.0, false, eos));   // neutral, mass 3
            reg.addSpecies(Species(2, "C", 4.0, 1.0, true, eos));    // ion, mass 4
            reg.setElectronModel(true, 5.0 / 3.0);
            ReactionNetwork net;
            Reaction r;
            r.name = "A + B -> C"; r.reactants = {{0, 1}, {1, 1}}; r.products = {{2, 1}};
            r.heat = 0.25; r.electron_energy = -0.1;
            net.add(r);
            net.validate(reg);
            auto engine = std::make_shared<MultiFluidReactionEngine>(std::make_shared<ReactionNetwork>(net), ProblemParams());
            g_rate0 = 0.4;
            auto y = makeState(reg, {0.9, 0.6, 0.2}, {0.4, 0.2, 0.1}, 0.7, true);
            const int neq = static_cast<int>(y.size());
            std::vector<Real> d(neq, 0.0);
            std::vector<std::shared_ptr<SourceTerm>> src = {engine};
            evaluateStiffRates(reg, src, nullptr, y.data(), d.data(), 0.0, neq);
            const int iee = 3 * NUM_ODE_VARS + NUM_MAG_VARS;
            CHECK(close(d[0 * NUM_ODE_VARS + D_INDEX], -1.0 * 0.4 * 1.0, 1.0e-13), "A consumed: nu m R");
            CHECK(close(d[1 * NUM_ODE_VARS + D_INDEX], -3.0 * 0.4, 1.0e-13), "B consumed");
            CHECK(close(d[2 * NUM_ODE_VARS + D_INDEX], 4.0 * 0.4, 1.0e-13), "C produced");
            CHECK(std::abs(totalComp(d, 3, D_INDEX)) < 1.0e-14, "mass conserved");
            for (int c = MX_INDEX; c <= MZ_INDEX; ++c) CHECK(std::abs(totalComp(d, 3, c)) < 1.0e-14, "momentum component " << c << " conserved");
            // energy: total species energy changes by the heat released; the electron energy by R * electron_energy
            CHECK(close(totalComp(d, 3, ENG_INDEX), 0.4 * 0.25, 1.0e-12), "species energy changes by exactly the heat of reaction: " << totalComp(d, 3, ENG_INDEX));
            CHECK(close(d[iee], 0.4 * (-0.1), 1.0e-13), "electron energy changes by R electron_energy");
            // C is produced at the specific momentum of the reactants (mass-weighted mean velocity)
            const Real ux = (0.4 * 1.0 * y[0 * NUM_ODE_VARS + MX_INDEX] / 0.9 + 0.4 * 3.0 * y[1 * NUM_ODE_VARS + MX_INDEX] / 0.6) / (4.0 * 0.4);
            CHECK(close(d[2 * NUM_ODE_VARS + MX_INDEX] / d[2 * NUM_ODE_VARS + D_INDEX], ux, 1.0e-12), "products carry the mass-weighted reactant velocity");
            // electron number: n_e changes by R (Z_C - Z_A) = 0 -> no destroyed electrons, the rule is inactive
            ElectronBookkeeping eb{ProblemParams()};
            std::vector<Real> d2(neq, 0.0);
            evaluateStiffRates(reg, src, &eb, y.data(), d2.data(), 0.0, neq);
            CHECK(close(d2[iee], d[iee], 1.0e-14), "dn_e = 0: bookkeeping does nothing");
            std::cout << "  [PASS] 7. reaction network: mass, momentum, energy conserved; heat and electron energy as specified\n";
        }

        // -------------------------------------------------- 8. charge exchange
        {
            SpeciesRegistry reg;
            auto eos = std::make_shared<IdealGasEOS>(5.0 / 3.0);
            reg.addSpecies(Species(0, "H+", 1.0, 1.0, true, eos));
            reg.addSpecies(Species(1, "H",  1.0, 0.0, false, eos));
            ChargeExchangeSource cx(0.8);
            auto y = makeState(reg, {0.7, 0.5}, {0.35, 0.2}, 0.0, false);
            std::vector<Real> d(y.size(), 0.0);
            cx.computeRHS(reg, y.data(), d.data(), 0.0);
            CHECK(std::abs(d[0 * NUM_ODE_VARS + D_INDEX]) < 1.0e-14 && std::abs(d[1 * NUM_ODE_VARS + D_INDEX]) < 1.0e-14, "no net mass transfer");
            for (int c = MX_INDEX; c <= ENG_INDEX; ++c) {
                CHECK(std::abs(totalComp(d, 2, c)) < 1.0e-13, "conservation of component " << c);
            }
            CHECK(d[0 * NUM_ODE_VARS + MX_INDEX] != 0.0, "momentum is exchanged");
            // the network reaction H+ + H -> H + H+ at the exchanges per volume and time of the source, n_n sigma v_rel n_i:
            // with inherit (each product made of the particles of one reactant) the same rates; with the centre-of-mass rule
            // every product receives half of the consumed momentum and energy, so exactly half of the exchange
            {
                const StateVectorView st(y.data(), 2);
                const SpeciesPrimitiveState pi = st.getSpeciesPrimitive(0, reg), pn = st.getSpeciesPrimitive(1, reg);
                const Real du2 = (pn.vx - pi.vx) * (pn.vx - pi.vx) + (pn.vy - pi.vy) * (pn.vy - pi.vy) + (pn.vz - pi.vz) * (pn.vz - pi.vz);
                const Real v_rel = std::sqrt(du2 + (8.0 / M_PI) * (st.getSpeciesTemperature(0, reg) + st.getSpeciesTemperature(1, reg)));
                g_rate0 = pn.rho * 0.8 * v_rel * pi.rho;   // masses 1
                for (int rule = 0; rule < 2; ++rule) {
                    ReactionNetwork net;
                    if (rule == 0) {
                        net.add("H+ + H -> H + H+", reg, 0.0, 0.0, {{"H+", "H"}, {"H", "H+"}});
                    } else {
                        Reaction r = parseReaction("H+ + H -> H + H+", reg);
                        r.centre_of_mass = true;
                        net.add(r);
                    }
                    net.validate(reg);
                    MultiFluidReactionEngine engine(std::make_shared<ReactionNetwork>(net), ProblemParams());
                    std::vector<Real> dn(y.size(), 0.0);
                    engine.computeRHS(reg, y.data(), dn.data(), 0.0);
                    const Real f = (rule == 0) ? 1.0 : 0.5;
                    Real worst = 0.0;
                    for (size_t v = 0; v < y.size(); ++v) worst = std::max(worst, std::abs(dn[v] - f * d[v]));
                    CHECK(worst < 1.0e-14, (rule == 0 ? "inherit: the rates of ChargeExchangeSource" : "centre of mass: half the rates of ChargeExchangeSource")
                          << " (largest difference " << worst << ")");
                }
            }
            // the neutral (u_n = 0.4) drags the ion (u_i = 0.3) towards it
            CHECK(d[0 * NUM_ODE_VARS + MX_INDEX] > 0.0, "ion accelerated towards the faster neutral");
            std::cout << "  [PASS] 8. charge exchange: no net mass transfer, momentum and energy exchange exact; network with inherit identical, centre of mass half\n";
        }

        // -------------------------------------------------- 9. collisional thermal relaxation (unequal masses, gamma = 5/3)
        {
            SpeciesRegistry reg;
            auto eos = std::make_shared<IdealGasEOS>(5.0 / 3.0);
            reg.addSpecies(Species(0, "A", 1.0, 1.0, true, eos));    // m = 1
            reg.addSpecies(Species(1, "B", 4.0, 0.0, false, eos));   // m = 4
            const Real rho1 = 0.5, rho2 = 2.0, T1 = 1.0, T2 = 3.0, nu = 0.7;
            const Real n1 = rho1 / 1.0, n2 = rho2 / 4.0;
            std::vector<Real> y(2 * NUM_ODE_VARS + NUM_MAG_VARS, 0.0);   // both at rest
            y[0 * NUM_ODE_VARS + D_INDEX] = rho1; y[0 * NUM_ODE_VARS + ENG_INDEX] = 1.5 * n1 * T1;
            y[1 * NUM_ODE_VARS + D_INDEX] = rho2; y[1 * NUM_ODE_VARS + ENG_INDEX] = 1.5 * n2 * T2;
            g_nu = nu;
            MultiFluidCollisionEngine engine{ProblemParams()};
            std::vector<Real> d(y.size(), 0.0);
            engine.computeRHS(reg, y.data(), d.data(), 0.0);
            // Schunk & Nagy: dT_s/dt = 2 m_s nu_st / (m_s + m_t) (T_t - T_s), with rho_s nu_st = nu rho_s rho_t / (rho_s + rho_t)
            const Real nu12 = nu * rho2 / (rho1 + rho2), nu21 = nu * rho1 / (rho1 + rho2);
            const Real dT1 = 2.0 * 1.0 * nu12 / 5.0 * (T2 - T1), dT2 = 2.0 * 4.0 * nu21 / 5.0 * (T1 - T2);
            CHECK(close(d[0 * NUM_ODE_VARS + ENG_INDEX] / (1.5 * n1), dT1, 1.0e-12), "dT_A/dt = 2 m_A nu_AB/(m_A+m_B) (T_B-T_A): "
                  << d[0 * NUM_ODE_VARS + ENG_INDEX] / (1.5 * n1) << " vs " << dT1);
            CHECK(close(d[1 * NUM_ODE_VARS + ENG_INDEX] / (1.5 * n2), dT2, 1.0e-12), "dT_B/dt = 2 m_B nu_BA/(m_A+m_B) (T_A-T_B)");
            CHECK(std::abs(d[0 * NUM_ODE_VARS + ENG_INDEX] + d[1 * NUM_ODE_VARS + ENG_INDEX]) < 1.0e-14, "energy conserved");
            g_nu = 0.0;
            std::cout << "  [PASS] 9. collisions: thermal relaxation rate of Burgers / Schunk & Nagy\n";
        }

        // -------------------------------------------------- 10. CVODE accuracy of a trace species
        {
            SpeciesRegistry reg;
            auto eos = std::make_shared<IdealGasEOS>(5.0 / 3.0);
            reg.addSpecies(Species(0, "H+", 1.0, 1.0, true, eos));
            reg.addSpecies(Species(1, "H",  1.0, 0.0, false, eos));
            // trace ions (1e-9 of the neutral density) recombine: d rho_i/dt = -k rho_i^2 (n_e = rho_i), rho_i(t) = rho_0 / (1 + k rho_0 t)
            const Real rho_i0 = 1.0e-9, k = 2.0e9, t = 1.0;
            auto y = makeState(reg, {rho_i0, 1.0}, {rho_i0 * 0.1, 0.1}, 0.0, false);
            const int neq = static_cast<int>(y.size());
            auto rec = std::make_shared<RecombinationSource>(k);
            std::vector<std::shared_ptr<SourceTerm>> src = {rec};
            SundialsOdeSolver ode;
            const std::vector<Real> atol = SundialsOdeSolver::cellAbsTolerances(y.data(), 2, false, 1.0e-12, 1.0e-8);
            // dominant species: atol_frac x cell total; trace species: 0.01 rtol x own density (never below 1e-6 atol_frac x total)
            CHECK(close(atol[1 * NUM_ODE_VARS + D_INDEX], 1.0e-12 * (1.0 + rho_i0), 1.0e-12), "dominant density: atol_frac x cell total");
            CHECK(close(atol[0 * NUM_ODE_VARS + D_INDEX], std::max(0.01 * 1.0e-8 * rho_i0, 1.0e-18 * (1.0 + rho_i0)), 1.0e-12),
                  "trace density: 0.01 rtol x own density, floored: " << atol[0 * NUM_ODE_VARS + D_INDEX]);
            std::vector<Real> y_new = y;
            const bool ok = ode.solveCell(y_new.data(), neq, t, reg, src, 1.0e-8, atol, 50000);
            const Real exact = rho_i0 / (1.0 + k * rho_i0 * t);
            CHECK(ok, "CVODE succeeds");
            CHECK(std::abs(y_new[0 * NUM_ODE_VARS + D_INDEX] - exact) <= 1.0e-5 * exact,
                  "trace species accurate to 1e-5 relative: " << y_new[0 * NUM_ODE_VARS + D_INDEX] << " vs " << exact);
            // a single absolute tolerance of 1e-8 (the former default) is 10x larger than the species itself: no error control
            std::vector<Real> y_old = y;
            ode.solveCell(y_old.data(), neq, t, reg, src, 1.0e-8, std::vector<Real>(neq, 1.0e-8), 50000);
            const Real err_old = std::abs(y_old[0 * NUM_ODE_VARS + D_INDEX] - exact) / exact;
            const Real err_new = std::abs(y_new[0 * NUM_ODE_VARS + D_INDEX] - exact) / exact;
            CHECK(err_new < err_old || err_old < 1.0e-5, "per-cell tolerance is not worse than the former absolute tolerance");
            std::cout << "  [PASS] 10. CVODE: trace-species error " << err_new << " (single atol 1e-8 gave " << err_old << ")\n";
        }

        // -------------------------------------------------- 11. equal_e_i_temp (electrons carried by the charged fluids)
        {
            SpeciesRegistry reg;
            auto eos = std::make_shared<IdealGasEOS>(5.0 / 3.0);
            reg.addSpecies(Species(0, "H+", 1.0, 1.0, true, eos));
            reg.addSpecies(Species(1, "H",  1.0, 0.0, false, eos));
            reg.addSpecies(Species(2, "He++", 4.0, 2.0, true, eos));
            reg.setEqualElectronTemperature(true);
            CHECK(reg.getSpecies(0).thermal_particles == 2.0 && reg.getSpecies(1).thermal_particles == 1.0 &&
                  reg.getSpecies(2).thermal_particles == 3.0, "thermal particles per heavy particle: 1 + Z for the charged species");
            // all fluids at T = 2: p_s = d_s n_s T
            const Real T = 2.0;
            const std::vector<Real> rho = {0.5, 0.4, 0.8};
            const std::vector<Real> p = {2.0 * 0.5 * T, 1.0 * 0.4 * T, 3.0 * (0.8 / 4.0) * T};
            auto y = makeState(reg, rho, p, 0.0, false);
            const StateVectorView st(y.data(), 3);
            for (int sp = 0; sp < 3; ++sp) CHECK(close(st.getSpeciesTemperature(sp, reg), T, 1.0e-13), "species temperature p m / (d rho) = T");
            CHECK(close(st.getMixtureTemperature(reg), T, 1.0e-13), "mixture temperature includes the electrons");
            const ElectronCellState cell = makeElectronCellState(st, reg);
            CHECK(cell.equal_e_i_temp && close(cell.T_e, T, 1.0e-13) && close(cell.n_e, 0.5 + 2.0 * 0.2, 1.0e-13) &&
                  close(cell.p_e, cell.n_e * T, 1.0e-13), "T_e = temperature of the charged fluids, p_e = n_e T");
            // default routing (generic, all species): a gain by heat capacity d_s n_s / (gamma_s - 1), a debit by thermal energy
            // p_s / (gamma_s - 1); every fluid is a recipient, the neutral included. All fluids are at T here, so the two agree.
            EnergyRouting r;
            for (EnergyChannel ch : {EnergyChannel::PhotoHeating, EnergyChannel::ReactionHeat, EnergyChannel::RadiativeCooling,
                                     EnergyChannel::ElectronLoss}) {
                for (Real rate : {1.0, -1.0}) {
                    defaultEnergyRouting(ch, cell, r, rate);
                    Real wsum = 0.0, Ctot = 0.0, C[3];
                    for (int sp = 0; sp < 3; ++sp) {
                        wsum += r.w[sp];
                        C[sp] = reg.getSpecies(sp).thermal_particles * (rho[sp] / reg.getSpecies(sp).mass) / (5.0 / 3.0 - 1.0);
                        Ctot += C[sp];
                    }
                    bool ok = (r.w_e == 0.0);
                    for (int sp = 0; sp < 3; ++sp) ok = ok && r.w[sp] > 0.0 && close(r.w[sp] / wsum, C[sp] / Ctot, 1.0e-13);
                    CHECK(ok, "common temperature: weights = C_s / sum C (single-temperature gas) for gain and debit, every fluid a recipient, channel "
                              << static_cast<int>(ch) << ", rate " << rate);
                }
            }
            {   // different temperatures: a gain gives the same dT to every fluid, a debit the same FRACTION of every thermal energy
                ElectronCellState hot_cold = cell;
                hot_cold.p[0] = 0.01;    // cold H+
                hot_cold.p[1] = 0.02;    // cold neutral
                hot_cold.p[2] = 4.0;     // hot He++
                defaultEnergyRouting(EnergyChannel::ReactionHeat, hot_cold, r, -1.0);
                Real wsum = r.w[0] + r.w[1] + r.w[2];
                const Real e0 = hot_cold.p[0], e1 = hot_cold.p[1], e2 = hot_cold.p[2];
                CHECK(r.w[1] > 0.0, "the neutral is a recipient");
                CHECK(close((r.w[0] / wsum) / e0, (r.w[2] / wsum) / e2, 1.0e-12) && close((r.w[1] / wsum) / e1, (r.w[2] / wsum) / e2, 1.0e-12),
                      "debit: the same fraction of every fluid's thermal energy");
                defaultEnergyRouting(EnergyChannel::ReactionHeat, hot_cold, r, 1.0);
                wsum = r.w[0] + r.w[1] + r.w[2];
                Real dT[3];
                for (int sp = 0; sp < 3; ++sp) {
                    const Real C = reg.getSpecies(sp).thermal_particles * (rho[sp] / reg.getSpecies(sp).mass) / (5.0 / 3.0 - 1.0);
                    dT[sp] = r.w[sp] / wsum / C;
                }
                CHECK(close(dT[0], dT[1], 1.0e-12) && close(dT[0], dT[2], 1.0e-12), "gain: equal temperature change of every fluid");
            }
            // heat_capacity routing: every fluid changes its temperature by the same amount
            {
                ProblemParams hc; hc.set(kEnergyRoutingModeKey, 1.0);
                std::vector<Real> d(y.size(), 0.0);
                routeEnergy(d.data(), EnergyChannel::PhotoHeating, cell, hc, 0.3);
                Real dT[3];
                for (int sp = 0; sp < 3; ++sp) {
                    const Real n = rho[sp] / reg.getSpecies(sp).mass;
                    dT[sp] = d[sp * NUM_ODE_VARS + ENG_INDEX] * (5.0 / 3.0 - 1.0) / (reg.getSpecies(sp).thermal_particles * n);
                }
                CHECK(close(dT[0], dT[1], 1.0e-12) && close(dT[0], dT[2], 1.0e-12), "heat_capacity: equal temperature change of all fluids");
            }
            // recombination H+ + e- -> H and its inverse conserve mass, momentum and total energy exactly
            for (int dir = 0; dir < 2; ++dir) {
                auto yy = makeState(reg, rho, p, 0.0, false);
                const int neq = static_cast<int>(yy.size());
                const Real E0 = totalComp(yy, 3, ENG_INDEX), M0 = totalComp(yy, 3, D_INDEX), Px0 = totalComp(yy, 3, MX_INDEX);
                std::vector<std::shared_ptr<SourceTerm>> src;
                if (dir == 0) src.push_back(std::make_shared<RecombinationSource>(1.2, "H+", "H"));
                else src.push_back(std::make_shared<ChargeExchangeSource>(0.9, "H+", "H"));
                std::vector<Real> d(neq, 0.0);
                evaluateStiffRates(reg, src, nullptr, yy.data(), d.data(), 0.0, neq);
                CHECK(std::abs(totalComp(d, 3, ENG_INDEX)) < 1.0e-13 * (1.0 + std::abs(E0)), (dir == 0 ? "recombination" : "charge exchange") << ": energy rates sum to zero: " << totalComp(d, 3, ENG_INDEX));
                CHECK(std::abs(totalComp(d, 3, D_INDEX)) < 1.0e-14 && std::abs(totalComp(d, 3, MX_INDEX)) < 1.0e-14, "mass and momentum rates sum to zero");
                SundialsOdeSolver ode;
                CHECK(ode.solveCell(yy.data(), neq, 0.3, reg, src, 1.0e-10, std::vector<Real>(neq, 1.0e-14), 50000), "CVODE succeeds");
                CHECK(close(totalComp(yy, 3, ENG_INDEX), E0, 1.0e-9) && close(totalComp(yy, 3, D_INDEX), M0, 1.0e-10) &&
                      close(totalComp(yy, 3, MX_INDEX), Px0, 1.0e-9), "integrated conservation");
            }
            // the network charge exchange with inherit: the rates of ChargeExchangeSource, including the electron pool (the ion
            // leaves its electron behind, the new ion takes one at the heavy-particle temperature)
            {
                auto yy = makeState(reg, rho, p, 0.0, false);
                std::vector<Real> dcx(yy.size(), 0.0), dn(yy.size(), 0.0);
                ChargeExchangeSource(0.9, "H+", "H").computeRHS(reg, yy.data(), dcx.data(), 0.0);
                const StateVectorView sy(yy.data(), 3);
                const SpeciesPrimitiveState pi = sy.getSpeciesPrimitive(0, reg), pn = sy.getSpeciesPrimitive(1, reg);
                const Real du2 = (pn.vx - pi.vx) * (pn.vx - pi.vx) + (pn.vy - pi.vy) * (pn.vy - pi.vy) + (pn.vz - pi.vz) * (pn.vz - pi.vz);
                const Real v_rel = std::sqrt(du2 + (8.0 / M_PI) * (sy.getSpeciesTemperature(0, reg) + sy.getSpeciesTemperature(1, reg)));
                g_rate0 = pn.rho * 0.9 * v_rel * pi.rho;   // masses 1
                ReactionNetwork net;
                net.add("H+ + H -> H + H+", reg, 0.0, 0.0, {{"H+", "H"}, {"H", "H+"}});
                net.validate(reg);
                MultiFluidReactionEngine(std::make_shared<ReactionNetwork>(net), ProblemParams()).computeRHS(reg, yy.data(), dn.data(), 0.0);
                Real worst = 0.0;
                for (size_t v = 0; v < yy.size(); ++v) worst = std::max(worst, std::abs(dn[v] - dcx[v]));
                CHECK(worst < 1.0e-14 && dcx[0 * NUM_ODE_VARS + ENG_INDEX] != 0.0,
                      "equal_e_i_temp: network charge exchange with inherit = ChargeExchangeSource (largest difference " << worst << ")");
            }
            // recombination of a fluid of ions and electrons: the energy of the destroyed electrons stays in the charged gas,
            // so the ion fluid, which loses half of its thermal energy with the electrons, ends at the temperature of the
            // heavy particles: T(H+) is unchanged by the loss of particles
            {
                SpeciesRegistry reg2;
                reg2.addSpecies(Species(0, "H+", 1.0, 1.0, true, eos));
                reg2.addSpecies(Species(1, "H",  1.0, 0.0, false, eos));
                reg2.setEqualElectronTemperature(true);
                auto yy = makeState(reg2, {0.8, 0.1}, {2.0 * 0.8 * 3.0, 0.1 * 3.0}, 0.0, false);
                std::vector<Real> d(yy.size(), 0.0);
                RecombinationSource rec(1.0, "H+", "H");
                rec.computeRHS(reg2, yy.data(), d.data(), 0.0);
                // heavy-particle thermal energy leaving the ion fluid per unit time: (thermal / d) * (dm / rho); the neutral gains it
                const Real e_th0 = yy[0 * NUM_ODE_VARS + ENG_INDEX] - 0.5 * (yy[1] * yy[1] + yy[2] * yy[2] + yy[3] * yy[3]) / 0.8;
                const Real dm = 1.0 * 0.8 * 0.8;                 // k n_e n_i m
                const Real kin_n = 0.5 * (yy[1] * yy[1] + yy[2] * yy[2] + yy[3] * yy[3]) / 0.8 / 0.8 * dm;
                const Real expect_to_neutral = kin_n + e_th0 / 2.0 / 0.8 * dm;
                // the pool (thermal energy of the destroyed electrons) is a gain shared by all fluids in proportion to their heat
                // capacity (defaultEnergyRouting); the neutral receives, besides the moved energy, its share of it
                const StateVectorView st2(yy.data(), 2);
                const ElectronCellState cell2 = makeElectronCellState(st2, reg2);
                Real Cw[2], Ct = 0.0;
                for (int k = 0; k < 2; ++k) { Cw[k] = cell2.dof[k] * cell2.n[k] / (cell2.gamma[k] - 1.0); Ct += Cw[k]; }
                const Real e_el = e_th0 * 0.5 / 0.8 * dm;
                CHECK(close(d[1 * NUM_ODE_VARS + ENG_INDEX], expect_to_neutral + e_el * Cw[1] / Ct, 1.0e-12),
                      "the neutral receives the moved energy and its heat-capacity share of the pool: "
                      << d[1 * NUM_ODE_VARS + ENG_INDEX] << " vs " << expect_to_neutral + e_el * Cw[1] / Ct);
                // the ion fluid loses its full energy of that mass and gets its share of the thermal energy of the destroyed electrons
                CHECK(close(d[0 * NUM_ODE_VARS + ENG_INDEX], -(kin_n + e_th0 / 0.8 * dm) + e_el * Cw[0] / Ct, 1.0e-12),
                      "ion fluid: loses the energy of the converted mass, receives its share of the thermal energy of the destroyed electrons");
                CHECK(std::abs(d[0 * NUM_ODE_VARS + ENG_INDEX] + d[1 * NUM_ODE_VARS + ENG_INDEX]) < 1.0e-12, "recombination: energy rates sum to zero");
            }
            // the electron energy of a reaction (Reaction::electron_energy, here the ionization energy that an electron-impact
            // ionization takes from the impacting electron): where the charged fluids carry their electrons it is taken from the
            // common pool, so the energy of the fluids changes by exactly R * electron_energy, shared as a debit of thermal energy;
            // without any electron thermal energy in the model (no electron model, every fluid one thermal particle) it is ignored
            for (int carried = 0; carried < 2; ++carried) {
                SpeciesRegistry reg3;
                reg3.addSpecies(Species(0, "H+", 1.0, 1.0, true, eos));
                reg3.addSpecies(Species(1, "H",  1.0, 0.0, false, eos));
                if (carried) reg3.setEqualElectronTemperature(true);
                const Real d0 = reg3.getSpecies(0).thermal_particles;
                auto yy = makeState(reg3, {0.3, 0.7}, {d0 * 0.3 * 2.0, 0.7 * 2.0}, 0.0, false);
                ReactionNetwork net;
                const Real eps = -0.25, R = 0.4;
                net.add("H + e- -> H+ + e- + e-", reg3, 0.0, eps);
                net.validate(reg3);
                const StateVectorView sv(yy.data(), 2);
                const ElectronCellState c3 = makeElectronCellState(sv, reg3);
                std::vector<Real> d(yy.size(), 0.0);
                applyReaction(d.data(), sv, reg3, net.reaction(0), R, c3, ProblemParams());
                const Real dE = d[0 * NUM_ODE_VARS + ENG_INDEX] + d[1 * NUM_ODE_VARS + ENG_INDEX];
                CHECK(std::abs(d[0 * NUM_ODE_VARS + D_INDEX] + d[1 * NUM_ODE_VARS + D_INDEX]) < 1.0e-14, "ionization: mass rates sum to zero");
                CHECK(close(dE, carried ? R * eps : 0.0, 1.0e-12),
                      (carried ? "electrons carried by the fluids: the energy changes by R * electron_energy: "
                               : "no electron thermal energy in the model: electron_energy is ignored: ") << dE);
            }
            std::cout << "  [PASS] 11. equal_e_i_temp: temperatures, routing weights, conserving ionization / recombination bookkeeping, charge exchange with inherit, electron energy of reactions\n";
        }

        // -------------------------------------------------- 12. shared derived quantities of one stiff evaluation
        {
            SpeciesRegistry reg;
            auto eos = std::make_shared<IdealGasEOS>(5.0 / 3.0);
            reg.addSpecies(Species(0, "H+", 1.0, 1.0, true, eos));
            reg.addSpecies(Species(1, "H",  1.0, 0.0, false, eos));
            reg.addSpecies(Species(2, "He++", 4.0, 2.0, true, eos));
            reg.setElectronModel(true, 5.0 / 3.0);
            const int ns = 3;
            g_nu = 3.0; g_Cei = 0.5; g_Cen = 0.2;
            std::vector<std::shared_ptr<SourceTerm>> src = {
                std::make_shared<MultiFluidCollisionEngine>(ProblemParams()),
                std::make_shared<ElectronThermalExchangeSource>(ProblemParams()),
                std::make_shared<RecombinationSource>(1.2, "H+", "H"),
                std::make_shared<ChargeExchangeSource>(0.9, "H+", "H")};
            ElectronBookkeeping eb{ProblemParams()};
            auto y = makeState(reg, {0.9, 0.6, 0.2}, {0.4, 0.2, 0.1}, 0.7, true);
            const int neq = static_cast<int>(y.size());
            // rates without the cache: every source on its own, then the electron-number rule (as evaluateStiffRates)
            auto uncached = [&](const std::vector<Real>& yy) {
                std::vector<Real> d(neq, 0.0);
                for (const auto& sr : src) sr->computeRHS(reg, yy.data(), d.data(), 0.0);
                eb.apply(reg, yy.data(), d.data());
                return d;
            };
            auto same = [](const SpeciesPrimitiveState& a, const SpeciesPrimitiveState& b) {
                return a.rho == b.rho && a.vx == b.vx && a.vy == b.vy && a.vz == b.vz && a.pressure == b.pressure;
            };
            // (a) the rates of one evaluation are bit-identical to the uncached ones
            std::vector<Real> d(neq, 0.0);
            evaluateStiffRates(reg, src, &eb, y.data(), d.data(), 0.0, neq);
            const std::vector<Real> d_ref = uncached(y);
            bool identical = true;
            for (int i = 0; i < neq; ++i) identical = identical && (d[i] == d_ref[i]);
            CHECK(identical, "rates with the shared cache are bit-identical to the uncached rates");
            CHECK(threadPrimitiveCache().y == nullptr && threadElectronCellCache().y == nullptr, "no cache active after the evaluation");
            // (b) inside a scope: the cached values are those of the direct computation, at the first and later requests
            {
                const StiffEvaluationCache scope(y.data(), ns);
                const StateVectorView v(y.data(), ns);
                for (int sp = 0; sp < ns; ++sp) {
                    CHECK(same(v.getSpeciesPrimitive(sp, reg), v.computeSpeciesPrimitive(sp, reg)), "first request = direct, species " << sp);
                    CHECK(same(v.getSpeciesPrimitive(sp, reg), v.computeSpeciesPrimitive(sp, reg)), "cached request = direct, species " << sp);
                    CHECK(v.getSpeciesTemperature(sp, reg) == StateVectorView(y.data(), ns).getSpeciesTemperature(sp, reg), "temperature");
                }
                const ElectronCellState a = makeElectronCellState(v, reg), b = makeElectronCellState(v, reg);
                const ElectronCellState c = computeElectronCellState(v, reg);
                bool cell_same = a.n_e == c.n_e && a.T_e == c.T_e && a.p_e == c.p_e && b.n_e == c.n_e && b.T_e == c.T_e;
                for (int sp = 0; sp < ns; ++sp) cell_same = cell_same && a.T[sp] == c.T[sp] && a.p[sp] == c.p[sp] && a.n[sp] == c.n[sp];
                CHECK(cell_same, "cached ElectronCellState = direct computation");
            }
            // (c) the same buffer with new contents (as CVODE reuses its buffer): no stale value, inside or outside a scope
            {
                std::vector<Real> y2 = y;
                {
                    const StiffEvaluationCache scope(y2.data(), ns);
                    StateVectorView(y2.data(), ns).getSpeciesPrimitive(0, reg);
                    makeElectronCellState(StateVectorView(y2.data(), ns), reg);
                }
                y2[0 * NUM_ODE_VARS + D_INDEX] *= 2.0;
                y2[0 * NUM_ODE_VARS + ENG_INDEX] *= 3.0;
                const StateVectorView v2(y2.data(), ns);
                CHECK(v2.getSpeciesPrimitive(0, reg).pressure == v2.computeSpeciesPrimitive(0, reg).pressure &&
                      v2.getSpeciesPrimitive(0, reg).pressure != StateVectorView(y.data(), ns).computeSpeciesPrimitive(0, reg).pressure,
                      "after the scope: the new contents are used");
                std::vector<Real> d2(neq, 0.0);
                evaluateStiffRates(reg, src, &eb, y2.data(), d2.data(), 0.0, neq);
                const std::vector<Real> d2_ref = uncached(y2);
                bool id2 = true;
                for (int i = 0; i < neq; ++i) id2 = id2 && (d2[i] == d2_ref[i]);
                CHECK(id2, "second evaluation of the same buffer with new contents: bit-identical to the uncached rates");
            }
            // (d) nested scopes: the inner one takes over, the outer one is restored (with empty caches) at its end
            {
                std::vector<Real> y2 = y;
                y2[1 * NUM_ODE_VARS + ENG_INDEX] *= 1.5;
                const StiffEvaluationCache outer(y.data(), ns);
                const StateVectorView v(y.data(), ns), v2(y2.data(), ns);
                v.getSpeciesPrimitive(1, reg);
                {
                    const StiffEvaluationCache inner(y2.data(), ns);
                    CHECK(threadPrimitiveCache().y == y2.data(), "inner scope active");
                    CHECK(same(v.getSpeciesPrimitive(1, reg), v.computeSpeciesPrimitive(1, reg)), "outer vector during the inner scope: direct value");
                    CHECK(same(v2.getSpeciesPrimitive(1, reg), v2.computeSpeciesPrimitive(1, reg)), "inner vector: cached value");
                }
                CHECK(threadPrimitiveCache().y == y.data() && !threadPrimitiveCache().have[1], "outer scope restored with an empty cache");
                CHECK(same(v.getSpeciesPrimitive(1, reg), v.computeSpeciesPrimitive(1, reg)), "outer vector after the inner scope");
            }
            CHECK(threadPrimitiveCache().y == nullptr, "no cache active after the nested scopes");
            g_nu = 0.0; g_Cei = 0.0; g_Cen = 0.0;
            std::cout << "  [PASS] 12. shared derived quantities of a stiff evaluation: bit-identical, never stale, nesting\n";
        }

        // -------------------------------------------------- 13. default energy routing: generic, N species, every electron model
        // A gain is shared in proportion to the heat capacity C_s = d_s n_s / (gamma_s - 1) (equal temperature rise of every
        // component), a debit in proportion to the thermal energy e_s = p_s / (gamma_s - 1) (the same fraction of every
        // component's energy); with evolved electrons the electron channels go to the electrons alone.
        {
            struct Spec { const char* name; Real m, Z, gamma; };
            const std::vector<Spec> specs5 = {{"A+", 1.0, 1.0, 5.0 / 3.0}, {"M2+", 2.0, 1.0, 1.4}, {"B++", 4.0, 2.0, 5.0 / 3.0},
                                              {"N1", 1.0, 0.0, 5.0 / 3.0}, {"N2", 2.0, 0.0, 1.4}};
            // 16 species (kMaxSpecies): alternating ions and neutrals with different masses, charges and gammas
            std::vector<Spec> specs16_build;
            for (int k = 0; k < 16; ++k) specs16_build.push_back({"S", 1.0 + 0.5 * (k % 5), (k % 3 == 0) ? 1.0 + (k % 2) : 0.0, (k % 2) ? 1.4 : 5.0 / 3.0});
            if (specs16_build[0].Z == 0.0) specs16_build[0].Z = 1.0;
            const std::vector<Spec>& specs16 = specs16_build;
            const Real ge = 5.0 / 3.0;
            int n_cases = 0;
            for (const auto* specs : {&specs5, &specs16}) {
                const int ns = static_cast<int>(specs->size());
                for (int model = 0; model < 3; ++model) {            // 0 none, 1 evolved, 2 equal_e_i_temp
                    SpeciesRegistry reg;
                    for (int k = 0; k < ns; ++k) {
                        const Spec& sp = (*specs)[k];
                        reg.addSpecies(Species(k, sp.name + std::to_string(k), sp.m, sp.Z, sp.Z > 0.0, std::make_shared<IdealGasEOS>(sp.gamma)));
                    }
                    if (model == 1) reg.setElectronModel(true, ge);
                    if (model == 2) reg.setEqualElectronTemperature(true);
                    const bool ev = (model == 1);
                    // widely different temperatures (T from 0.02 to 50) and densities
                    std::vector<Real> y(ns * NUM_ODE_VARS + NUM_MAG_VARS + (ev ? 1 : 0), 0.0);
                    for (int k = 0; k < ns; ++k) {
                        const Real rho = 0.1 + 0.07 * k, T = 0.02 * std::pow(1.6, k % 12) * 4.0;
                        const Real d = reg.getSpecies(k).thermal_particles;
                        const Real p = d * (rho / (*specs)[k].m) * T;
                        const Real u[3] = {0.3, -0.2, 0.1};
                        y[k * NUM_ODE_VARS + D_INDEX] = rho;
                        y[k * NUM_ODE_VARS + MX_INDEX] = rho * u[0];
                        y[k * NUM_ODE_VARS + MY_INDEX] = rho * u[1];
                        y[k * NUM_ODE_VARS + MZ_INDEX] = rho * u[2];
                        y[k * NUM_ODE_VARS + ENG_INDEX] = p / ((*specs)[k].gamma - 1.0) + 0.5 * rho * (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
                    }
                    const int iee = ns * NUM_ODE_VARS + NUM_MAG_VARS;
                    if (ev) y[iee] = 0.7;
                    const StateVectorView st(y.data(), ns);
                    const ElectronCellState cell = makeElectronCellState(st, reg);
                    for (EnergyChannel ch : {EnergyChannel::PhotoHeating, EnergyChannel::ReactionHeat, EnergyChannel::RadiativeCooling,
                                             EnergyChannel::ElectronLoss}) {
                        const bool electron_channel = ev && ch != EnergyChannel::ReactionHeat;
                        // heat capacities C and thermal energies e of the components (species, then the electrons)
                        std::vector<Real> C(ns + 1, 0.0), e(ns + 1, 0.0);
                        for (int k = 0; k < ns; ++k) {
                            C[k] = cell.dof[k] * cell.n[k] / (cell.gamma[k] - 1.0);
                            e[k] = cell.p[k] / (cell.gamma[k] - 1.0);
                        }
                        // with evolved electrons ReactionHeat is energy of the heavy particles only (Reaction::electron_energy is theirs)
                        if (ev && ch != EnergyChannel::ReactionHeat) { C[ns] = cell.n_e / (ge - 1.0); e[ns] = cell.p_e / (ge - 1.0); }
                        Real Ctot = 0.0, etot = 0.0;
                        for (int k = 0; k <= ns; ++k) { Ctot += C[k]; etot += e[k]; }
                        for (Real rate : {2.5, -0.4 * etot}) {         // a gain, and a debit of 40 % of the thermal energy of the cell
                            std::vector<Real> d(y.size(), 0.0);
                            routeEnergy(d.data(), ch, cell, ProblemParams(), rate);
                            std::vector<Real> dE(ns + 1, 0.0);
                            Real sum = 0.0;
                            for (int k = 0; k < ns; ++k) { dE[k] = d[k * NUM_ODE_VARS + ENG_INDEX]; sum += dE[k]; }
                            if (ev) { dE[ns] = d[iee]; sum += dE[ns]; }
                            if (ev && ch == EnergyChannel::ReactionHeat) CHECK(dE[ns] == 0.0, "N=" << ns << ": ReactionHeat does not reach the evolved electrons");
                            ++n_cases;
                            CHECK(close(sum, rate, 1.0e-12), "N=" << ns << " model " << model << " ch " << static_cast<int>(ch) << ": energy of the rate is conserved exactly: " << sum << " vs " << rate);
                            if (electron_channel) {
                                Real heavy = 0.0;
                                for (int k = 0; k < ns; ++k) heavy += std::abs(dE[k]);
                                CHECK(heavy == 0.0 && close(dE[ns], rate, 1.0e-13), "N=" << ns << ": electron channel with evolved electrons goes to the electrons alone");
                                continue;
                            }
                            const int ncomp = ns + ((ev && ch != EnergyChannel::ReactionHeat) ? 1 : 0);
                            for (int k = 0; k < ncomp; ++k) {
                                if (rate > 0.0) {
                                    // equal temperature rise: dE_k / C_k is the same for all components
                                    CHECK(close(dE[k] / C[k], rate / Ctot, 1.0e-12), "N=" << ns << " model " << model << ": gain, equal dT of component " << k);
                                } else {
                                    // the same fraction of every component's thermal energy, and none overdrawn
                                    CHECK(close(dE[k] / e[k], rate / etot, 1.0e-12), "N=" << ns << " model " << model << ": debit, the same fraction of component " << k);
                                    CHECK(e[k] + dE[k] >= 0.0, "N=" << ns << ": no component overdrawn by a debit smaller than the cell's thermal energy");
                                }
                            }
                        }
                        // a cell without thermal energy cannot pay a debit: nothing is applied (no NaN, no negative energy)
                        {
                            ElectronCellState cold = cell;
                            for (int k = 0; k < ns; ++k) cold.p[k] = 0.0;
                            cold.p_e = 0.0;
                            std::vector<Real> d(y.size(), 0.0);
                            if (!electron_channel) routeEnergy(d.data(), ch, cold, ProblemParams(), -1.0);
                            bool zero = true;
                            for (Real v : d) zero = zero && (v == 0.0);
                            CHECK(zero, "N=" << ns << ": a debit on a cell without thermal energy applies nothing");
                        }
                    }
                }
            }
            std::cout << "  [PASS] 13. default routing, N = 5 and 16 species, models none / evolved / equal_e_i_temp (" << n_cases
                      << " rates): exact conservation, equal dT for gains, equal fractions for debits, no overdraw\n";
        }

        // -------------------------------------------------- 14. explicit Heun-Euler pre-step (tulip.ode_optimise)
        {
            SpeciesRegistry reg = makeRegistry(false);
            const Real rtol = 1.0e-6, atol_frac = 1.0e-12;
            g_Cei = 0.0; g_Cen = 0.0;
            std::vector<std::shared_ptr<SourceTerm>> src = {std::make_shared<MultiFluidCollisionEngine>(ProblemParams())};
            auto run = [&](Real nu, Real dt, std::vector<Real>& y, std::vector<Real>& y_cv) {
                g_nu = nu;
                y = makeState(reg, {1.0, 0.5, 0.4}, {0.5, 0.1, 0.03}, 0.0, false);
                const int neq = static_cast<int>(y.size());
                std::vector<Real> f0(neq, 0.0);
                evaluateStiffRates(reg, src, nullptr, y.data(), f0.data(), 0.0, neq);
                const std::vector<Real> atol = SundialsOdeSolver::cellAbsTolerances(y.data(), 3, false, atol_frac, rtol);
                y_cv = y;
                CHECK(SundialsOdeSolver().solveCell(y_cv.data(), neq, dt, reg, src, rtol, atol, 50000), "CVODE succeeds");
                const std::vector<Real> y_in = y;
                const bool ok = SundialsOdeSolver::explicitHeunStep(reg, src, nullptr, y, f0, atol, rtol, dt, 0.0, false);
                if (!ok) CHECK(y == y_in, "a rejected step leaves the state unchanged");
                return std::make_pair(ok, atol);
            };
            // slow cell (nu dt = 1e-4): accepted; the Heun step agrees with CVODE within the tolerances
            {
                std::vector<Real> y, y_cv;
                const auto res = run(1.0e-3, 0.1, y, y_cv);
                CHECK(res.first, "a slow cell (nu dt = 1e-4) is accepted");
                const std::vector<Real> y0 = makeState(reg, {1.0, 0.5, 0.4}, {0.5, 0.1, 0.03}, 0.0, false);
                Real worst = 0.0;
                for (size_t v = 0; v < y.size(); ++v) {
                    if (v >= 3 * NUM_ODE_VARS) continue;
                    worst = std::max(worst, std::abs(y[v] - y_cv[v]) / (rtol * std::abs(y0[v]) + res.second[v]));
                }
                CHECK(worst < 1.0, "Heun step within one tolerance unit of CVODE (largest weighted difference " << worst << ")");
                CHECK(std::abs(totalComp(y, 3, MX_INDEX) - totalComp(y0, 3, MX_INDEX)) < 1.0e-13 &&
                      std::abs(totalComp(y, 3, MY_INDEX) - totalComp(y0, 3, MY_INDEX)) < 1.0e-13 &&
                      std::abs(totalComp(y, 3, ENG_INDEX) - totalComp(y0, 3, ENG_INDEX)) < 1.0e-13 &&
                      std::abs(totalComp(y, 3, D_INDEX) - totalComp(y0, 3, D_INDEX)) < 1.0e-13,
                      "mass, momentum and energy conserved by the Heun step");
                CHECK(y != y0, "the accepted step changes the state");
            }
            // stiff cell (nu dt = 100): rejected, the state is left to CVODE
            {
                std::vector<Real> y, y_cv;
                const auto res = run(1.0e3, 0.1, y, y_cv);
                CHECK(!res.first, "a stiff cell (nu dt = 100) is rejected");
            }
            g_nu = 0.0;
            std::cout << "  [PASS] 14. explicit Heun-Euler pre-step: slow cell accepted and within tolerance of CVODE, conservative, stiff cell rejected\n";
        }

        // -------------------------------------------------- 15. CVODE linear algebra (tulip.cvode_fast_lu, tulip.cvode_reuse_jacobian)
        {
            // ion, neutral, He++ and evolved electrons (16 unknowns): stiff collisions and electron exchange
            SpeciesRegistry reg = makeRegistry(true);
            const Real ge = 5.0 / 3.0, rtol = 1.0e-8, atol_frac = 1.0e-12, dt = 2.0e-3;   // nu dt = 0.1: the state stays near its start
            g_nu = 50.0; g_Cei = 0.7; g_Cen = 0.3;
            std::vector<std::shared_ptr<SourceTerm>> src = {std::make_shared<MultiFluidCollisionEngine>(ProblemParams()),
                                                            std::make_shared<ElectronThermalExchangeSource>(ProblemParams())};
            const int iee = 3 * NUM_ODE_VARS + NUM_MAG_VARS;
            auto cell = [&](Real f) {   // f scales the densities and pressures
                const Real n_e = 1.0 + 2.0 * 0.4 / 4.0;
                return makeState(reg, {1.0 * f, 0.5 * f, 0.4 * f}, {0.5 * f, 0.1 * f, 0.03 * f}, f * n_e * 2.0 / (ge - 1.0), true);
            };
            auto solve = [&](SundialsOdeSolver& ode, std::vector<Real>& y, SundialsOdeStats& st) {
                const std::vector<Real> atol = SundialsOdeSolver::cellAbsTolerances(y.data(), 3, true, atol_frac, rtol);
                return ode.solveCell(y.data(), static_cast<int>(y.size()), dt, reg, src, rtol, atol, 50000, &st, nullptr);
            };
            // reference: SUNDIALS' dense LU, CVODE's own Jacobian
            std::vector<Real> y_ref = cell(1.0);
            SundialsOdeStats st_ref;
            {
                SundialsOdeSolver ode;
                CHECK(solve(ode, y_ref, st_ref), "CVODE succeeds (reference)");
            }
            CHECK(st_ref.num_jac_evals >= 1 && st_ref.num_jac_reused == 0, "the reference forms its Jacobian");
            // fast LU: the same operations as SUNDIALS' LU, the result is identical bit for bit
            {
                SundialsOdeSolver ode;
                ode.setFastDenseLU(true);
                std::vector<Real> y = cell(1.0);
                SundialsOdeStats st;
                CHECK(solve(ode, y, st), "CVODE succeeds (fast LU)");
                CHECK(y == y_ref && st.num_steps == st_ref.num_steps && st.num_nonlin_iters == st_ref.num_nonlin_iters,
                      "fast LU identical bit for bit to SUNLinSol_Dense");
            }
            // TULIP's Jacobian with a gate of 0 (never reused): the difference quotients of CVODE, identical bit for bit
            {
                SundialsOdeSolver ode;
                ode.setJacobianReuse(true, 0.0, 8);
                std::vector<Real> y = cell(1.0);
                SundialsOdeStats st;
                CHECK(solve(ode, y, st), "CVODE succeeds (TULIP's Jacobian)");
                CHECK(y == y_ref && st.num_jac_evals == st_ref.num_jac_evals && st.num_jac_reused == 0,
                      "TULIP's difference-quotient Jacobian identical bit for bit to CVODE's");
            }
            // reuse: a neighbouring cell (state 5 % away) takes the Jacobian of the previous one; a cell twice as dense does not
            {
                SundialsOdeSolver ode;
                ode.setFastDenseLU(true);
                ode.setJacobianReuse(true, 0.3, 8);
                std::vector<Real> y1 = cell(1.0), y2 = cell(1.05), y3 = cell(2.0);
                const std::vector<Real> y2_0 = y2;
                SundialsOdeStats st;
                CHECK(solve(ode, y1, st), "CVODE succeeds (first cell)");
                CHECK(st.num_jac_reused == 0, "the first cell forms its Jacobian");
                CHECK(solve(ode, y2, st), "CVODE succeeds (neighbouring cell)");
                CHECK(st.num_jac_reused == 1, "the neighbouring cell reuses the Jacobian (" << st.num_jac_reused << ")");
                const long reused_before = st.num_jac_reused;
                CHECK(solve(ode, y3, st), "CVODE succeeds (dissimilar cell)");
                CHECK(st.num_jac_reused == reused_before, "a cell outside the gate forms its own Jacobian");
                // the neighbouring cell against its solution with CVODE's own Jacobian: within the tolerances
                std::vector<Real> y2_ref = y2_0;
                SundialsOdeStats st2;
                SundialsOdeSolver ode_ref;
                CHECK(solve(ode_ref, y2_ref, st2), "CVODE succeeds (neighbouring cell, reference)");
                const std::vector<Real> atol = SundialsOdeSolver::cellAbsTolerances(y2_0.data(), 3, true, atol_frac, rtol);
                Real worst = 0.0;
                for (size_t v = 0; v < y2.size(); ++v) {
                    if (v >= 3 * NUM_ODE_VARS && v < static_cast<size_t>(iee)) continue;
                    worst = std::max(worst, std::abs(y2[v] - y2_ref[v]) / (rtol * std::abs(y2_ref[v]) + atol[v]));
                }
                CHECK(worst < 1.0, "reused Jacobian: within one tolerance unit of CVODE's own (largest weighted difference " << worst << ")");
                const Real E0 = totalComp(y2_0, 3, ENG_INDEX) + y2_0[iee], E1 = totalComp(y2, 3, ENG_INDEX) + y2[iee];
                CHECK(close(E1, E0, 1.0e-9), "reused Jacobian: total energy conserved");
                CHECK(close(totalComp(y2, 3, D_INDEX), totalComp(y2_0, 3, D_INDEX), 1.0e-12) &&
                      close(totalComp(y2, 3, MX_INDEX), totalComp(y2_0, 3, MX_INDEX), 1.0e-9),
                      "reused Jacobian: mass and momentum conserved");
            }
            g_nu = 0.0; g_Cei = 0.0; g_Cen = 0.0;
            std::cout << "  [PASS] 15. CVODE linear algebra: fast LU and TULIP's Jacobian identical bit for bit to SUNDIALS / CVODE, "
                         "Jacobian reused in a neighbouring cell (within the tolerances, conservative) and refused outside the gate\n";
        }
    }
    amrex::Finalize();
    if (g_failed == 0) { std::cout << "ALL ELECTRON MODEL TESTS PASSED\n"; return 0; }
    std::cerr << g_failed << " CHECK(S) FAILED\n";
    return 1;
}
