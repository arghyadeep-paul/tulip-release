/**
 * @file test_trace_species.cpp
 * @brief Unit tests of trace species (user guide, chapter "Trace Species and Dual Energy"): the groups of a registry and the common state of
 *        a group (slaveTraceGroups).
 *
 *  1. makeTraceGroups: roots and sizes of the groups, no group without traces.
 *  2. slaveTraceGroups: all members of a group get the common velocity and temperature; momentum and energy of the group are
 *     conserved; species of other groups and species outside any group are untouched; a vacuum member and an inactive member stay
 *     out; a group of non-positive thermal energy is left as it is; nothing changes without traces.
 *  3. Dual energy (Bryan et al. 2014, Sect. 4.1.1): thermalEnergy picks the advanced e only where E - rho u^2 / 2 is below
 *     select * E (and never without the dual energy); selectDualEnergy never changes E; the positivity repair leaves a cold species
 *     whose e is positive; a group whose pressure comes from e keeps its total energy, and its members take one temperature
 *     through conservedToPrimitive.
 */
#include <AMReX.H>
#include <cmath>
#include <iostream>
#include "src/Core/Types.H"
#include "src/Core/Species.H"
#include "src/Core/TraceSpecies.H"
#include "src/Core/Floors.H"
#include "src/Core/MultifluidState.H"

using namespace Tulip;

static int g_fail = 0;
#define CHECK(cond, msg) do { if (!(cond)) { std::cout << "  [FAIL] " << msg << " (line " << __LINE__ << ")\n"; ++g_fail; } } while (0)
static bool close(Real a, Real b, Real tol) { return std::abs(a - b) <= tol * (std::abs(a) + std::abs(b) + 1.0e-300); }

int main(int argc, char *argv[]) {
    amrex::Initialize(argc, argv);
    {
        // species: 0 H (neutral), 1 H+ (ion, tp 2), 2 He (neutral), 3 He(2S) trace of 2, 4 He++ trace of 1 (tp 3), 5 vacuum member
        SpeciesRegistry reg;
        auto add = [&](const char *name, Real m, Real Z, Real tp, int parent) {
            Species s(0, name, m, Z, Z > 0.0, std::make_shared<IdealGasEOS>(5.0 / 3.0));
            s.thermal_particles = tp;
            s.trace_parent = parent;
            reg.addSpecies(s);
        };
        add("H", 1.0, 0.0, 1.0, -1);
        add("Hp", 1.0, 1.0, 2.0, -1);
        add("He", 4.0, 0.0, 1.0, -1);
        add("He3S", 4.0, 0.0, 1.0, 2);
        add("Hepp", 4.0, 2.0, 3.0, 1);
        add("Hevac", 4.0, 0.0, 1.0, 2);
        const int ns = 6;

        // ---------------------------------------------------------------- 1. groups
        {
            const TraceGroups tg = makeTraceGroups(reg);
            CHECK(tg.any == 1, "a registry with traces has any = 1");
            CHECK(tg.root[0] == 0 && tg.root[1] == 1 && tg.root[2] == 2 && tg.root[3] == 2 && tg.root[4] == 1 && tg.root[5] == 2,
                  "roots");
            CHECK(tg.size[0] == 1 && tg.size[1] == 2 && tg.size[2] == 3 && tg.size[3] == 0 && tg.size[4] == 0, "sizes");
            SpeciesRegistry plain;
            Species a(0, "a", 1.0, 0.0, false, std::make_shared<IdealGasEOS>(5.0 / 3.0));
            plain.addSpecies(a);
            plain.addSpecies(a);
            const TraceGroups t0 = makeTraceGroups(plain);
            CHECK(t0.any == 0 && t0.size[0] == 1 && t0.size[1] == 1, "no traces: any = 0, every species a group of one");
            std::cout << "  [PASS] 1. groups of a registry\n";
        }

        // ---------------------------------------------------------------- 2. common state
        {
            const TraceGroups tg = makeTraceGroups(reg);
            Real tp_m[6], gam[6];
            for (int s = 0; s < ns; ++s) {
                const Species &sp = reg.getSpecies(s);
                tp_m[s] = sp.thermal_particles / sp.mass;
                gam[s] = 5.0 / 3.0;
            }
            // a cell: H+ and its trace He++ with their own velocities and temperatures; He with its trace He(2S) (the vacuum member
            // has no mass); H alone
            Real u[6][NUM_FLUID_VARS];
            auto set = [&](int s, Real rho, Real vx, Real vy, Real vz, Real T) {
                u[s][DUAL_INDEX] = 0.0;
                u[s][D_INDEX] = rho;
                u[s][MX_INDEX] = rho * vx; u[s][MY_INDEX] = rho * vy; u[s][MZ_INDEX] = rho * vz;
                u[s][ENG_INDEX] = tp_m[s] * rho * T / (gam[s] - 1.0) + 0.5 * rho * (vx * vx + vy * vy + vz * vz);
            };
            set(0, 1.0, 0.3, -0.2, 0.1, 2.0);
            set(1, 2.0, 1.0, 0.5, -0.5, 3.0);
            set(2, 0.8, -2.0, 1.0, 0.0, 1.5);
            set(3, 1.0e-6, 7.0e3, -9.0e3, 1.0e3, 1.0e-4);   // the trace of He: a meaningless velocity and temperature
            set(4, 0.7, 40.0, -3.0, 2.0, 50.0);              // the trace of H+: its own velocity and temperature
            u[5][DUAL_INDEX] = 0.0; u[5][D_INDEX] = 0.0; u[5][MX_INDEX] = u[5][MY_INDEX] = u[5][MZ_INDEX] = 0.0; u[5][ENG_INDEX] = 0.0;
            int active[6] = {1, 1, 1, 1, 1, 1};
            Real u0[6][NUM_FLUID_VARS];
            for (int s = 0; s < ns; ++s) for (int n = 0; n < NUM_ODE_VARS; ++n) u0[s][n] = u[s][n];
            auto groupSum = [&](Real (*w)[NUM_FLUID_VARS], int root, int n) {
                Real a = 0.0;
                for (int s = 0; s < ns; ++s) if (tg.root[s] == root) a += w[s][n];
                return a;
            };
            slaveTraceGroups(ns, u, active, tp_m, gam, tg);
            for (int g : {1, 2}) {
                for (int n = 0; n < NUM_ODE_VARS; ++n) {
                    CHECK(close(groupSum(u, g, n), groupSum(u0, g, n), 1.0e-13), "group " << g << " component " << n << " conserved");
                }
            }
            // the common velocity and temperature
            for (int g : {1, 2}) {
                Real R = 0.0, M[3] = {0, 0, 0}, E = 0.0, C = 0.0;
                for (int s = 0; s < ns; ++s) {
                    if (tg.root[s] != g || !(u0[s][D_INDEX] > 0.0)) continue;
                    R += u0[s][D_INDEX]; M[0] += u0[s][MX_INDEX]; M[1] += u0[s][MY_INDEX]; M[2] += u0[s][MZ_INDEX];
                    E += u0[s][ENG_INDEX]; C += tp_m[s] * u0[s][D_INDEX] / (gam[s] - 1.0);
                }
                const Real T = (E - 0.5 * (M[0] * M[0] + M[1] * M[1] + M[2] * M[2]) / R) / C;
                for (int s = 0; s < ns; ++s) {
                    if (tg.root[s] != g || !(u0[s][D_INDEX] > 0.0)) continue;
                    const Real r = u[s][D_INDEX];
                    CHECK(r == u0[s][D_INDEX], "density untouched");
                    CHECK(close(u[s][MX_INDEX] / r, M[0] / R, 1.0e-13) && close(u[s][MY_INDEX] / r, M[1] / R, 1.0e-13) &&
                          close(u[s][MZ_INDEX] / r, M[2] / R, 1.0e-13), "common velocity of group " << g << ", member " << s);
                    const Real ke = 0.5 * (u[s][MX_INDEX] * u[s][MX_INDEX] + u[s][MY_INDEX] * u[s][MY_INDEX] +
                                           u[s][MZ_INDEX] * u[s][MZ_INDEX]) / r;
                    const Real Ts = (u[s][ENG_INDEX] - ke) * (gam[s] - 1.0) / (tp_m[s] * r);
                    CHECK(close(Ts, T, 1.0e-12), "common temperature of group " << g << ", member " << s);
                }
            }
            // untouched: H (a group of one) and the vacuum member
            bool same = true;
            for (int n = 0; n < NUM_ODE_VARS; ++n) same = same && u[0][n] == u0[0][n] && u[5][n] == u0[5][n];
            CHECK(same, "a species without traces and a vacuum member are untouched");
            std::cout << "  [PASS] 2a. members of a group: common velocity and temperature, group momentum and energy conserved\n";

            // inactive member (inside a body): left out of the group sums and untouched
            for (int s = 0; s < ns; ++s) for (int n = 0; n < NUM_ODE_VARS; ++n) u[s][n] = u0[s][n];
            active[4] = 0;
            slaveTraceGroups(ns, u, active, tp_m, gam, tg);
            bool st = true;
            for (int n = 0; n < NUM_ODE_VARS; ++n) st = st && u[4][n] == u0[4][n] && u[1][n] == u0[1][n];
            CHECK(st, "an inactive trace is not touched, and the group of its parent is a group of one");
            active[4] = 1;

            // a group of non-positive thermal energy is left as it is
            for (int s = 0; s < ns; ++s) for (int n = 0; n < NUM_ODE_VARS; ++n) u[s][n] = u0[s][n];
            // (both members at one velocity and without thermal energy; with different velocities the relative kinetic energy of
            // the members is thermal energy of the group, which the common state keeps)
            for (int s : {1, 4}) {
                u[s][MX_INDEX] = u[s][D_INDEX] * 1.0; u[s][MY_INDEX] = u[s][MZ_INDEX] = 0.0;
                u[s][ENG_INDEX] = 0.5 * u[s][D_INDEX];
            }
            Real before[NUM_ODE_VARS];
            for (int n = 0; n < NUM_ODE_VARS; ++n) before[n] = u[4][n];
            slaveTraceGroups(ns, u, active, tp_m, gam, tg);
            bool nochange = true;
            for (int n = 0; n < NUM_ODE_VARS; ++n) nochange = nochange && u[4][n] == before[n];
            CHECK(nochange, "no thermal energy: left as it is");

            // nothing without traces
            TraceGroups none;
            for (int s = 0; s < ns; ++s) { none.root[s] = s; none.size[s] = 1; }
            for (int s = 0; s < ns; ++s) for (int n = 0; n < NUM_ODE_VARS; ++n) u[s][n] = u0[s][n];
            slaveTraceGroups(ns, u, active, tp_m, gam, none);
            bool nothing = true;
            for (int s = 0; s < ns; ++s) for (int n = 0; n < NUM_ODE_VARS; ++n) nothing = nothing && u[s][n] == u0[s][n];
            CHECK(nothing, "without traces the state is unchanged, bit for bit");
            std::cout << "  [PASS] 2b. inactive members, groups without thermal energy, no traces\n";
        }

        // ---------------------------------------------------------------- 3. dual energy
        {
            const Real sel = 1.0e-3, syn = 0.1;
            // thermalEnergy
            CHECK(thermalEnergy(1.0, 0.9995, 0.2, -1.0) == 1.0 - 0.9995, "dual off: E - ke");
            CHECK(thermalEnergy(1.0, 0.9995, 0.2, sel) == 0.2, "E - ke < select E: e");
            CHECK(thermalEnergy(1.0, 0.9, 0.2, sel) == 1.0 - 0.9, "E - ke >= select E: E - ke");
            CHECK(thermalEnergy(1.0, 1.1, 0.0, sel) == 1.0 - 1.1, "no positive e: E - ke (the repair acts)");
            // selectDualEnergy: E unchanged, e synchronized where E - ke >= sync E
            Real w[2][NUM_FLUID_VARS] = {{1.0, 10.0, 0.0, 0.0, 50.0 + 1.0e-3, 7.0e-3}, {1.0, 1.0, 0.0, 0.0, 1.0, 0.1}};
            const int act2[2] = {1, 1};
            selectDualEnergy(2, w, act2, syn);
            CHECK(w[0][ENG_INDEX] == 50.0 + 1.0e-3 && w[0][DUAL_INDEX] == 7.0e-3, "cold hypersonic: E and e unchanged");
            CHECK(w[1][ENG_INDEX] == 1.0 && w[1][DUAL_INDEX] == 0.5, "warm: E unchanged, e := E - ke");
            // repair: a cold species with E - ke < 0 but e > 0 is not repaired with the dual energy, is without it
            const Real tp1[2] = {1.0, 1.0}, g1[2] = {5.0 / 3.0, 5.0 / 3.0};
            int out[2];
            Real v[2][NUM_FLUID_VARS] = {{1.0, 10.0, 0.0, 0.0, 50.0 - 1.0e-6, 7.0e-3}, {1.0, 0.0, 0.0, 0.0, 1.5, 1.5}};
            Real v2[2][NUM_FLUID_VARS];
            for (int a = 0; a < 2; ++a) for (int n = 0; n < NUM_FLUID_VARS; ++n) v2[a][n] = v[a][n];
            repairCellSpecies(2, v, act2, tp1, g1, out, sel);
            CHECK(out[0] == kRepairNone && v[0][ENG_INDEX] == 50.0 - 1.0e-6, "dual: e > 0, no repair, E unchanged");
            repairCellSpecies(2, v2, act2, tp1, g1, out);
            CHECK(out[0] == kRepairPressureGas, "without the dual energy the same state is repaired");

            // a group in the select regime: total energy kept, one temperature, every member selects e
            const TraceGroups tg = makeTraceGroups(reg);
            Real tp_m[ns], gam[ns];
            for (int a = 0; a < ns; ++a) { tp_m[a] = reg.getSpecies(a).thermal_particles / reg.getSpecies(a).mass; gam[a] = 5.0 / 3.0; }
            int active[ns];
            for (int a = 0; a < ns; ++a) active[a] = 1;
            Real u[ns][NUM_FLUID_VARS] = {};
            const Real rho[ns] = {1.0, 0.5, 2.0, 1.0e-3, 1.0e-4, 0.0}, vx[ns] = {3.0, 30.0, 30.0, 29.0, 31.0, 0.0};
            for (int a = 0; a < ns; ++a) {
                u[a][D_INDEX] = rho[a];
                u[a][MX_INDEX] = rho[a] * vx[a];
                const Real ke = 0.5 * rho[a] * vx[a] * vx[a];
                u[a][DUAL_INDEX] = 1.0e-4 * rho[a];
                u[a][ENG_INDEX] = ke + ((a == 1 || a == 4) ? 2.0e-5 : -3.0e-4) * rho[a];   // round-off thermal energies, some negative
            }
            Real E1 = 0.0, E2 = 0.0, M1 = 0.0;
            for (int a = 0; a < ns; ++a) if (tg.root[a] != a || tg.size[a] > 1) { if (tg.root[a] == 1) E1 += u[a][ENG_INDEX]; if (tg.root[a] == 2) { E2 += u[a][ENG_INDEX]; M1 += u[a][MX_INDEX]; } }
            slaveTraceGroups(ns, u, active, tp_m, gam, tg, true, sel, syn);
            Real E1b = 0.0, E2b = 0.0, M1b = 0.0;
            for (int a = 0; a < ns; ++a) { if (tg.root[a] == 1) E1b += u[a][ENG_INDEX]; if (tg.root[a] == 2) { E2b += u[a][ENG_INDEX]; M1b += u[a][MX_INDEX]; } }
            CHECK(close(E1, E1b, 1.0e-15) && close(E2, E2b, 1.0e-15), "select regime: total energy of each group kept");
            CHECK(close(M1, M1b, 1.0e-15), "select regime: momentum of the group kept");
            Real T[ns];
            for (int a = 0; a < 5; ++a) {
                SpeciesConservedState c{u[a][D_INDEX], u[a][MX_INDEX], u[a][MY_INDEX], u[a][MZ_INDEX], u[a][ENG_INDEX]};
                c.eint = u[a][DUAL_INDEX];
                c.dual_select = sel;
                const SpeciesPrimitiveState pr = MultifluidState::conservedToPrimitive(c, IdealGasEOS(gam[a]));
                T[a] = pr.pressure / (tp_m[a] * rho[a]);
                const Real ke = 0.5 * u[a][MX_INDEX] * u[a][MX_INDEX] / rho[a];
                if (tg.size[tg.root[a]] > 1)
                    CHECK(thermalEnergy(u[a][ENG_INDEX], ke, u[a][DUAL_INDEX], sel) == u[a][DUAL_INDEX], "member selects its e");
            }
            CHECK(close(T[1], T[4], 1.0e-13), "H+ group: one temperature");
            CHECK(close(T[2], T[3], 1.0e-13), "He group: one temperature");
            CHECK(T[1] > 0.0 && T[2] > 0.0, "positive temperatures from e");
            std::cout << "  [PASS] 3. dual energy: selection, conservation, groups\n";
        }

        // ---------------------------------------------------------------- 4. traces of the cell (slaveCellTraces)
        {
            const TraceGroups tg = makeTraceGroups(reg);
            Real tp_m[ns], gam[ns];
            for (int a = 0; a < ns; ++a) { tp_m[a] = reg.getSpecies(a).thermal_particles / reg.getSpecies(a).mass; gam[a] = 5.0 / 3.0; }
            int active[ns] = {1, 1, 1, 1, 1, 1};
            // H and He abundant (different velocities and temperatures), the H+ group (H+, He++) at 1e-9 of the mass with a wild
            // velocity and temperature, the He group (He, He3S) unified; Hevac empty
            const Real rho[ns] = {0.75, 1.0e-9, 0.25, 1.0e-12, 1.0e-15, 0.0};
            const Real vx[ns] = {0.1, 300.0, -0.2, -0.2, 300.0, 0.0}, vy[ns] = {0.0, -50.0, 0.05, 0.05, -50.0, 0.0};
            const Real T0[ns] = {0.12, 5.0, 0.15, 0.15, 5.0, 0.0};
            Real u[ns][NUM_FLUID_VARS];
            for (int a = 0; a < ns; ++a) {
                const Real e = tp_m[a] * rho[a] * T0[a] / (gam[a] - 1.0);
                u[a][D_INDEX] = rho[a]; u[a][MX_INDEX] = rho[a] * vx[a]; u[a][MY_INDEX] = rho[a] * vy[a]; u[a][MZ_INDEX] = 0.0;
                u[a][ENG_INDEX] = e + 0.5 * rho[a] * (vx[a] * vx[a] + vy[a] * vy[a]);
                u[a][DUAL_INDEX] = e;
            }
            Real m0 = 0.0, px0 = 0.0, py0 = 0.0, E0 = 0.0;
            for (int a = 0; a < ns; ++a) { m0 += u[a][D_INDEX]; px0 += u[a][MX_INDEX]; py0 += u[a][MY_INDEX]; E0 += u[a][ENG_INDEX]; }
            CHECK(slaveCellTraces(ns, u, active, tp_m, gam, tg, 0.0, true) == 0, "frac 0: off");
            CHECK(slaveCellTraces(ns, u, active, tp_m, gam, tg, 1.0e-4, true) == 1, "the H+ group is a trace of the cell");
            Real m1 = 0.0, px1 = 0.0, py1 = 0.0, E1 = 0.0;
            for (int a = 0; a < ns; ++a) { m1 += u[a][D_INDEX]; px1 += u[a][MX_INDEX]; py1 += u[a][MY_INDEX]; E1 += u[a][ENG_INDEX]; }
            CHECK(m1 == m0, "mass unchanged");
            CHECK(close(px0, px1, 1.0e-14) && close(py0, py1, 1.0e-14), "momentum conserved");
            CHECK(close(E0, E1, 1.0e-14), "total energy conserved");
            const Real ux = px0 / m0, uy = py0 / m0;
            // the rest before (heat-capacity mean) and after the call: the trace (1e-9 of the mass) ends at the temperature of
            // the rest after the mixing, which is that of the rest before within the trace's share of the heat (true-trace limit)
            const Real TR = (tp_m[0] * 0.75 * 0.12 + tp_m[2] * 0.25 * 0.15 + tp_m[3] * 1.0e-12 * 0.15) /
                            (tp_m[0] * 0.75 + tp_m[2] * 0.25 + tp_m[3] * 1.0e-12);
            Real eR1 = 0.0, CR1 = 0.0;
            for (int a : {0, 2, 3}) {
                const Real ke = 0.5 * (u[a][MX_INDEX] * u[a][MX_INDEX] + u[a][MY_INDEX] * u[a][MY_INDEX]) / u[a][D_INDEX];
                eR1 += u[a][ENG_INDEX] - ke;
                CR1 += tp_m[a] * u[a][D_INDEX] / (gam[a] - 1.0);
            }
            const Real TR1 = eR1 / CR1;
            CHECK(close(TR1, TR, 1.0e-3), "true trace: the rest keeps its temperature (within the trace's share)");
            for (int a : {1, 4}) {
                CHECK(close(u[a][MX_INDEX] / u[a][D_INDEX], ux, 1.0e-12) && close(u[a][MY_INDEX] / u[a][D_INDEX], uy, 1.0e-12),
                      "trace takes the velocity of the cell");
                const Real ke = 0.5 * (u[a][MX_INDEX] * u[a][MX_INDEX] + u[a][MY_INDEX] * u[a][MY_INDEX]) / u[a][D_INDEX];
                const Real Ta = (u[a][ENG_INDEX] - ke) * (gam[a] - 1.0) / (tp_m[a] * u[a][D_INDEX]);
                CHECK(close(Ta, TR1, 1.0e-12), "trace takes the temperature of the rest (one temperature after the mixing)");
                CHECK(close(u[a][DUAL_INDEX], u[a][ENG_INDEX] - ke, 1.0e-12), "trace: internal energy consistent");
            }
            CHECK(close(u[0][MX_INDEX] / u[0][D_INDEX] - u[2][MX_INDEX] / u[2][D_INDEX], 0.3, 1.0e-9), "rest keeps its relative velocity");
            CHECK(slaveCellTraces(ns, u, active, tp_m, gam, tg, 1.0e-12, true) == 0, "no group below the fraction");
            CHECK(slaveCellTraces(ns, u, active, tp_m, gam, tg, 1.0, true) == 0, "every group a trace: nothing to follow");
            std::cout << "  [PASS] 4. traces of the cell: conservation, velocity and temperature of the gas\n";
        }

        // ---------------------------------------------------------------- 5. traces of the cell follow their charge class
        {
            // 0 H, 1 H+ (abundant ions), 2 He, 3 He+ (minor ion, 1e-9), 4 O (minor neutral, 1e-10); no static traces
            SpeciesRegistry r2;
            auto add2 = [&](const char *name, Real m, Real Z, Real tp) {
                Species sp(0, name, m, Z, Z > 0.0, std::make_shared<IdealGasEOS>(5.0 / 3.0));
                sp.thermal_particles = tp;
                r2.addSpecies(sp);
            };
            add2("H", 1.0, 0.0, 1.0); add2("Hp", 1.0, 1.0, 2.0); add2("He", 4.0, 0.0, 1.0); add2("Hep", 4.0, 1.0, 2.0); add2("O", 16.0, 0.0, 1.0);
            const int n2 = 5;
            const TraceGroups tg2 = makeTraceGroups(r2);
            CHECK(tg2.charged[1] == 1 && tg2.charged[3] == 1 && tg2.charged[0] == 0 && tg2.charged[4] == 0, "charge classes");
            Real tp2[n2], g2[n2];
            for (int a = 0; a < n2; ++a) { tp2[a] = r2.getSpecies(a).thermal_particles / r2.getSpecies(a).mass; g2[a] = 5.0 / 3.0; }
            int act2[n2] = {1, 1, 1, 1, 1};
            auto fill = [&](Real (*v)[NUM_FLUID_VARS], const Real *rr, const Real *vx2, const Real *T2) {
                for (int a = 0; a < n2; ++a) {
                    const Real e = tp2[a] * rr[a] * T2[a] / (g2[a] - 1.0);
                    v[a][D_INDEX] = rr[a]; v[a][MX_INDEX] = rr[a] * vx2[a]; v[a][MY_INDEX] = 0.0; v[a][MZ_INDEX] = 0.0;
                    v[a][ENG_INDEX] = e + 0.5 * rr[a] * vx2[a] * vx2[a];
                    v[a][DUAL_INDEX] = e;
                }
            };
            const Real rr[n2] = {0.4, 0.3, 0.3, 1.0e-9, 1.0e-10};
            const Real vx2[n2] = {0.1, 0.5, -0.1, 40.0, -30.0};     // ions and neutrals move differently (a field)
            const Real T2[n2] = {0.1, 0.4, 0.12, 9.0, 0.001};       // and have different temperatures
            Real v[n2][NUM_FLUID_VARS];
            fill(v, rr, vx2, T2);
            int code[n2];
            CHECK(cellTracePartners(n2, rr, nullptr, tg2, 1.0e-4, code) == 2, "two traces of the cell");
            CHECK(code[3] == kCellTraceCharged && code[4] == kCellTraceNeutral && code[0] == kCellTraceNone && code[1] == kCellTraceNone,
                  "the minor ion follows the ions, the minor neutral the neutrals");
            Real m0 = 0.0, p0 = 0.0, E0 = 0.0;
            for (int a = 0; a < n2; ++a) { m0 += v[a][D_INDEX]; p0 += v[a][MX_INDEX]; E0 += v[a][ENG_INDEX]; }
            const Real u_ion = (v[1][MX_INDEX] + v[3][MX_INDEX]) / (rr[1] + rr[3]);
            const Real u_neu = (v[0][MX_INDEX] + v[2][MX_INDEX] + v[4][MX_INDEX]) / (rr[0] + rr[2] + rr[4]);
            CHECK(slaveCellTraces(n2, v, act2, tp2, g2, tg2, 1.0e-4, true) == 1, "cell changed");
            Real m1 = 0.0, p1 = 0.0, E1 = 0.0;
            for (int a = 0; a < n2; ++a) { m1 += v[a][D_INDEX]; p1 += v[a][MX_INDEX]; E1 += v[a][ENG_INDEX]; }
            CHECK(m1 == m0 && close(p0, p1, 1.0e-14) && close(E0, E1, 1.0e-14), "mass, momentum, energy conserved");
            auto temp = [&](int a) {
                const Real ke = 0.5 * v[a][MX_INDEX] * v[a][MX_INDEX] / v[a][D_INDEX];
                return (v[a][ENG_INDEX] - ke) * (g2[a] - 1.0) / (tp2[a] * v[a][D_INDEX]);
            };
            CHECK(close(v[3][MX_INDEX] / v[3][D_INDEX], u_ion, 1.0e-12), "He+ takes the velocity of the ions");
            CHECK(close(v[4][MX_INDEX] / v[4][D_INDEX], u_neu, 1.0e-12), "O takes the velocity of the neutrals");
            CHECK(close(temp(3), temp(1), 1.0e-12) && close(temp(3), 0.4, 1.0e-5), "He+ takes the temperature of the ions");
            const Real Tn = (tp2[0] * 0.4 * 0.1 + tp2[2] * 0.3 * 0.12) / (tp2[0] * 0.4 + tp2[2] * 0.3);
            const Real Tn1 = (tp2[0] * 0.4 * temp(0) + tp2[2] * 0.3 * temp(2)) / (tp2[0] * 0.4 + tp2[2] * 0.3);
            CHECK(close(temp(4), Tn1, 1.0e-12) && close(temp(4), Tn, 1.0e-5), "O takes the temperature of the neutrals");
            CHECK(close(temp(0) / temp(2), 0.1 / 0.12, 1.0e-12), "the members of the rest keep their temperature ratio");
            CHECK(close(v[1][MX_INDEX] / v[1][D_INDEX], 0.5, 1.0e-6) && close(v[0][MX_INDEX] / v[0][D_INDEX] - v[2][MX_INDEX] / v[2][D_INDEX], 0.2, 1.0e-9),
                  "ions and neutrals keep their own motion");
            // fallback: every ion minor (the shadowed atmosphere): the ions follow the whole gas
            const Real rr2[n2] = {0.7, 1.0e-12, 0.3, 1.0e-9, 1.0e-10};
            fill(v, rr2, vx2, T2);
            CHECK(cellTracePartners(n2, rr2, nullptr, tg2, 1.0e-4, code) == 3 && code[1] == kCellTraceWhole && code[3] == kCellTraceWhole &&
                  code[4] == kCellTraceNeutral, "no abundant ion: the ions follow the whole gas");
            Real P = 0.0, M = 0.0;
            for (int a = 0; a < n2; ++a) { P += v[a][MX_INDEX]; M += v[a][D_INDEX]; }
            CHECK(slaveCellTraces(n2, v, act2, tp2, g2, tg2, 1.0e-4, true) == 1, "cell changed (fallback)");
            CHECK(close(v[3][MX_INDEX] / v[3][D_INDEX], v[1][MX_INDEX] / v[1][D_INDEX], 1.0e-12), "the minor ions share one velocity");
            Real P1 = 0.0;
            for (int a = 0; a < n2; ++a) P1 += v[a][MX_INDEX];
            CHECK(close(P, P1, 1.0e-14), "momentum conserved (fallback)");
            std::cout << "  [PASS] 5. traces of the cell follow their charge class (whole gas where the class has no abundant member)\n";

            // a trace with more heat capacity than its rest (hydrogen-helium planet in a stellar wind: H at 5e-5 of the cell, a trace, following
            // the minor He at 1.2e-4, the only neutral above the fraction, in a wind of ions; He hot): trace and rest mix to one
            // temperature between the two, nothing goes negative, energy is conserved, a second call changes nothing
            const Real rr3[n2] = {5.0e-5, 0.77, 1.2e-4, 0.23, 0.0};
            const Real vx3[n2] = {10.9, 10.9, 10.87, 10.9, 0.0};
            const Real T3[n2] = {20.0, 20.0, 2860.0, 20.0, 0.0};
            fill(v, rr3, vx3, T3);
            int act3[n2] = {1, 1, 1, 1, 0};
            CHECK(cellTracePartners(n2, rr3, act3, tg2, 1.0e-4, code) == 1 && code[0] == kCellTraceNeutral, "H follows the neutrals (He)");
            Real E3 = 0.0, P3 = 0.0;
            for (int a = 0; a < 4; ++a) { E3 += v[a][ENG_INDEX]; P3 += v[a][MX_INDEX]; }
            CHECK(slaveCellTraces(n2, v, act3, tp2, g2, tg2, 1.0e-4, true) == 1, "cell changed (heavy trace)");
            Real E4 = 0.0, P4 = 0.0;
            for (int a = 0; a < 4; ++a) { E4 += v[a][ENG_INDEX]; P4 += v[a][MX_INDEX]; }
            CHECK(close(E3, E4, 1.0e-14) && close(P3, P4, 1.0e-14), "energy and momentum conserved (heavy trace)");
            const Real Cmix = tp2[0] * 5.0e-5 * 20.0 + tp2[2] * 1.2e-4 * 2860.0;
            CHECK(temp(0) > 20.0 && temp(0) < 2860.0 && close(temp(0), temp(2), 1.0e-12) &&
                  close(temp(0), Cmix / (tp2[0] * 5.0e-5 + tp2[2] * 1.2e-4), 1.0e-4), "one temperature between the two (heavy trace)");
            Real w3[n2][NUM_FLUID_VARS];
            for (int a = 0; a < n2; ++a) for (int c = 0; c < NUM_FLUID_VARS; ++c) w3[a][c] = v[a][c];
            slaveCellTraces(n2, v, act3, tp2, g2, tg2, 1.0e-4, true);
            bool same = true;
            for (int a = 0; a < 4; ++a) for (int c = 0; c < NUM_FLUID_VARS; ++c) same = same && close(v[a][c], w3[a][c], 1.0e-13);
            CHECK(same, "a second call changes nothing (no growth)");
            std::cout << "  [PASS] 6. a trace with more heat capacity than its rest: thermal mixing, no growth\n";
        }
    }
    amrex::Finalize();
    if (g_fail) { std::cout << g_fail << " check(s) FAILED\n"; return 1; }
    std::cout << "all checks PASS\n";
    return 0;
}
