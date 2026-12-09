/**
 * @file test_split_formulation.cpp
 * @brief Unit tests of the split multi-fluid formulation (default HLL build).
 *
 * Invariants tested:
 *   1. Decomposition identity: species hydrodynamic HLL flux + Maxwell/Poynting HLL flux of the
 *      bulk plasma equals the classical single-fluid GLM-MHD HLL flux (HLLSolver), for one ion.
 *   2. Same identity with a static background field B0 against HLLSolverBackgroundField.
 *   3. Charge-fraction partition of the Maxwell stress conserves momentum: sum_s f_s = 1.
 *   4. Gyro coupling (backward Euler): momentum conservation, kinetic-energy dissipation,
 *      no effect for a single species or along B, ideal limit = mass-weighted mean velocity,
 *      closed-form solution satisfies the implicit equation.
 *   5. Directional symmetry of the bulk plasma solver (X <-> Y <-> Z permutations).
 */

#include <AMReX.H>
#include <AMReX_Print.H>

#include "src/Core/Types.H"
#include "src/Core/Species.H"
#include "src/Physics/EOS/IdealGasEOS.H"
#include "src/Numerics/RiemannSolver.H"
#include "tests/reference/HLLSolver.H"
#include "tests/reference/HLLSolverBackgroundField.H"
#include "src/Numerics/PlasmaRiemann.H"
#include "src/Numerics/GyroCoupling.H"

#include <cmath>
#include <iostream>

using namespace Tulip;

static int g_failed = 0;
static int g_passed = 0;

#define CHECK(cond, msg)                                                                  \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            std::cerr << "  [FAIL] " << msg << " (line " << __LINE__ << ")\n";            \
            ++g_failed;                                                                    \
            return;                                                                        \
        }                                                                                  \
    } while (0)

static Real g_max_dev = 0.0;   // largest relative deviation seen by close() (Test 1/2: the flux identity)

static bool close(Real a, Real b, Real tol = 1.0e-12) {
    const Real dev = std::abs(a - b) / std::max(Real(1.0), std::max(std::abs(a), std::abs(b)));
    g_max_dev = std::max(g_max_dev, dev);
    return dev <= tol;
}

struct Case {
    SpeciesPrimitiveState L, R;
    MagneticState mL, mR;
};

static Case makeCase(int variant) {
    Case c;
    if (variant == 0) {          // Brio-Wu like
        c.L = {1.0, 0.1, 0.2, 0.0, 1.0};  c.R = {0.125, -0.1, 0.0, 0.05, 0.1};
        c.mL = {0.75, 1.0, 0.0, 0.01};    c.mR = {0.75, -1.0, 0.1, -0.02};
    } else if (variant == 1) {   // supersonic to the right
        c.L = {1.0, 6.0, 0.0, 0.0, 0.5};  c.R = {0.8, 6.5, 0.1, 0.0, 0.4};
        c.mL = {0.3, 0.4, 0.2, 0.0};      c.mR = {0.3, 0.5, 0.1, 0.0};
    } else {                     // oblique, strong field
        c.L = {2.0, -0.3, 0.7, -0.2, 0.2}; c.R = {1.0, 0.4, -0.5, 0.3, 0.9};
        c.mL = {2.0, -1.5, 3.0, 0.1};      c.mR = {1.8, 2.5, -1.0, -0.2};
    }
    return c;
}

static Direction dirOf(int d) { return static_cast<Direction>(d); }

/// Rotates the components of a state so that the problem along X becomes the problem along `d`.
static void permuteVec(Real vx, Real vy, Real vz, int d, Real& ox, Real& oy, Real& oz) {
    if (d == 0) { ox = vx; oy = vy; oz = vz; }
    else if (d == 1) { oy = vx; oz = vy; ox = vz; }
    else { oz = vx; ox = vy; oy = vz; }
}

// 1 & 2: decomposition identity (with and without B0)
void test_decomposition_identity() {
    std::cout << "[Test 1/2] Species + bulk plasma fluxes == single-fluid HLL flux (B0 = 0 and B0 != 0)... ";
    g_max_dev = 0.0;
    const Real gamma = 5.0 / 3.0;
    const Real ch = 1.7;
    Species sp(0, "ion", 1.0, 1.0, true, std::make_shared<IdealGasEOS>(gamma));
    HLLSolver hll;
    HLLSolverBackgroundField hll_bg;
    for (int variant = 0; variant < 3; ++variant) {
        for (int d = 0; d < 3; ++d) {
            Case c = makeCase(variant);
            SpeciesPrimitiveState L = c.L, R = c.R;
            MagneticState mL = c.mL, mR = c.mR;
            permuteVec(c.L.vx, c.L.vy, c.L.vz, d, L.vx, L.vy, L.vz);
            permuteVec(c.R.vx, c.R.vy, c.R.vz, d, R.vx, R.vy, R.vz);
            permuteVec(c.mL.Bx, c.mL.By, c.mL.Bz, d, mL.Bx, mL.By, mL.Bz);
            permuteVec(c.mR.Bx, c.mR.By, c.mR.Bz, d, mR.Bx, mR.By, mR.Bz);

            for (int with_b0 = 0; with_b0 < 2; ++with_b0) {
                Vector3 B0{0.0, 0.0, 0.0};
                if (with_b0) {
                    Real bx = 0.6, by = -1.1, bz = 0.4;
                    permuteVec(bx, by, bz, d, B0.x, B0.y, B0.z);
                }
                MHDFlux ref = with_b0
                    ? hll_bg.solveMHDFluxWithB0(gamma, true, L, R, mL, mR, dirOf(d), ch, 1.0, 1.0, nullptr, B0)
                    : hll.solveMHDFlux(gamma, true, L, R, mL, mR, dirOf(d), ch, 1.0, 1.0);

                PlasmaFaceResult r = PlasmaRiemann::solve(L, R, gamma, gamma, mL, mR, dirOf(d), ch, B0);
                SpeciesFlux sf = PlasmaRiemann::speciesFlux(gamma, true, L, R, dirOf(d), r.cf_L, r.cf_R);

                const int n = d;
                Real mom[3] = {sf.mom_x_flux + r.maxwell[0], sf.mom_y_flux + r.maxwell[1], sf.mom_z_flux + r.maxwell[2]};
                CHECK(close(sf.mass_flux, ref.species.mass_flux), "mass flux, variant " << variant << " dir " << d);
                CHECK(close(mom[0], ref.species.mom_x_flux), "x-momentum flux, variant " << variant << " dir " << d << " B0 " << with_b0);
                CHECK(close(mom[1], ref.species.mom_y_flux), "y-momentum flux, variant " << variant << " dir " << d);
                CHECK(close(mom[2], ref.species.mom_z_flux), "z-momentum flux, variant " << variant << " dir " << d);
                CHECK(close(sf.energy_flux + r.poynting, ref.species.energy_flux), "energy flux, variant " << variant << " dir " << d << " B0 " << with_b0);
                CHECK(close(r.flux_B[0], ref.magnetic.Bx_flux), "Bx flux, variant " << variant << " dir " << d);
                CHECK(close(r.flux_B[1], ref.magnetic.By_flux), "By flux, variant " << variant << " dir " << d);
                CHECK(close(r.flux_B[2], ref.magnetic.Bz_flux), "Bz flux, variant " << variant << " dir " << d);
                CHECK(close(r.flux_B[3], ref.magnetic.psi_flux), "psi flux, variant " << variant << " dir " << d);
                (void)n;
            }
        }
    }
    std::cout << "PASS (largest relative deviation " << g_max_dev << ")\n";
    ++g_passed;
}

// 3: charge fractions partition the Maxwell stress force without creating momentum
void test_charge_fraction_partition() {
    std::cout << "[Test 3] Charge-fraction partition: sum_s f_s = 1 and common acceleration across species... ";
    const Real qm[3] = {1.0, 0.25, 1.0 / 6.0};   // H+, He+, C+ ... (Z/m)
    const Real rho[3] = {1.0, 0.4, 0.05};
    Real qtot = 0.0;
    for (int s = 0; s < 3; ++s) qtot += qm[s] * rho[s];
    Real sum_f = 0.0, accel0 = 0.0;
    const Real F = -2.5; // Lorentz force density J x B along one axis
    for (int s = 0; s < 3; ++s) {
        const Real f = qm[s] * rho[s] / qtot;
        sum_f += f;
        const Real a = f * F / rho[s];            // acceleration of species s from f_s (J x B)
        if (s == 0) accel0 = a / qm[0];
        CHECK(close(a / qm[s], accel0), "acceleration per unit q/m identical for all species");
    }
    CHECK(close(sum_f, 1.0), "sum f_s = 1");
    std::cout << "PASS\n";
    ++g_passed;
}

// 4: gyro coupling
static void gyroStep(int n, const Real* rho, const Real* qm, Real (*u)[3], const Real* B, Real kdt, bool inf, Real (*un)[3]) {
    gyroBackwardEuler(n, rho, qm, u, B, kdt, inf, un);
}

void test_gyro_properties() {
    std::cout << "[Test 4] Gyro coupling: momentum, energy, limits, implicit equation... ";
    const Real rho[3] = {1.0, 0.5, 0.2};
    const Real qm[3] = {1.0, 0.25, 0.5};
    Real u[3][3] = {{1.0, 0.2, -0.3}, {-0.5, 0.3, 0.8}, {0.1, -0.9, 0.4}};
    const Real B[3] = {0.4, -1.3, 0.7};
    Real un[3][3];

    // (a) finite kappa dt: momentum conserved, parallel velocities unchanged, KE does not increase
    for (Real kdt : {0.01, 1.0, 100.0, 1.0e6}) {
        gyroStep(3, rho, qm, u, B, kdt, false, un);
        Real p0[3] = {0, 0, 0}, p1[3] = {0, 0, 0}, ke0 = 0, ke1 = 0;
        const Real Bm = std::sqrt(B[0] * B[0] + B[1] * B[1] + B[2] * B[2]);
        for (int s = 0; s < 3; ++s) {
            Real par0 = 0, par1 = 0;
            for (int c = 0; c < 3; ++c) {
                p0[c] += rho[s] * u[s][c];
                p1[c] += rho[s] * un[s][c];
                par0 += u[s][c] * B[c] / Bm;
                par1 += un[s][c] * B[c] / Bm;
            }
            ke0 += 0.5 * rho[s] * (u[s][0] * u[s][0] + u[s][1] * u[s][1] + u[s][2] * u[s][2]);
            ke1 += 0.5 * rho[s] * (un[s][0] * un[s][0] + un[s][1] * un[s][1] + un[s][2] * un[s][2]);
            CHECK(close(par0, par1, 1e-12), "parallel velocity unchanged, kdt " << kdt);
        }
        for (int c = 0; c < 3; ++c) CHECK(close(p0[c], p1[c], 1e-12), "momentum conserved, kdt " << kdt);
        CHECK(ke1 <= ke0 * (1.0 + 1e-13), "kinetic energy must not increase, kdt " << kdt);
    }

    // (b) the closed-form solution satisfies the implicit equation u' = u + dt*kappa*q (u' - u+') x B
    {
        const Real kdt = 2.3;
        gyroStep(3, rho, qm, u, B, kdt, false, un);
        Real qrho = 0.0;
        Real up[3] = {0, 0, 0};
        for (int s = 0; s < 3; ++s) qrho += qm[s] * rho[s];
        for (int s = 0; s < 3; ++s) for (int c = 0; c < 3; ++c) up[c] += qm[s] * rho[s] / qrho * un[s][c];
        for (int s = 0; s < 3; ++s) {
            const Real w[3] = {un[s][0] - up[0], un[s][1] - up[1], un[s][2] - up[2]};
            const Real cr[3] = {w[1] * B[2] - w[2] * B[1], w[2] * B[0] - w[0] * B[2], w[0] * B[1] - w[1] * B[0]};
            for (int c = 0; c < 3; ++c) {
                CHECK(close(un[s][c], u[s][c] + kdt * qm[s] * cr[c], 1e-11), "implicit equation residual, species " << s);
            }
        }
    }

    // (c) ideal limit: all perpendicular velocities -> mass-weighted mean, kdt -> infinity
    {
        gyroStep(3, rho, qm, u, B, 0.0, true, un);
        const Real Bm = std::sqrt(B[0] * B[0] + B[1] * B[1] + B[2] * B[2]);
        Real bh[3] = {B[0] / Bm, B[1] / Bm, B[2] / Bm};
        Real rho_sum = 0.0, mean[3] = {0, 0, 0};
        for (int s = 0; s < 3; ++s) { rho_sum += rho[s]; for (int c = 0; c < 3; ++c) mean[c] += rho[s] * u[s][c]; }
        for (int c = 0; c < 3; ++c) mean[c] /= rho_sum;
        Real mperp[3];
        Real mpar = mean[0] * bh[0] + mean[1] * bh[1] + mean[2] * bh[2];
        for (int c = 0; c < 3; ++c) mperp[c] = mean[c] - mpar * bh[c];
        for (int s = 0; s < 3; ++s) {
            Real perp[3];
            Real par = un[s][0] * bh[0] + un[s][1] * bh[1] + un[s][2] * bh[2];
            for (int c = 0; c < 3; ++c) perp[c] = un[s][c] - par * bh[c];
            for (int c = 0; c < 3; ++c) CHECK(close(perp[c], mperp[c], 1e-12), "perp velocity equals mass-weighted mean");
        }
        // very large finite kdt approaches the same limit
        Real un2[3][3];
        gyroStep(3, rho, qm, u, B, 1.0e9, false, un2);
        for (int s = 0; s < 3; ++s) for (int c = 0; c < 3; ++c) CHECK(close(un[s][c], un2[s][c], 1e-6), "finite kdt -> ideal limit");
    }

    // (d) no relative motion -> unchanged; zero field -> unchanged; one species -> unchanged
    {
        Real same[3][3] = {{0.3, -0.2, 0.9}, {0.3, -0.2, 0.9}, {0.3, -0.2, 0.9}};
        gyroStep(3, rho, qm, same, B, 5.0, false, un);
        for (int s = 0; s < 3; ++s) for (int c = 0; c < 3; ++c) CHECK(close(un[s][c], same[s][c], 1e-13), "common velocity is a fixed point");
        const Real B0z[3] = {0, 0, 0};
        gyroStep(3, rho, qm, u, B0z, 5.0, false, un);
        for (int s = 0; s < 3; ++s) for (int c = 0; c < 3; ++c) CHECK(un[s][c] == u[s][c], "B = 0 leaves velocities unchanged");
        gyroStep(1, rho, qm, u, B, 5.0, false, un);
        for (int c = 0; c < 3; ++c) CHECK(un[0][c] == u[0][c], "single species unchanged");
    }
    std::cout << "PASS\n";
    ++g_passed;
}

// 5: directional symmetry of the bulk plasma solver
void test_directional_symmetry() {
    std::cout << "[Test 5] Bulk plasma solver X<->Y<->Z permutation invariance... ";
    const Real gamma = 5.0 / 3.0, ch = 1.3;
    Case c = makeCase(2);
    PlasmaFaceResult ref;
    for (int d = 0; d < 3; ++d) {
        SpeciesPrimitiveState L = c.L, R = c.R;
        MagneticState mL = c.mL, mR = c.mR;
        permuteVec(c.L.vx, c.L.vy, c.L.vz, d, L.vx, L.vy, L.vz);
        permuteVec(c.R.vx, c.R.vy, c.R.vz, d, R.vx, R.vy, R.vz);
        permuteVec(c.mL.Bx, c.mL.By, c.mL.Bz, d, mL.Bx, mL.By, mL.Bz);
        permuteVec(c.mR.Bx, c.mR.By, c.mR.Bz, d, mR.Bx, mR.By, mR.Bz);
        Vector3 B0; permuteVec(0.2, -0.7, 0.5, d, B0.x, B0.y, B0.z);
        PlasmaFaceResult r = PlasmaRiemann::solve(L, R, gamma, gamma, mL, mR, dirOf(d), ch, B0);
        Real mx, my, mz;   // un-permute Maxwell flux back to the X frame
        if (d == 0) { mx = r.maxwell[0]; my = r.maxwell[1]; mz = r.maxwell[2]; }
        else if (d == 1) { mx = r.maxwell[1]; my = r.maxwell[2]; mz = r.maxwell[0]; }
        else { mx = r.maxwell[2]; my = r.maxwell[0]; mz = r.maxwell[1]; }
        if (d == 0) { ref = r; ref.maxwell[0] = mx; ref.maxwell[1] = my; ref.maxwell[2] = mz; }
        else {
            CHECK(close(mx, ref.maxwell[0]) && close(my, ref.maxwell[1]) && close(mz, ref.maxwell[2]), "Maxwell flux symmetry dir " << d);
            CHECK(close(r.poynting, ref.poynting), "Poynting flux symmetry dir " << d);
            CHECK(close(r.cf_L, ref.cf_L) && close(r.cf_R, ref.cf_R), "wave speed symmetry dir " << d);
        }
    }
    std::cout << "PASS\n";
    ++g_passed;
}

int main(int argc, char* argv[]) {
    amrex::Initialize(argc, argv);
    {
        std::cout << "=== Split multi-fluid formulation unit tests ===\n";
        test_decomposition_identity();
        test_charge_fraction_partition();
        test_gyro_properties();
        test_directional_symmetry();
        std::cout << "Passed: " << g_passed << "  Failed: " << g_failed << "\n";
    }
    amrex::Finalize();
    return g_failed == 0 ? 0 : 1;
}
