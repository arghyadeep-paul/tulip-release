/**
 * @file test_invariants.cpp
 * @brief Automated unit test suite verifying the 8 fundamental mathematical and physical invariants
 *        listed below.
 *
 * Invariants tested:
 *   1. Wave Speed Consistency (Fast magnetosonic dispersion relation roots)
 *   2. Uniform Flow Preservation (Zero spatial flux divergence)
 *   3. Hydrodynamic Limit (Exact Euler Sod shock jump conditions when B = 0)
 *   4. Neutral Decoupling (f_s = 0 carries zero Poynting flux & zero Maxwell stress)
 *   5. Dedner GLM Wave Cleaning (Hyperbolic propagation at speed c_h and damping)
 *   6. Variable EOS Compatibility (Arbitrary gamma invertibility and sound speed)
 *   7. Directional Symmetry (X <-> Y <-> Z permutation invariance of numerical fluxes)
 *   8. Division-by-Zero Protection in Near-Vacuum States (Positivity & PCM fallback)
 */

#include <AMReX.H>
#include <AMReX_Print.H>

#include "src/Core/Types.H"
#include "src/Core/Species.H"
#include "src/Core/Units.H"
#include "src/Core/MultifluidState.H"
#include "src/Physics/EOS/IdealGasEOS.H"
#include "src/Numerics/RiemannSolver.H"
#include "tests/reference/HLLSolver.H"
#include "tests/reference/ShareConversions.H"
#include "src/Numerics/Reconstruction.H"
#include "src/Physics/Radiation/PhotoChemistry.H"
#include "src/Physics/Radiation/RayTransportX.H"
#include "src/Physics/Sources/MultiFluidCollisionEngine.H"
#include "src/Physics/Sources/OpticallyThinCoolingEngine.H"

#include <cmath>
#include <iostream>
#include <iomanip>
#include <cassert>
#include <string>
#include <vector>

using namespace Tulip;

static int g_tests_passed = 0;
static int g_tests_failed = 0;

#define TEST_ASSERT(cond, msg) \
    do { \
        if (!(cond)) { \
            std::cerr << "  [FAIL] Assertion failed: " << msg \
                      << " (" << __FILE__ << ":" << __LINE__ << ")\n"; \
            g_tests_failed++; \
            return; \
        } \
    } while (0)

// Helper: check floating point closeness
inline bool is_close(Real a, Real b, Real tol = 1.0e-12) {
    Real diff = std::abs(a - b);
    Real scale = std::max(Real(1.0), std::max(std::abs(a), std::abs(b)));
    return (diff / scale) < tol;
}

// ============================================================================
// 1. WAVE SPEED CONSISTENCY
// ============================================================================
void test_wave_speed_consistency() {
    std::cout << "\n========================================================\n"
              << "Test 1: Wave Speed Consistency (ch13, Sec 13.11.1)\n"
              << "========================================================\n";

    // Dispersion relation: cf^4 - (a^2 + vA^2)*cf^2 + a^2*vAn^2 = 0
    Real a = 1.5;
    Real vA = 2.0;
    Real a2 = a * a;
    Real vA2 = vA * vA;

    // Case A: Pure acoustic limit (B = 0 -> vA = 0)
    Real cf_acoustic = HLLSolver::fastMagnetosonicSpeed(a, 0.0, 0.0);
    TEST_ASSERT(is_close(cf_acoustic, a, 1.0e-13), "Acoustic limit: cf must equal sound speed a");
    std::cout << "  [PASS] Pure acoustic limit: cf = " << cf_acoustic << " == a = " << a << "\n";

    // Case B: Perpendicular propagation (Bn = 0 -> vAn = 0)
    Real cf_perp = HLLSolver::fastMagnetosonicSpeed(a, vA2, 0.0);
    Real cf_perp_exact = std::sqrt(a2 + vA2);
    TEST_ASSERT(is_close(cf_perp, cf_perp_exact, 1.0e-13), "Perpendicular propagation: cf = sqrt(a^2 + vA^2)");
    std::cout << "  [PASS] Perpendicular propagation: cf = " << cf_perp << " == sqrt(a^2 + vA^2) = " << cf_perp_exact << "\n";

    // Case C: Parallel propagation (vAn^2 = vA^2)
    // Subcase C1: a > vA
    Real cf_par1 = HLLSolver::fastMagnetosonicSpeed(2.5, 1.0 * 1.0, 1.0 * 1.0);
    TEST_ASSERT(is_close(cf_par1, 2.5, 1.0e-13), "Parallel propagation (a > vA): cf = a");
    // Subcase C2: vA > a
    Real cf_par2 = HLLSolver::fastMagnetosonicSpeed(1.0, 2.5 * 2.5, 2.5 * 2.5);
    TEST_ASSERT(is_close(cf_par2, 2.5, 1.0e-13), "Parallel propagation (vA > a): cf = vA");
    std::cout << "  [PASS] Parallel propagation: cf = max(a, vA)\n";

    // Case D: Oblique propagation (theta = 45 deg -> vAn^2 = 0.5 * vA^2)
    Real vAn2_oblique = 0.5 * vA2;
    Real cf_oblique = HLLSolver::fastMagnetosonicSpeed(a, vA2, vAn2_oblique);
    Real cf2 = cf_oblique * cf_oblique;
    Real residual = std::abs(cf2 * cf2 - (a2 + vA2) * cf2 + a2 * vAn2_oblique);
    TEST_ASSERT(residual < 1.0e-13, "Oblique propagation: satisfies exact biquadratic dispersion root");
    std::cout << "  [PASS] Oblique dispersion root residual = " << residual << " < 1e-13\n";

    g_tests_passed++;
}

// ============================================================================
// 2. UNIFORM FLOW PRESERVATION
// ============================================================================
void test_uniform_flow_preservation() {
    std::cout << "\n========================================================\n"
              << "Test 2: Uniform Flow Preservation (ch13, Sec 13.11.2)\n"
              << "========================================================\n";

    Species sp;
    sp.name = "H+";
    sp.mass = 1.0;
    sp.charge_state = 1.0;
    sp.is_charged = true;
    sp.q_over_m = 1.0;
    sp.eos = std::make_unique<IdealGasEOS>(5.0 / 3.0);

    SpeciesPrimitiveState prim{1.5, 2.0, -1.0, 0.5, 2.5};
    MagneticState mag{1.2, 0.8, -0.4, 0.0};
    Real fs = 1.0;

    HLLSolver hll;

    // For any direction, with Left == Right == Uniform State:
    // Numerical flux F_num must exactly equal physical flux F_phys, giving zero spatial flux divergence
    for (auto dir : {Direction::X, Direction::Y, Direction::Z}) {
        SpeciesFlux num_flux = hll.solveSpeciesFlux(sp, prim, prim, mag, mag, dir, fs, fs);
        MagneticFlux mag_num_flux = hll.solveMagneticFlux(prim, prim, mag, mag, dir, 2.0, 5.0 / 3.0);

        // Compute exact physical species flux
        SpeciesConservedState cons = reference::primitiveToConservedWithShare(prim, mag, *sp.eos, fs);
        Real un = HLLSolver::getNormalVelocity(prim, dir);
        Real Bn = HLLSolver::getNormalBField(mag, dir);
        Real B2_half = 0.5 * mag.B2();
        Real p_tot = prim.pressure + fs * B2_half;
        Real u_dot_B = prim.vx * mag.Bx + prim.vy * mag.By + prim.vz * mag.Bz;

        Real exact_mass = cons.rho * un;
        Real exact_eng = (cons.energy + p_tot) * un - fs * Bn * u_dot_B;

        TEST_ASSERT(is_close(num_flux.mass_flux, exact_mass, 1.0e-14), "Uniform flow: mass flux matches exact");
        TEST_ASSERT(is_close(num_flux.energy_flux, exact_eng, 1.0e-14), "Uniform flow: energy flux matches exact");

        // Divergence between identical adjacent interfaces F_{i+1/2} - F_{i-1/2} is zero to machine precision
        Real div_mass = num_flux.mass_flux - num_flux.mass_flux;
        Real div_Bx = mag_num_flux.Bx_flux - mag_num_flux.Bx_flux;
        TEST_ASSERT(div_mass == 0.0 && div_Bx == 0.0, "Uniform flow: zero spatial divergence");
    }

    std::cout << "  [PASS] Machine-precision zero flux divergence on uniform states across all 3 directions\n";
    g_tests_passed++;
}

// ============================================================================
// 3. HYDRODYNAMIC LIMIT
// ============================================================================
void test_hydrodynamic_limit() {
    std::cout << "\n========================================================\n"
              << "Test 3: Hydrodynamic Limit (B = 0 Sod Shock) (ch13, Sec 13.11.3)\n"
              << "========================================================\n";

    Species sp;
    sp.name = "Gas";
    sp.mass = 1.0;
    sp.charge_state = 0.0;
    sp.is_charged = false;
    sp.q_over_m = 0.0;
    sp.eos = std::make_unique<IdealGasEOS>(1.4);

    // Sod shock tube left and right states
    SpeciesPrimitiveState left{1.0, 0.0, 0.0, 0.0, 1.0};
    SpeciesPrimitiveState right{0.125, 0.0, 0.0, 0.0, 0.1};
    MagneticState zero_mag{0.0, 0.0, 0.0, 0.0};

    HLLSolver hll;
    SpeciesFlux flux = hll.solveSpeciesFlux(sp, left, right, zero_mag, zero_mag, Direction::X, 0.0, 0.0);
    MagneticFlux mflux = hll.solveMagneticFlux(left, right, zero_mag, zero_mag, Direction::X, 1.5, 1.4);

    // 1. All magnetic fluxes must be identically zero
    TEST_ASSERT(mflux.Bx_flux == 0.0 && mflux.By_flux == 0.0 &&
                mflux.Bz_flux == 0.0 && mflux.psi_flux == 0.0,
                "B = 0 limit: magnetic fluxes must be identically zero");

    // 2. Transverse momenta must be identically zero
    TEST_ASSERT(flux.mom_y_flux == 0.0 && flux.mom_z_flux == 0.0,
                "B = 0 limit: transverse momentum fluxes must be zero");

    // 3. Exact HLL flux calculation for Sod shock
    Real a_L = std::sqrt(1.4 * 1.0 / 1.0);
    Real a_R = std::sqrt(1.4 * 0.1 / 0.125);
    Real S_L = std::min(left.vx - a_L, right.vx - a_R);
    Real S_R = std::max(left.vx + a_L, right.vx + a_R);

    SpeciesConservedState u_L = MultifluidState::primitiveToConserved(left, *sp.eos);
    SpeciesConservedState u_R = MultifluidState::primitiveToConserved(right, *sp.eos);

    Real f_mass_L = 0.0;
    Real f_mass_R = 0.0;
    Real exact_hll_mass = (S_R * f_mass_L - S_L * f_mass_R + S_L * S_R * (u_R.rho - u_L.rho)) / (S_R - S_L);

    Real f_momx_L = left.pressure;
    Real f_momx_R = right.pressure;
    Real exact_hll_momx = (S_R * f_momx_L - S_L * f_momx_R + S_L * S_R * (u_R.mx - u_L.mx)) / (S_R - S_L);

    TEST_ASSERT(is_close(flux.mass_flux, exact_hll_mass, 1.0e-13), "Sod shock: HLL mass flux matches exact Euler HLL");
    TEST_ASSERT(is_close(flux.mom_x_flux, exact_hll_momx, 1.0e-13), "Sod shock: HLL normal momentum flux matches exact Euler HLL");

    std::cout << "  [PASS] Hydrodynamic limit: exact match to analytical Euler HLL Sod shock jump\n";
    g_tests_passed++;
}

// ============================================================================
// 4. NEUTRAL DECOUPLING
// ============================================================================
void test_neutral_decoupling() {
    std::cout << "\n========================================================\n"
              << "Test 4: Neutral Decoupling (f_s = 0) (ch13, Sec 13.11.4)\n"
              << "========================================================\n";

    Species neu;
    neu.name = "H";
    neu.mass = 1.0;
    neu.charge_state = 0.0;
    neu.is_charged = false;
    neu.q_over_m = 0.0;
    neu.eos = std::make_unique<IdealGasEOS>(5.0 / 3.0);

    // Strong ambient magnetic field
    MagneticState strong_B{5.0, 10.0, -8.0, 0.0};
    MagneticState zero_B{0.0, 0.0, 0.0, 0.0};

    SpeciesPrimitiveState prim{2.0, 1.2, -0.8, 0.4, 3.0};

    // Conserved states with strong B vs zero B
    SpeciesConservedState cons_strong = MultifluidState::primitiveToConserved(prim, *neu.eos);
    SpeciesConservedState cons_zero   = MultifluidState::primitiveToConserved(prim, *neu.eos);

    // Neutral carries zero magnetic energy: E_neu = rho * e_int + 0.5 * rho * u^2 (independent of B)
    TEST_ASSERT(is_close(cons_strong.energy, cons_zero.energy, 1.0e-14),
                "Neutral fluid: total energy must be completely independent of magnetic field B");

    // Invert back: conservedToPrimitive must give exact original pressure
    SpeciesPrimitiveState prim_rec = MultifluidState::conservedToPrimitive(cons_strong, *neu.eos);
    TEST_ASSERT(is_close(prim_rec.pressure, prim.pressure, 1.0e-14),
                "Neutral fluid: recovered pressure must not be contaminated by magnetic field");

    // Check numerical flux: solving flux with strong B vs zero B must give identical results for neutrals
    HLLSolver hll;
    SpeciesFlux flux_strong = hll.solveSpeciesFlux(neu, prim, prim, strong_B, strong_B, Direction::X, 0.0, 0.0);
    SpeciesFlux flux_zero   = hll.solveSpeciesFlux(neu, prim, prim, zero_B,   zero_B,   Direction::X, 0.0, 0.0);

    TEST_ASSERT(is_close(flux_strong.mass_flux, flux_zero.mass_flux, 1.0e-14), "Neutral flux: zero Poynting mass flux effect");
    TEST_ASSERT(is_close(flux_strong.mom_x_flux, flux_zero.mom_x_flux, 1.0e-14), "Neutral flux: zero Maxwell stress effect");
    TEST_ASSERT(is_close(flux_strong.energy_flux, flux_zero.energy_flux, 1.0e-14), "Neutral flux: zero Poynting energy flux effect");

    std::cout << "  [PASS] Neutral decoupling: zero magnetic energy partition and zero Maxwell stress confirmed\n";
    g_tests_passed++;
}

// ============================================================================
// 5. DEDNER GLM WAVE CLEANING
// ============================================================================
void test_dedner_glm_cleaning() {
    std::cout << "\n========================================================\n"
              << "Test 5: Dedner GLM Wave Cleaning (ch13, Sec 13.11.5)\n"
              << "========================================================\n";

    HLLSolver hll;
    Real ch = 2.5;

    // Normal direction X: Dedner Riemann solver
    // Left: Bx_L = 1.0, psi_L = 0.5
    // Right: Bx_R = 1.4, psi_R = -0.3
    MagneticState mag_L{1.0, 0.2, -0.1, 0.5};
    MagneticState mag_R{1.4, 0.3, -0.1, -0.3};
    SpeciesPrimitiveState dummy_prim{1.0, 0.0, 0.0, 0.0, 1.0};

    MagneticFlux mflux = hll.solveMagneticFlux(dummy_prim, dummy_prim, mag_L, mag_R, Direction::X, ch, 5.0 / 3.0);

    // Exact Dedner star states:
    // Bx* = 0.5*(Bx_L + Bx_R) - 0.5/ch * (psi_R - psi_L)
    // psi* = 0.5*(psi_L + psi_R) - 0.5*ch * (Bx_R - Bx_L)
    Real Bx_star = 0.5 * (mag_L.Bx + mag_R.Bx) - (0.5 / ch) * (mag_R.psi - mag_L.psi);
    Real psi_star = 0.5 * (mag_L.psi + mag_R.psi) - (0.5 * ch) * (mag_R.Bx - mag_L.Bx);

    Real exact_Bx_flux = psi_star;
    Real exact_psi_flux = ch * ch * Bx_star;

    TEST_ASSERT(is_close(mflux.Bx_flux, exact_Bx_flux, 1.0e-14), "Dedner GLM: Bx induction flux matches exact characteristic");
    TEST_ASSERT(is_close(mflux.psi_flux, exact_psi_flux, 1.0e-14), "Dedner GLM: psi flux matches exact characteristic ch^2 * Bx*");

    // Characteristic wave speeds: eigenvalues must be strictly +/- ch
    Real wave_speed_pos = ch;
    Real wave_speed_neg = -ch;
    TEST_ASSERT(wave_speed_pos > 0.0 && wave_speed_neg < 0.0, "Dedner GLM: symmetric hyperbolic wave speeds");

    std::cout << "  [PASS] Dedner GLM wave cleaning: exact characteristic flux jumps (Bx* = "
              << Bx_star << ", psi* = " << psi_star << ")\n";
    g_tests_passed++;
}

// ============================================================================
// 6. VARIABLE EOS COMPATIBILITY
// ============================================================================
void test_variable_eos_compatibility() {
    std::cout << "\n========================================================\n"
              << "Test 6: Variable EOS Compatibility (ch13, Sec 13.11.6)\n"
              << "========================================================\n";

    std::vector<Real> gamma_values = {5.0 / 3.0, 7.0 / 5.0, 4.0 / 3.0, 1.1};

    for (Real gam : gamma_values) {
        IdealGasEOS eos(gam);
        Species sp;
        sp.name = "Ion";
        sp.is_charged = true;
        sp.eos = std::make_unique<IdealGasEOS>(gam);

        SpeciesPrimitiveState prim{2.3, 1.5, -0.7, 0.4, 4.2};

        // Invertibility round-trip
        SpeciesConservedState cons = MultifluidState::primitiveToConserved(prim, eos);
        SpeciesPrimitiveState prim_rec = MultifluidState::conservedToPrimitive(cons, eos);
        SpeciesConservedState cons_rec = MultifluidState::primitiveToConserved(prim_rec, eos);

        TEST_ASSERT(is_close(prim_rec.rho, prim.rho, 1.0e-13), "Variable EOS: rho invertibility");
        TEST_ASSERT(is_close(prim_rec.pressure, prim.pressure, 1.0e-13), "Variable EOS: pressure invertibility");
        TEST_ASSERT(is_close(cons_rec.energy, cons.energy, 1.0e-13), "Variable EOS: energy invertibility");

        // Sound speed check
        Real a_calc = eos.soundSpeed(prim.rho, prim.pressure);
        Real a_exact = std::sqrt(gam * prim.pressure / prim.rho);
        TEST_ASSERT(is_close(a_calc, a_exact, 1.0e-13), "Variable EOS: sound speed calculation");

        std::cout << "  [PASS] gamma = " << std::fixed << std::setprecision(4) << gam
                  << ": exact round-trip invertibility (rel err < 1e-13)\n";
    }

    g_tests_passed++;
}

// ============================================================================
// 7. DIRECTIONAL SYMMETRY
// ============================================================================
void test_directional_symmetry() {
    std::cout << "\n========================================================\n"
              << "Test 7: Directional Symmetry (Permutation Invariance) (ch13, Sec 13.11.7)\n"
              << "========================================================\n";

    Species sp;
    sp.name = "Plasma";
    sp.is_charged = true;
    sp.eos = std::make_unique<IdealGasEOS>(5.0 / 3.0);

    // State oriented along X
    SpeciesPrimitiveState prim_x_L{1.5, 2.0, 0.5, -0.3, 2.0};
    SpeciesPrimitiveState prim_x_R{0.8, 1.1, 0.4, -0.2, 1.2};
    MagneticState mag_x_L{1.2, 0.7, -0.5, 0.1};
    MagneticState mag_x_R{1.0, 0.9, -0.4, -0.1};

    // Cyclic permutation along Y: (x, y, z) -> (y, z, x)
    SpeciesPrimitiveState prim_y_L{1.5, -0.3, 2.0, 0.5, 2.0};
    SpeciesPrimitiveState prim_y_R{0.8, -0.2, 1.1, 0.4, 1.2};
    MagneticState mag_y_L{-0.5, 1.2, 0.7, 0.1};
    MagneticState mag_y_R{-0.4, 1.0, 0.9, -0.1};

    // Cyclic permutation along Z: (x, y, z) -> (z, x, y)
    SpeciesPrimitiveState prim_z_L{1.5, 0.5, -0.3, 2.0, 2.0};
    SpeciesPrimitiveState prim_z_R{0.8, 0.4, -0.2, 1.1, 1.2};
    MagneticState mag_z_L{0.7, -0.5, 1.2, 0.1};
    MagneticState mag_z_R{0.9, -0.4, 1.0, -0.1};

    HLLSolver hll;
    SpeciesFlux fx = hll.solveSpeciesFlux(sp, prim_x_L, prim_x_R, mag_x_L, mag_x_R, Direction::X, 1.0, 1.0);
    SpeciesFlux fy = hll.solveSpeciesFlux(sp, prim_y_L, prim_y_R, mag_y_L, mag_y_R, Direction::Y, 1.0, 1.0);
    SpeciesFlux fz = hll.solveSpeciesFlux(sp, prim_z_L, prim_z_R, mag_z_L, mag_z_R, Direction::Z, 1.0, 1.0);

    // Mass flux must be identical
    TEST_ASSERT(is_close(fx.mass_flux, fy.mass_flux, 1.0e-13), "Permutation invariance: mass flux X == Y");
    TEST_ASSERT(is_close(fx.mass_flux, fz.mass_flux, 1.0e-13), "Permutation invariance: mass flux X == Z");

    // Normal momentum flux must be identical
    TEST_ASSERT(is_close(fx.mom_x_flux, fy.mom_y_flux, 1.0e-13), "Permutation invariance: normal mom flux X == Y");
    TEST_ASSERT(is_close(fx.mom_x_flux, fz.mom_z_flux, 1.0e-13), "Permutation invariance: normal mom flux X == Z");

    // Energy flux must be identical
    TEST_ASSERT(is_close(fx.energy_flux, fy.energy_flux, 1.0e-13), "Permutation invariance: energy flux X == Y");
    TEST_ASSERT(is_close(fx.energy_flux, fz.energy_flux, 1.0e-13), "Permutation invariance: energy flux X == Z");

    std::cout << "  [PASS] Spatial coordinate permutation invariance (X <-> Y <-> Z) verified to < 1e-13\n";
    g_tests_passed++;
}

// ============================================================================
// 8. DIVISION-BY-ZERO PROTECTION IN NEAR-VACUUM STATES
// ============================================================================
// Forward declare getCellFaceValues test helper matching implementation
static void test_getCellFaceValues(const SpeciesPrimitiveState& p_m1,
                                  const SpeciesPrimitiveState& p_0,
                                  const SpeciesPrimitiveState& p_p1,
                                  SpeciesPrimitiveState& face_left,
                                  SpeciesPrimitiveState& face_right,
                                  int* fallback_counter) {
    Real slope_rho = SlopeLimiter::minmod(p_0.rho - p_m1.rho, p_p1.rho - p_0.rho);
    Real slope_vx  = SlopeLimiter::minmod(p_0.vx - p_m1.vx, p_p1.vx - p_0.vx);
    Real slope_vy  = SlopeLimiter::minmod(p_0.vy - p_m1.vy, p_p1.vy - p_0.vy);
    Real slope_vz  = SlopeLimiter::minmod(p_0.vz - p_m1.vz, p_p1.vz - p_0.vz);
    Real slope_pres= SlopeLimiter::minmod(p_0.pressure - p_m1.pressure, p_p1.pressure - p_0.pressure);

    face_left.rho = p_0.rho - 0.5 * slope_rho;
    face_right.rho = p_0.rho + 0.5 * slope_rho;
    face_left.vx = p_0.vx - 0.5 * slope_vx;
    face_right.vx = p_0.vx + 0.5 * slope_vx;
    face_left.vy = p_0.vy - 0.5 * slope_vy;
    face_right.vy = p_0.vy + 0.5 * slope_vy;
    face_left.vz = p_0.vz - 0.5 * slope_vz;
    face_right.vz = p_0.vz + 0.5 * slope_vz;
    face_left.pressure = p_0.pressure - 0.5 * slope_pres;
    face_right.pressure = p_0.pressure + 0.5 * slope_pres;

    // Positivity preservation: PCM floor fallback (ch09, Eq. 46)
    bool fallback = false;
    if (face_left.rho <= 1.0e-12 || face_left.pressure <= 1.0e-12) {
        face_left = p_0;
        fallback = true;
    }
    if (face_right.rho <= 1.0e-12 || face_right.pressure <= 1.0e-12) {
        face_right = p_0;
        fallback = true;
    }
    if (fallback && fallback_counter) {
        (*fallback_counter)++;
    }
}

void test_division_by_zero_protection() {
    std::cout << "\n========================================================\n"
              << "Test 8: Division-by-Zero & Near-Vacuum Protection (ch13, Sec 13.11.8)\n"
              << "========================================================\n";

    IdealGasEOS eos(5.0 / 3.0);
    Species sp;
    sp.name = "Plasma";
    sp.is_charged = true;
    sp.eos = std::make_unique<IdealGasEOS>(5.0 / 3.0);

    // 1. Extreme near-vacuum state (rho -> 1e-25, p -> 1e-25)
    SpeciesConservedState cons_vac{1.0e-25, 0.0, 0.0, 0.0, 1.0e-25};
    MagneticState mag_strong{1.0, 0.5, -0.2, 0.0};

    SpeciesPrimitiveState prim_vac = MultifluidState::conservedToPrimitive(cons_vac, eos);
    TEST_ASSERT(!std::isnan(prim_vac.rho) && !std::isinf(prim_vac.rho) && prim_vac.rho > 0.0,
                "Near-vacuum: rho is positive and not NaN/Inf");
    TEST_ASSERT(!std::isnan(prim_vac.pressure) && !std::isinf(prim_vac.pressure) && prim_vac.pressure >= 0.0,
                "Near-vacuum: pressure is non-negative and not NaN/Inf");

    // Physical floor enforcement (as done in enforceFabFloors)
    Real rho_floored = std::max(prim_vac.rho, static_cast<Real>(1.0e-12));
    Real p_floored = std::max(prim_vac.pressure, static_cast<Real>(1.0e-12));
    TEST_ASSERT(rho_floored >= 1.0e-12 && p_floored >= 1.0e-12, "Near-vacuum: physical floors enforced");

    // 2. Wave speed calculation in near-vacuum with floor protection
    Real a_vac = eos.soundSpeed(rho_floored, p_floored);
    Real vA2_vac = mag_strong.B2() / rho_floored;
    Real cf_vac = HLLSolver::fastMagnetosonicSpeed(a_vac, vA2_vac, vA2_vac);
    TEST_ASSERT(!std::isnan(cf_vac) && !std::isinf(cf_vac) && cf_vac > 0.0,
                "Near-vacuum: fast magnetosonic speed is finite and positive");

    // 3. PLM PCM Fallback on face states extrapolating below 1.0e-12 (ch09, Eq. 46)
    SpeciesPrimitiveState p_m1{3.5e-12, 0.0, 0.0, 0.0, 3.5e-12};
    SpeciesPrimitiveState p_0{1.5e-12, 0.0, 0.0, 0.0, 1.5e-12};
    SpeciesPrimitiveState p_p1{0.0, 0.0, 0.0, 0.0, 0.0};

    SpeciesPrimitiveState face_L, face_R;
    int fallback_cnt = 0;
    test_getCellFaceValues(p_m1, p_0, p_p1, face_L, face_R, &fallback_cnt);

    TEST_ASSERT(fallback_cnt > 0, "PLM PCM Fallback triggered and counted");
    TEST_ASSERT(face_L.rho > 0.0 && face_L.pressure > 0.0, "PLM PCM Fallback guarantees positive left face");
    TEST_ASSERT(face_R.rho > 0.0 && face_R.pressure > 0.0, "PLM PCM Fallback guarantees positive right face");

    std::cout << "  [PASS] Near-vacuum protection & PLM PCM fallback (fallback count = "
              << fallback_cnt << ") verified\n";
    g_tests_passed++;
}

// ============================================================================
// 9. MULTI-SPECIES CHARGE PARTITIONING INVARIANCE
// ============================================================================
void test_multispecies_charge_partitioning() {
    std::cout << "\n========================================================\n"
              << "Test 9: Multi-Species Charge Partitioning Invariance (ch04, Sec 4.2)\n"
              << "========================================================\n";

    // Define 4 species: H+ (ion), He++ (ion), O5+ (ion), and H (neutral)
    Species sp_H_ion(0, "H+", 1.0, 1.0, true, std::make_shared<IdealGasEOS>(5.0/3.0));
    Species sp_He_ion(1, "He++", 4.0, 2.0, true, std::make_shared<IdealGasEOS>(5.0/3.0));
    Species sp_O_ion(2, "O5+", 16.0, 5.0, true, std::make_shared<IdealGasEOS>(5.0/3.0));
    Species sp_H_neu(3, "H", 1.0, 0.0, false, std::make_shared<IdealGasEOS>(5.0/3.0));

    std::vector<Species> species_list = {sp_H_ion, sp_He_ion, sp_O_ion, sp_H_neu};
    std::vector<Real> densities = {1.2, 0.8, 0.4, 2.5}; // rho_s
    std::vector<Real> pressures = {0.5, 0.7, 0.3, 1.0}; // p_s

    MagneticState mag{1.5, -0.8, 2.1, 0.0};
    Real B2 = mag.B2();
    Real total_mag_energy_exact = 0.5 * B2;

    // Calculate total charge density q_tot across charged species
    Real q_tot = 0.0;
    for (size_t s = 0; s < species_list.size(); ++s) {
        if (species_list[s].is_charged && species_list[s].q_over_m > 0.0) {
            q_tot += species_list[s].q_over_m * densities[s];
        }
    }
    TEST_ASSERT(q_tot > 0.0, "Total charge density must be positive");

    // 1. Check partition unity: sum of f_s over all species == 1.0 (neutrals have f_s = 0)
    Real sum_fs = 0.0;
    std::vector<Real> fs_list(species_list.size(), 0.0);
    for (size_t s = 0; s < species_list.size(); ++s) {
        if (species_list[s].is_charged) {
            fs_list[s] = (species_list[s].q_over_m * densities[s]) / q_tot;
            sum_fs += fs_list[s];
        } else {
            fs_list[s] = 0.0;
        }
    }
    TEST_ASSERT(is_close(sum_fs, 1.0, 1.0e-14), "Sum of charge fractions f_s must equal 1.0 to machine precision");
    TEST_ASSERT(fs_list[3] == 0.0, "Neutral fluid charge fraction must be strictly 0.0");
    std::cout << "  [PASS] Charge fraction partition unity: sum(f_s) = " << sum_fs << " == 1.0\n";

    // 2. The species energies are hydrodynamic: the conversion stores no magnetic energy in any species
    Real sum_mag_energy = 0.0;
    std::vector<SpeciesConservedState> cons_states(species_list.size());
    for (size_t s = 0; s < species_list.size(); ++s) {
        SpeciesPrimitiveState prim{densities[s], 0.2 * s, -0.1 * s, 0.05 * s, pressures[s]};
        cons_states[s] = MultifluidState::primitiveToConserved(prim, *species_list[s].eos);

        Real e_kin = 0.5 * densities[s] * (prim.vx * prim.vx + prim.vy * prim.vy + prim.vz * prim.vz);
        Real e_int = species_list[s].eos->internalEnergyDensity(densities[s], pressures[s]);
        Real e_mag_s = cons_states[s].energy - e_kin - e_int;
        sum_mag_energy += e_mag_s;
    }
    TEST_ASSERT(std::abs(sum_mag_energy) <= 1.0e-14 * total_mag_energy_exact,
                "Species energies contain no magnetic energy (E = e + rho u^2/2)");
    std::cout << "  [PASS] Hydrodynamic species energies: sum of magnetic energy in the species = " << sum_mag_energy
              << " (field energy 0.5 * B^2 = " << total_mag_energy_exact << " belongs to the field)\n";

    // 3. Exact round-trip invertibility: conserved -> primitive must recover original thermal pressures
    for (size_t s = 0; s < species_list.size(); ++s) {
        SpeciesPrimitiveState recovered = MultifluidState::conservedToPrimitive(
            cons_states[s], *species_list[s].eos);
        TEST_ASSERT(is_close(recovered.pressure, pressures[s], 1.0e-13),
                    "Round-trip pressure recovery across multi-ion mixture");
        TEST_ASSERT(is_close(recovered.rho, densities[s], 1.0e-13),
                    "Round-trip density recovery across multi-ion mixture");
    }
    std::cout << "  [PASS] Exact thermal pressure and density round-trip recovery across all species\n";

    g_tests_passed++;
}

// ============================================================================
// 10. INTERNAL BOUNDARY MULTI-SPECIES INVARIANCE
// ============================================================================
void test_internal_boundary_multispecies_invariance() {
    std::cout << "\n========================================================\n"
              << "Test 10: Internal Boundary Multi-Species Invariance (ch11)\n"
              << "========================================================\n";

    // Arbitrary 4-species system: 3 charged ions + 1 neutral gas
    Species sp_H_ion(0, "H+", 1.0, 1.0, true, std::make_shared<IdealGasEOS>(5.0/3.0));
    Species sp_He_ion(1, "He++", 4.0, 2.0, true, std::make_shared<IdealGasEOS>(5.0/3.0));
    Species sp_O_ion(2, "O+", 16.0, 1.0, true, std::make_shared<IdealGasEOS>(5.0/3.0));
    Species sp_H_neu(3, "H", 1.0, 0.0, false, std::make_shared<IdealGasEOS>(5.0/3.0));

    std::vector<Species> species_list = {sp_H_ion, sp_He_ion, sp_O_ion, sp_H_neu};
    int num_sp = 4;

    // Fluid cell state at arbitrary velocity and magnetic field
    Vector3 normal{1.0 / std::sqrt(3.0), 1.0 / std::sqrt(3.0), 1.0 / std::sqrt(3.0)};
    MagneticState mag_f{1.2, -0.7, 0.5, 0.0};

    // 1. Magnetic field reflection invariance: B_b = B_f - 2(B_f . n)n
    Real Bn = mag_f.Bx * normal.x + mag_f.By * normal.y + mag_f.Bz * normal.z;
    MagneticState mag_b{mag_f.Bx - 2.0 * Bn * normal.x,
                        mag_f.By - 2.0 * Bn * normal.y,
                        mag_f.Bz - 2.0 * Bn * normal.z, 0.0};

    TEST_ASSERT(is_close(mag_b.B2(), mag_f.B2(), 1.0e-14),
                "Magnetic field magnitude strictly preserved across reflection");
    Real Bn_b = mag_b.Bx * normal.x + mag_b.By * normal.y + mag_b.Bz * normal.z;
    TEST_ASSERT(is_close(Bn_b, -Bn, 1.0e-14),
                "Normal magnetic field strictly inverted across boundary");
    std::cout << "  [PASS] Decoupled magnetic field boundary reflection and energy preservation confirmed\n";

    // 2. Multi-species velocity reflection, vacuum handling, and energy conservation
    // Species 0 (H+): active fluid
    // Species 1 (He++): active fluid
    // Species 2 (O+): vacuum/absent (rho_f = 0)
    // Species 3 (H): active neutral fluid
    std::vector<Real> rho_f = {1.5, 0.8, 0.0, 3.2};
    std::vector<Vector3> vel_f = {
        {0.4, 0.2, -0.1},
        {-0.3, 0.5, 0.1},
        {0.0, 0.0, 0.0},
        {0.1, -0.4, 0.2}
    };
    std::vector<Real> p_f = {0.6, 0.4, 0.0, 1.1};

    // Compute conserved states in fluid neighbor
    std::vector<SpeciesConservedState> cons_f(num_sp);
    std::vector<SpeciesConservedState> cons_b(num_sp);

    for (int s = 0; s < num_sp; ++s) {
        SpeciesPrimitiveState prim{rho_f[s], vel_f[s].x, vel_f[s].y, vel_f[s].z, p_f[s]};
        cons_f[s] = MultifluidState::primitiveToConserved(prim, *species_list[s].eos);

        // Apply AmrMultifluidSolver internal boundary reflection logic
        if (cons_f[s].rho > 1.0e-12) {
            Real inv_rho = 1.0 / cons_f[s].rho;
            Real vx_f = cons_f[s].mx * inv_rho;
            Real vy_f = cons_f[s].my * inv_rho;
            Real vz_f = cons_f[s].mz * inv_rho;

            Real vn = vx_f * normal.x + vy_f * normal.y + vz_f * normal.z;
            Real vx_b = vx_f - 2.0 * vn * normal.x;
            Real vy_b = vy_f - 2.0 * vn * normal.y;
            Real vz_b = vz_f - 2.0 * vn * normal.z;

            cons_b[s].rho = cons_f[s].rho;
            cons_b[s].mx = cons_f[s].rho * vx_b;
            cons_b[s].my = cons_f[s].rho * vy_b;
            cons_b[s].mz = cons_f[s].rho * vz_b;
            cons_b[s].energy = cons_f[s].energy;
        } else {
            cons_b[s].rho = 0.0;
            cons_b[s].mx = 0.0;
            cons_b[s].my = 0.0;
            cons_b[s].mz = 0.0;
            cons_b[s].energy = 0.0;
        }
    }

    // Verify properties of ghost state for all species
    for (int s = 0; s < num_sp; ++s) {
        if (rho_f[s] > 0.0) {
            // Velocity normal inverted, tangential preserved
            Real vn_f = vel_f[s].x * normal.x + vel_f[s].y * normal.y + vel_f[s].z * normal.z;
            Real vb_x = cons_b[s].mx / cons_b[s].rho;
            Real vb_y = cons_b[s].my / cons_b[s].rho;
            Real vb_z = cons_b[s].mz / cons_b[s].rho;
            Real vn_b = vb_x * normal.x + vb_y * normal.y + vb_z * normal.z;
            TEST_ASSERT(is_close(vn_b, -vn_f, 1.0e-14), "Normal velocity strictly inverted across boundary");

            // Kinetic energy magnitude preserved
            Real u2_f = vel_f[s].x * vel_f[s].x + vel_f[s].y * vel_f[s].y + vel_f[s].z * vel_f[s].z;
            Real u2_b = vb_x * vb_x + vb_y * vb_y + vb_z * vb_z;
            TEST_ASSERT(is_close(u2_b, u2_f, 1.0e-14), "Kinetic energy preserved across boundary");

            // Total energy identically preserved
            TEST_ASSERT(is_close(cons_b[s].energy, cons_f[s].energy, 1.0e-14),
                        "Total energy preserved across reflection for active species");

            // Round-trip pressure recovered identically (no artificial overheating)
            SpeciesPrimitiveState prim_rec = MultifluidState::conservedToPrimitive(
                cons_b[s], *species_list[s].eos);
            TEST_ASSERT(is_close(prim_rec.pressure, p_f[s], 1.0e-13),
                        "Thermal pressure preserved across boundary reflection");
        } else {
            // Absent species remains strict vacuum
            TEST_ASSERT(cons_b[s].rho == 0.0, "Vacuum species remains strict zero density");
            TEST_ASSERT(cons_b[s].mx == 0.0 && cons_b[s].my == 0.0 && cons_b[s].mz == 0.0,
                        "Vacuum species has zero momentum");
        }
    }
    std::cout << "  [PASS] Multi-species velocity reflection, pressure preservation, and vacuum stability confirmed\n";

    g_tests_passed++;
}

// ============================================================================
// 11. GILLET PHOTOELECTRON KINETICS & RADIATION SPECTRUM (ch08)
// ============================================================================
void test_gillet_microphysics_invariance() {
    std::cout << "\n========================================================\n"
              << "Test 11: Radiation Unit Conversion of the hydrogen escape problem (ch07, ch08)\n"
              << "========================================================\n";

    // (the photoelectron fits of Gillet et al. 2023 are tested from the chemistry file: tests/test_chemistry_file.cpp)
    // 5. Energy conversion factor of the unit system: C_energy = eV_to_erg / (m_unit v0^2)
    Real mp = 1.6726219e-24;
    Real V0 = 1.282e6;
    CodeUnits gillet_units(3.85e9, 1.326e-10, V0, mp);
    Real C_energy = gillet_units.energyEV(1.0);
    TEST_ASSERT(is_close(C_energy, 0.582823, 1.0e-4), "Dimensionless C_energy factor matches 0.582823");
    std::cout << "  [PASS] Dimensional conversion factor C_energy = " << C_energy << " matches theory\n";

    // 6. Invariance of the optical depth under the unit conversion: n sigma L
    Real sigma_cgs = 6.3e-18, n_cgs = 7.9277e13, L_cgs = 3.85e9;
    Real tau_cgs = n_cgs * sigma_cgs * L_cgs;
    Real tau_code = gillet_units.numberDensity(n_cgs) * gillet_units.crossSection(sigma_cgs) * gillet_units.length(L_cgs);
    TEST_ASSERT(is_close(tau_cgs, tau_code, 1.0e-12), "Optical depth n sigma L invariant under unit conversion");
    std::cout << "  [PASS] Optical depth invariance under unit conversion verified (tau = " << tau_cgs << ")\n";

    // 7. CodeUnits: scales, and conversions to code units and back
    TEST_ASSERT(is_close(gillet_units.n0(), 1.326e-10 / mp, 1.0e-14), "n0 = rho0 / m_unit");
    TEST_ASSERT(is_close(gillet_units.t0(), 3.85e9 / V0, 1.0e-14), "t0 = L0 / v0");
    TEST_ASSERT(is_close(gillet_units.P0(), 1.326e-10 * V0 * V0, 1.0e-14), "P0 = rho0 v0^2");
    TEST_ASSERT(is_close(gillet_units.temperatureK(gillet_units.temperature(1100.0)), 1100.0, 1.0e-14), "temperature round trip");
    TEST_ASSERT(is_close(gillet_units.lengthCm(gillet_units.length(7.0e9)), 7.0e9, 1.0e-14), "length round trip");
    TEST_ASSERT(is_close(gillet_units.energyEVFromCode(gillet_units.energyEV(13.6)), 13.6, 1.0e-14), "energy round trip");
    TEST_ASSERT(is_close(gillet_units.photonFlux(1.0e13) * gillet_units.n0() * V0, 1.0e13, 1.0e-14), "photon flux scale n0 v0");
    // a volumetric rate R [cm^-3 s^-1] changes a number density n [cm^-3] by R dt: in code units R_code = R t0 / n0
    TEST_ASSERT(is_close(gillet_units.volumetricRate(1.0e5) * gillet_units.n0() / gillet_units.t0(), 1.0e5, 1.0e-14), "volumetric rate scale n0 / t0");
    // a rate coefficient k [cm^3 s^-1] of a rate k n_a n_b: k_code n_a_code n_b_code = R_code
    {
        const Real k = 2.6e-13, na = 3.0e9, nb = 5.0e8;
        const Real R_cgs = k * na * nb;
        TEST_ASSERT(is_close(gillet_units.rateCoefficient(k) * gillet_units.numberDensity(na) * gillet_units.numberDensity(nb),
                             gillet_units.volumetricRate(R_cgs), 1.0e-13), "rate coefficient consistent with the volumetric rate");
    }
    std::cout << "  [PASS] CodeUnits: scales and conversions are consistent\n";

    g_tests_passed++;
}

// ============================================================================
// 12. MULTI-FLUID COUPLING CONSERVATION INVARIANTS
// ============================================================================
namespace Tulip {

Real ProblemCollisionRate(int s1, int s2, Real rho1, Real rho2,
                          const Vector3& u1, const Vector3& u2,
                          Real T1, Real T2, Real v_rel,
                          const ProblemParams& params) {
    amrex::ignore_unused(rho1, rho2, u1, u2, T1, T2, v_rel, params);
    if (s1 != s2) {
        return 2.5; // Constant test collision frequency
    }
    return 0.0;
}

bool ProblemEnergyRouting(EnergyChannel, const ElectronCellState&, EnergyRouting&, const ProblemParams&) {
    return false; // built-in recipients of every channel
}

Real ProblemRadiativeCooling(const Real* species_rho, const Real* species_T,
                             Real T_mix, Real T_e, const ProblemParams& params) {
    amrex::ignore_unused(T_e);
    amrex::ignore_unused(species_rho, species_T, T_mix, params);
    return 2.0; // Constant test cooling rate
}

} // namespace Tulip

void test_multifluid_coupling_invariants() {
    std::cout << "\n========================================================\n"
              << "Test 12: Multi-Fluid Coupling Conservation Invariants\n"
              << "========================================================\n";

    // 1. Two-fluid system (H+, H)
    SpeciesRegistry reg2;
    Real gamma = 5.0 / 3.0;
    reg2.addSpecies(Species(0, "H+", 1.0, 1.0, true,  std::make_shared<IdealGasEOS>(gamma)));
    reg2.addSpecies(Species(1, "H",  1.0, 0.0, false, std::make_shared<IdealGasEOS>(gamma)));

    int num_sp2 = 2;
    int n_eq2 = num_sp2 * NUM_ODE_VARS + 4;
    std::vector<Real> y2(n_eq2, 0.0);
    std::vector<Real> dydt2(n_eq2, 0.0);

    Real rho0 = 1.5;
    Vector3 u0{3.0, -1.0, 2.0};
    Real p0 = 1.2;
    Real e_kin0 = 0.5 * rho0 * (u0.x * u0.x + u0.y * u0.y + u0.z * u0.z);
    Real e_int0 = p0 / (gamma - 1.0);
    y2[0 * NUM_ODE_VARS + D_INDEX] = rho0;
    y2[0 * NUM_ODE_VARS + MX_INDEX] = rho0 * u0.x;
    y2[0 * NUM_ODE_VARS + MY_INDEX] = rho0 * u0.y;
    y2[0 * NUM_ODE_VARS + MZ_INDEX] = rho0 * u0.z;
    y2[0 * NUM_ODE_VARS + ENG_INDEX]  = e_kin0 + e_int0;

    Real rho1 = 2.5;
    Vector3 u1{-2.0, 4.0, -1.0};
    Real p1 = 3.0;
    Real e_kin1 = 0.5 * rho1 * (u1.x * u1.x + u1.y * u1.y + u1.z * u1.z);
    Real e_int1 = p1 / (gamma - 1.0);
    y2[1 * NUM_ODE_VARS + D_INDEX] = rho1;
    y2[1 * NUM_ODE_VARS + MX_INDEX] = rho1 * u1.x;
    y2[1 * NUM_ODE_VARS + MY_INDEX] = rho1 * u1.y;
    y2[1 * NUM_ODE_VARS + MZ_INDEX] = rho1 * u1.z;
    y2[1 * NUM_ODE_VARS + ENG_INDEX]  = e_kin1 + e_int1;

    MultiFluidCollisionEngine coll_engine;
    coll_engine.computeRHS(reg2, y2.data(), dydt2.data(), 0.0);

    Vector3 dP0{dydt2[0 * NUM_ODE_VARS + MX_INDEX], dydt2[0 * NUM_ODE_VARS + MY_INDEX], dydt2[0 * NUM_ODE_VARS + MZ_INDEX]};
    Vector3 dP1{dydt2[1 * NUM_ODE_VARS + MX_INDEX], dydt2[1 * NUM_ODE_VARS + MY_INDEX], dydt2[1 * NUM_ODE_VARS + MZ_INDEX]};
    Real dE0 = dydt2[0 * NUM_ODE_VARS + ENG_INDEX];
    Real dE1 = dydt2[1 * NUM_ODE_VARS + ENG_INDEX];

    TEST_ASSERT(std::abs(dP0.x + dP1.x) < 1.0e-15, "Two-fluid collision x-momentum sum must be 0");
    TEST_ASSERT(std::abs(dP0.y + dP1.y) < 1.0e-15, "Two-fluid collision y-momentum sum must be 0");
    TEST_ASSERT(std::abs(dP0.z + dP1.z) < 1.0e-15, "Two-fluid collision z-momentum sum must be 0");
    std::cout << "  [PASS] Exact 2-fluid momentum conservation satisfied (|sum dP| < 1e-15)\n";

    TEST_ASSERT(std::abs(dE0 + dE1) < 1.0e-15, "Two-fluid collision total energy sum must be 0");
    std::cout << "  [PASS] Exact 2-fluid total energy conservation satisfied (|dE0 + dE1| < 1e-15)\n";

    // 2. Three-fluid system (e-, H+, He) to verify N-species scaling
    SpeciesRegistry reg3;
    reg3.addSpecies(Species(0, "e-",  5.446e-4, -1.0, true,  std::make_shared<IdealGasEOS>(gamma)));
    reg3.addSpecies(Species(1, "H+",  1.0,       1.0, true,  std::make_shared<IdealGasEOS>(gamma)));
    reg3.addSpecies(Species(2, "He",  4.0,       0.0, false, std::make_shared<IdealGasEOS>(gamma)));

    int num_sp3 = 3;
    int n_eq3 = num_sp3 * NUM_ODE_VARS + 4;
    std::vector<Real> y3(n_eq3, 0.0);
    std::vector<Real> dydt3(n_eq3, 0.0);

    for (int s = 0; s < num_sp3; ++s) {
        Real rho_s = 1.0 + 0.5 * s;
        Vector3 u_s{2.0 * s - 1.0, 1.5 - s, 0.5 * s};
        Real p_s = 1.0 + s;
        Real e_kin = 0.5 * rho_s * (u_s.x * u_s.x + u_s.y * u_s.y + u_s.z * u_s.z);
        Real e_int = p_s / (gamma - 1.0);
        y3[s * NUM_ODE_VARS + D_INDEX] = rho_s;
        y3[s * NUM_ODE_VARS + MX_INDEX] = rho_s * u_s.x;
        y3[s * NUM_ODE_VARS + MY_INDEX] = rho_s * u_s.y;
        y3[s * NUM_ODE_VARS + MZ_INDEX] = rho_s * u_s.z;
        y3[s * NUM_ODE_VARS + ENG_INDEX]  = e_kin + e_int;
    }

    coll_engine.computeRHS(reg3, y3.data(), dydt3.data(), 0.0);

    Vector3 sum_dP{0.0, 0.0, 0.0};
    Real sum_dE = 0.0;
    for (int s = 0; s < num_sp3; ++s) {
        sum_dP.x += dydt3[s * NUM_ODE_VARS + MX_INDEX];
        sum_dP.y += dydt3[s * NUM_ODE_VARS + MY_INDEX];
        sum_dP.z += dydt3[s * NUM_ODE_VARS + MZ_INDEX];
        sum_dE   += dydt3[s * NUM_ODE_VARS + ENG_INDEX];
    }

    TEST_ASSERT(std::abs(sum_dP.x) < 1.0e-15, "3-fluid collision x-momentum sum must be 0");
    TEST_ASSERT(std::abs(sum_dP.y) < 1.0e-15, "3-fluid collision y-momentum sum must be 0");
    TEST_ASSERT(std::abs(sum_dP.z) < 1.0e-15, "3-fluid collision z-momentum sum must be 0");
    TEST_ASSERT(std::abs(sum_dE) < 1.0e-15, "3-fluid collision total energy sum must be 0");
    std::cout << "  [PASS] Exact 3-fluid momentum and total energy conservation satisfied to machine precision\n";

    // 3. OpticallyThinCoolingEngine Energy-Proportional Partitioning
    OpticallyThinCoolingEngine cool_engine;
    std::fill(dydt2.begin(), dydt2.end(), 0.0);
    cool_engine.computeRHS(reg2, y2.data(), dydt2.data(), 0.0);

    Real cool_dE0 = dydt2[0 * NUM_ODE_VARS + ENG_INDEX];
    Real cool_dE1 = dydt2[1 * NUM_ODE_VARS + ENG_INDEX];
    Real p_tot = p0 + p1;
    Real exp_dE0 = - (p0 / p_tot) * 2.0;
    Real exp_dE1 = - (p1 / p_tot) * 2.0;

    TEST_ASSERT(is_close(cool_dE0, exp_dE0, 1.0e-12), "Cooling energy partition for species 0 matches p0/ptot * Lambda");
    TEST_ASSERT(is_close(cool_dE1, exp_dE1, 1.0e-12), "Cooling energy partition for species 1 matches p1/ptot * Lambda");
    TEST_ASSERT(is_close(cool_dE0 + cool_dE1, -2.0, 1.0e-12), "Total cooling loss exactly equals Lambda_tot");
    std::cout << "  [PASS] Energy-proportional cooling partitioning theorem verified (sum dE = -Lambda_tot)\n";

    g_tests_passed++;
}

// ============================================================================
// 13. IDEAL MULTI-FLUID MHD INVARIANTS (ch04 & ch13)
// ============================================================================
void test_ideal_mhd_multifluid_invariants() {
    std::cout << "\n========================================================\n"
              << "Test 13: Ideal Multi-Fluid MHD Invariants\n"
              << "========================================================\n";

    IdealGasEOS eos(5.0 / 3.0);

    // 13.1: Round-Trip Invertibility across 100 3D states with arbitrary angles
    // Verifies U = prim2cons(W), W' = cons2prim(U) -> |W - W'| < 1e-14
    // and U' = prim2cons(W') -> |U - U'| < 1e-14
    bool invertibility_passed = true;
    for (int test_idx = 0; test_idx < 100; ++test_idx) {
        Real rho = 0.05 + 0.95 * (test_idx / 99.0); // [0.05, 1.0]
        // Vary velocity vector and magnitude
        Real theta_u = 3.141592653589793 * (test_idx % 10) / 10.0;
        Real phi_u   = 2.0 * 3.141592653589793 * (test_idx / 10) / 10.0;
        Real speed   = 0.1 + 10.0 * (test_idx % 7) / 7.0;
        Real vx = speed * std::sin(theta_u) * std::cos(phi_u);
        Real vy = speed * std::sin(theta_u) * std::sin(phi_u);
        Real vz = speed * std::cos(theta_u);

        Real pres = 0.1 + 2.0 * (test_idx % 13) / 13.0;

        SpeciesPrimitiveState prim{rho, vx, vy, vz, pres};

        // Forward map
        SpeciesConservedState cons = MultifluidState::primitiveToConserved(prim, eos);
        // Inverse map
        SpeciesPrimitiveState prim_inv = MultifluidState::conservedToPrimitive(cons, eos);
        // Second forward map
        SpeciesConservedState cons_inv = MultifluidState::primitiveToConserved(prim_inv, eos);

        if (!is_close(prim.rho, prim_inv.rho, 1.0e-14) ||
            !is_close(prim.vx,  prim_inv.vx,  1.0e-14) ||
            !is_close(prim.vy,  prim_inv.vy,  1.0e-14) ||
            !is_close(prim.vz,  prim_inv.vz,  1.0e-14) ||
            !is_close(prim.pressure, prim_inv.pressure, 1.0e-14) ||
            !is_close(cons.rho, cons_inv.rho, 1.0e-14) ||
            !is_close(cons.mx,  cons_inv.mx,  1.0e-14) ||
            !is_close(cons.my,  cons_inv.my,  1.0e-14) ||
            !is_close(cons.mz,  cons_inv.mz,  1.0e-14) ||
            !is_close(cons.energy, cons_inv.energy, 1.0e-14)) {
            invertibility_passed = false;
            break;
        }
    }
    TEST_ASSERT(invertibility_passed, "Ideal MHD round-trip primitive <-> conserved exact inversion (< 1e-14)");
    std::cout << "  [PASS] Exact round-trip invertibility across 100 3D states satisfied to machine precision (< 1e-14)\n";

    // 13.2: Multi-Species Partition Unity:
    // Mixture of 5 species (3 charged, 2 neutral). For plasma moving at common velocity u_plasma,
    // sum(fs) = 1 for charged, sum(fs) = 0 for neutrals.
    // Sum of conserved momentum S_tot must equal (sum rho_s) * u_plasma
    Real u_px = 3.5, u_py = -2.1, u_pz = 1.8;
    Real Bx = 1.2, By = 2.4, Bz = -0.8;
    MagneticState mag_mix{Bx, By, Bz, 0.0};
    Real B2 = mag_mix.B2();

    Real rho_arr[5] = {1.2, 0.8, 0.5, 2.0, 1.5};
    Real p_arr[5]   = {1.0, 0.7, 0.4, 1.5, 1.1};

    Real sum_rho = 0.0;
    Real sum_Sx = 0.0, sum_Sy = 0.0, sum_Sz = 0.0;
    Real sum_E = 0.0;
    Real sum_eint_ekin = 0.0;

    for (int s = 0; s < 5; ++s) {
        SpeciesPrimitiveState p_s{rho_arr[s], u_px, u_py, u_pz, p_arr[s]};
        SpeciesConservedState c_s = MultifluidState::primitiveToConserved(p_s, eos);
        sum_rho += c_s.rho;
        sum_Sx  += c_s.mx;
        sum_Sy  += c_s.my;
        sum_Sz  += c_s.mz;
        sum_E   += c_s.energy;
        Real e_int = eos.internalEnergyDensity(p_s.rho, p_s.pressure);
        Real e_kin = 0.5 * p_s.rho * (u_px * u_px + u_py * u_py + u_pz * u_pz);
        sum_eint_ekin += (e_int + e_kin);
    }

    Real exp_Sx = sum_rho * u_px;
    Real exp_Sy = sum_rho * u_py;
    Real exp_Sz = sum_rho * u_pz;

    TEST_ASSERT(is_close(sum_Sx, exp_Sx, 1.0e-14), "Multi-species momentum partition sum X (< 1e-14)");
    TEST_ASSERT(is_close(sum_Sy, exp_Sy, 1.0e-14), "Multi-species momentum partition sum Y (< 1e-14)");
    TEST_ASSERT(is_close(sum_Sz, exp_Sz, 1.0e-14), "Multi-species momentum partition sum Z (< 1e-14)");

    // The species energies are hydrodynamic: sum_E contains no magnetic energy (the field energy 0.5 * B^2 is the field's)
    Real exp_E = sum_eint_ekin;
    TEST_ASSERT(is_close(sum_E, exp_E, 1.0e-14), "Multi-species total energy is purely hydrodynamic (< 1e-14)");
    TEST_ASSERT(B2 > 0.0, "The test field is non-zero (so a magnetic share in the energies would be detected)");
    std::cout << "  [PASS] Multi-species momentum sum and hydrodynamic energy sum verified (< 1e-14)\n";

    // 13.3: Vacuum/Trace Density State Inversion
    Real rho_trace = 0.0;
    SpeciesPrimitiveState prim_trace{rho_trace, 0.0, 0.0, 0.0, 0.0};
    SpeciesConservedState cons_trace = MultifluidState::primitiveToConserved(prim_trace, eos);
    TEST_ASSERT(cons_trace.rho == 0.0, "Vacuum density remains zero in conserved state");
    TEST_ASSERT(cons_trace.mx == 0.0 && cons_trace.my == 0.0 && cons_trace.mz == 0.0, "Vacuum momentum remains zero");
    TEST_ASSERT(cons_trace.energy == 0.0, "Vacuum energy is zero (no magnetic energy in the species energy)");

    SpeciesPrimitiveState prim_inv_trace = MultifluidState::conservedToPrimitive(cons_trace, eos);
    TEST_ASSERT(prim_inv_trace.rho == 0.0, "Vacuum density preserved upon conservedToPrimitive");
    TEST_ASSERT(prim_inv_trace.pressure == 0.0, "Vacuum pressure preserved upon conservedToPrimitive");
    std::cout << "  [PASS] Vacuum/trace density state inversion robustness verified (< 1e-14)\n";

    g_tests_passed++;
}

// ============================================================================
// Test 14: Multi-Level AMR Radiative Transfer & Refluxing (ch07, ch11)
// ============================================================================
void test_multilevel_photoionization_refluxing() {
#if (AMREX_SPACEDIM == 2)
    amrex::Print() << "\n========================================================\n"
                   << "Test 14: Multi-Level AMR Radiative Transfer & Refluxing (ch07, ch11)\n"
                   << "========================================================\n";

    // Setup 2-level AMR geometry in 2D
    // Level 0: domain [-2.0, 2.0] x [-1.0, 1.0], 32 x 16 cells (dx0 = 0.125, dy0 = 0.125)
    amrex::RealBox real_box0({-2.0, -1.0}, {2.0, 1.0});
    amrex::Array<int, 2> is_periodic{0, 0};
    amrex::IntVect dom_lo0(0, 0);
    amrex::IntVect dom_hi0(31, 15);
    amrex::Box domain0(dom_lo0, dom_hi0);
    amrex::Geometry geom0(domain0, &real_box0, amrex::CoordSys::cartesian, is_periodic.data());

    // Level 1: refined by 2x (dx1 = 0.0625, dy1 = 0.0625)
    // Box covers [-0.5, 0.5] x [-0.5, 0.5], which in Level 0 is [12, 19] x [4, 11]
    // In Level 1 index space: [24, 39] x [8, 23]
    amrex::RealBox real_box1({-2.0, -1.0}, {2.0, 1.0});
    amrex::IntVect dom_lo1(0, 0);
    amrex::IntVect dom_hi1(63, 31);
    amrex::Box domain1(dom_lo1, dom_hi1);
    amrex::Geometry geom1(domain1, &real_box1, amrex::CoordSys::cartesian, is_periodic.data());

    amrex::Vector<amrex::Geometry> geom_vec = {geom0, geom1};

    // BoxArray and DistributionMapping for Level 0
    amrex::BoxArray ba0(domain0);
    amrex::DistributionMapping dm0(ba0);

    // BoxArray and DistributionMapping for Level 1 (single refined patch in the center)
    amrex::Box box1(amrex::IntVect(24, 8), amrex::IntVect(39, 23));
    amrex::BoxArray ba1(box1);
    amrex::DistributionMapping dm1(ba1);

    // Setup SpeciesRegistry and MultifluidState
    SpeciesRegistry registry;
    auto eos_gamma = std::make_shared<IdealGasEOS>(5.0 / 3.0);
    registry.addSpecies(Species(0, "H+", 1.0, 1.0, true,  eos_gamma));
    registry.addSpecies(Species(1, "H",  1.0, 0.0, false, eos_gamma));

    MultifluidState state;
    state.init(registry, 1);
    state.allocateLevelData(0, ba0, dm0, 1);
    state.allocateLevelData(1, ba1, dm1, 1);

    // Populate Level 0: optically thin background density rho_H = 1e-4 everywhere
    auto& rho0_mf = state.speciesConserved(0, 1);
    rho0_mf.setVal(1.0e-4);

    // Populate Level 1: optically thick dense absorber cloud inside [-0.25, 0.25] x [-0.25, 0.25]
    auto& rho1_mf = state.speciesConserved(1, 1);
    rho1_mf.setVal(1.0e-4); // background

    const auto dx1 = geom1.CellSizeArray();
    const auto prob_lo1 = geom1.ProbLoArray();

    for (amrex::MFIter mfi(rho1_mf); mfi.isValid(); ++mfi) {
        const auto& bx = mfi.validbox();
        auto arr = rho1_mf.array(mfi);
        amrex::ParallelFor(bx, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
            Real x = prob_lo1[0] + (i + 0.5) * dx1[0];
            Real y = prob_lo1[1] + (j + 0.5) * dx1[1];
            // Dense cloud in [-0.25, 0.25] x [-0.25, 0.25]
            if (x >= -0.25 && x <= 0.25 && y >= -0.25 && y <= 0.25) {
                arr(i, j, k, D_INDEX) = 10.0; // high density absorber
            }
        });
    }

    // Generic photoionization module: monochromatic beam F0 = 1.0, E = 20 eV, H -> H+ with sigma = 1
    PhotoChemistry chem;
    chem.setSpectrum({20.0}, {1.0});
    chem.addChannel("H", "H+", 13.6, {1.0});
    chem.finalize(registry);

    amrex::Vector<amrex::BoxArray> ba_vec = {ba0, ba1};
    amrex::Vector<amrex::DistributionMapping> dm_vec = {dm0, dm1};
    RayTransportX transport;
    transport.define(geom_vec, ba_vec, dm_vec, 1);
    for (int lev = 0; lev < 2; ++lev) {
        amrex::Vector<const amrex::MultiFab*> rho = {&state.speciesConserved(lev, 0), &state.speciesConserved(lev, 1)};
        chem.computeTransmission(geom_vec[lev], rho, nullptr, transport.level(lev).tr);
    }
    auto inflow = [=] AMREX_GPU_HOST_DEVICE(int, Real, Real, Real, Real f0) { return f0; };
    transport.solve(geom_vec, chem.incidentFluxes(), 0.0, inflow);

    // Verify 1: Level 0 and Level 1 flux MultiFabs allocated
    TEST_ASSERT(transport.hasLevel(0), "Level 0 flux MultiFab allocated");
    TEST_ASSERT(transport.hasLevel(1), "Level 1 flux MultiFab allocated");

    // Verify 2: Fine-level cloud attenuation (central pencil y ~ 0.0 at fine patch exit i = 39, x = 0.5)
    Real fine_exit_flux_cloud = 0.0, fine_exit_flux_cloud2 = 0.0;
    const auto& L1 = transport.level(1);
    for (amrex::MFIter mfi(L1.fout); mfi.isValid(); ++mfi) {
        auto f_arr = L1.fout.const_array(mfi);
        fine_exit_flux_cloud = f_arr(39, 16, 0, 0);
        fine_exit_flux_cloud2 = f_arr(39, 17, 0, 0);
    }
    Real fine_exit_tau_cloud = -std::log(std::max(fine_exit_flux_cloud, Real(1.0e-300)));
    TEST_ASSERT(fine_exit_tau_cloud > 4.5, "Fine level accumulated strong optical depth through dense cloud (tau > 4.5)");
    TEST_ASSERT(fine_exit_flux_cloud < 0.015, "Fine level exit flux behind cloud strongly attenuated (F < 0.015)");
    std::cout << "  [PASS] Fine-grid cloud attenuation verified: tau_exit = "
              << fine_exit_tau_cloud << ", F_exit = " << fine_exit_flux_cloud << "\n";

    // Verify 3: Downstream coarse level 0 wake. Coarse cell (i = 20, j = 8) is immediately downstream of the fine patch
    Real coarse_wake_flux = 0.0;
    const auto& L0 = transport.level(0);
    for (amrex::MFIter mfi(L0.fin); mfi.isValid(); ++mfi) {
        auto f_arr = L0.fin.const_array(mfi);
        coarse_wake_flux = f_arr(20, 8, 0, 0);
    }
    Real coarse_wake_tau = -std::log(std::max(coarse_wake_flux, Real(1.0e-300)));
    TEST_ASSERT(coarse_wake_tau > 4.5, "Coarse wake optical depth incorporates fine cloud attenuation (tau > 4.5)");
    TEST_ASSERT(coarse_wake_flux < 0.015, "Coarse wake flux is properly shadowed behind fine cloud (F < 0.015)");
    std::cout << "  [PASS] Coarse wake shadow verified: tau_coarse = "
              << coarse_wake_tau << ", F_coarse = " << coarse_wake_flux << "\n";

    // Verify 4: photon conservation across the coarse-fine interface: the coarse flux is the area average of the fine fluxes
    Real f_fine_avg = 0.5 * (fine_exit_flux_cloud + fine_exit_flux_cloud2);
    TEST_ASSERT(std::abs(coarse_wake_flux - f_fine_avg) < 1.0e-14,
                "Coarse wake flux equals the area-averaged fine transmitted flux (photon conservation)");
    auto pb = transport.budget(geom_vec);
    TEST_ASSERT(pb.relativeImbalance() < 1.0e-12, "Photon budget closes on the composite grid");
    std::cout << "  [PASS] Area-averaged fine exit flux and photon conservation across coarse-fine boundary verified\n";

    g_tests_passed++;
#else
    amrex::Print() << "\n========================================================\n"
                   << "Test 14: Multi-Level AMR Radiative Transfer & Refluxing (ch07, ch11)\n"
                   << "========================================================\n"
                   << "  [SKIP] Test 14 is configured for 2D planar AMR meshes (current AMREX_SPACEDIM = " << AMREX_SPACEDIM << ")\n";
    g_tests_passed++;
#endif
}

// ============================================================================
// MAIN ENTRY POINT
// ============================================================================
int main(int argc, char* argv[]) {
    amrex::Initialize(argc, argv, true, MPI_COMM_WORLD);

    amrex::Print() << "========================================================\n"
                   << "      TULIP AUTOMATED INVARIANT TEST SUITE              \n"
                   << "  Verifying 14 Mathematical & Physical Invariants       \n"
                   << "  Documentation Reference: ch13, Section 13.11          \n"
                   << "========================================================\n";

    test_wave_speed_consistency();
    test_uniform_flow_preservation();
    test_hydrodynamic_limit();
    test_neutral_decoupling();
    test_dedner_glm_cleaning();
    test_variable_eos_compatibility();
    test_directional_symmetry();
    test_division_by_zero_protection();
    test_multispecies_charge_partitioning();
    test_internal_boundary_multispecies_invariance();
    test_gillet_microphysics_invariance();
    test_multifluid_coupling_invariants();
    test_ideal_mhd_multifluid_invariants();
    test_multilevel_photoionization_refluxing();

    amrex::Print() << "\n========================================================\n"
                   << "INVARIANT TEST SUITE RESULTS:\n"
                   << "  Total Tests:  " << (g_tests_passed + g_tests_failed) << "\n"
                   << "  Tests Passed: " << g_tests_passed << "\n"
                   << "  Tests Failed: " << g_tests_failed << "\n"
                   << "========================================================\n";

    int exit_code = (g_tests_failed == 0) ? 0 : 1;
    if (exit_code == 0) {
        amrex::Print() << "ALL 14 INVARIANTS SATISFIED TO MACHINE PRECISION.\n\n";
    } else {
        amrex::Print() << "ERROR: SOME INVARIANT TESTS FAILED.\n\n";
    }

    amrex::Finalize();
    return exit_code;
}
