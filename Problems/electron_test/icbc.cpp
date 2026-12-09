/**
 * @file icbc.cpp (electron_test)
 * @brief Initial conditions of the electron verification cases (problem.mode):
 *   0  fast ion-acoustic mode (periodic, linear amplitude amp): eigenvector of the dispersion relation of the ions with the
 *      ambipolar force (see fastIonAcousticMode), isentropic ions and electrons
 *   1  Sod-type shock tube along x (left/right densities, ion and electron temperatures)
 *   2  Orszag-Tang vortex (periodic, magnetized), electrons start at T_e = T_i
 *   3  isothermal hydrostatic atmosphere in a uniform gravity g = (0, -gy, 0), reflective in y
 *   5  uniform plasma at rest with T_e != T_i: relaxation through ProblemElectronExchangeRate (problem.nu_ei)
 *   6  two-temperature entropy wave: uniform density, velocity problem.u0 and total pressure n (Ti + Te), the electron temperature
 *      Te (1 + amp sin(k x)) and the ion temperature Ti + Te - T_e(x): advected for a period (exact: the translated profile)
 *   7  ion (A), neutral (N) and electrons in a uniform state (all at Ti, T_e = Te, mass fractions fA, fN) with a wave
 *      q = q0 + s_q sin(kx) + c_q cos(kx) in the density, velocity and pressure of A and N and in T_e (keys s_rho_A, c_rho_A, ...,
 *      s_Te, c_Te): the eigenmode of the linearized three-component model
 *   4  uniform ions at rest with a 2-dx checkerboard in the electron temperature along x (T_e = Te (1 + chk (-1)^i),
 *      problem.dxc = cell size): the failure case of the centered ambipolar force
 * All species share the mass density profile (fractions problem.fA, fB, fN of the total) and the temperatures
 * (ions and neutrals: problem.Ti, electrons: ProblemInitElectronTemperature), so p_s = n_s T_i.
 */

#include "src/Core/ProblemInterface.H"
#include <cmath>

namespace Tulip {

static constexpr Real kPi = 3.14159265358979323846;

/// Mass fraction of species s of the total density (A, B, N, in this order, among the registered ones)
AMREX_GPU_HOST_DEVICE
static Real fraction(int s, const ProblemParams& params) {
    const int nsp = static_cast<int>(params.get("nspecies", 1.0));
    const int with_neutral = static_cast<int>(params.get("with_neutral", 0.0));
    Real f[3] = {params.get("fA", 1.0), (nsp > 1) ? params.get("fB", 0.0) : Real(0.0),
                 with_neutral ? params.get("fN", 0.0) : Real(0.0)};
    const Real tot = f[0] + f[1] + f[2];
    int slot = s;                          // registered order: A, [B], [N]
    if (s == 1 && nsp == 1) slot = 2;      // the neutral is species 1 if there is no B
    return f[slot] / tot;
}

/**
 * Fast ion-acoustic mode of the ions (A and, if problem.nspecies = 2, B) in a uniform plasma without magnetic field, in the
 * linear regime. With the ambipolar acceleration a_s = -(Z_s / m_s) grad p_e / n_e of species s (the ions are NOT comoving
 * for different Z_s / m_s) and p_e = n_e T_e with adiabatic electrons, a mode exp(i(kx - omega t)) with v = omega / k satisfies
 *     (m_s v^2 - gamma_s T_s) dn_s = f_s gamma_e T_e sum_j Z_j dn_j ,   f_s = Z_s n_s / n_e ,
 * whose consistency condition is the dispersion relation
 *     1 = gamma_e T_e sum_s Z_s^2 n_s / (n_e (m_s v^2 - gamma_s T_s)) .
 * Its largest root v^2 (found by bisection) is the fast mode; the eigenvector w_s = dn_s / n_s (normalized to w_A = 1) is
 *     w_s = f_s / (n_s (m_s v^2 - gamma_s T_s)) / w_A ,   u_s = v w_s * amp sin(kx) for a right-going wave.
 * For one ion with Z = 1 this is c^2 = (gamma_i p_i + gamma_e p_e) / rho.
 */
struct FastMode { Real v2; Real w[2]; };

AMREX_GPU_HOST_DEVICE
static FastMode fastIonAcousticMode(const ProblemParams& params) {
    const int nsp = static_cast<int>(params.get("nspecies", 1.0));
    const Real rho0 = params.get("rho0", 1.0), Ti = params.get("Ti", 1.0), Te = params.get("Te", 1.0);
    const Real gi = params.get("gamma_i", 5.0 / 3.0), ge = params.get("gamma_e", 5.0 / 3.0);
    const Real fA = params.get("fA", 1.0), fB = (nsp > 1) ? params.get("fB", 0.0) : Real(0.0);
    const Real mb = params.get("mass_b", 4.0), zb = params.get("charge_b", 1.0);
    const Real m[2] = {1.0, mb}, Z[2] = {1.0, zb};
    const Real n[2] = {rho0 * fA, rho0 * fB / mb};
    const int ns = (nsp > 1) ? 2 : 1;
    Real ne = 0.0;
    for (int s = 0; s < ns; ++s) ne += Z[s] * n[s];
    Real lo = 0.0;
    for (int s = 0; s < ns; ++s) lo = amrex::max(lo, gi * Ti / m[s]);
    Real hi = lo + ge * Te * 1.0e3 + 1.0;
    lo *= (1.0 + 1.0e-12);
    for (int it = 0; it < 300; ++it) {
        const Real mid = 0.5 * (lo + hi);
        Real g = -1.0;
        for (int s = 0; s < ns; ++s) g += ge * Te * Z[s] * Z[s] * n[s] / (ne * (m[s] * mid - gi * Ti));
        if (g > 0.0) lo = mid; else hi = mid;
    }
    FastMode fm; fm.v2 = 0.5 * (lo + hi); fm.w[0] = 1.0; fm.w[1] = 0.0;
    Real wraw[2] = {0.0, 0.0};
    for (int s = 0; s < ns; ++s) wraw[s] = (Z[s] * n[s] / ne) / (n[s] * (m[s] * fm.v2 - gi * Ti));
    for (int s = 0; s < ns; ++s) fm.w[s] = wraw[s] / wraw[0];
    return fm;
}

/// True for the neutral N (species 1 if there is no B, 2 otherwise)
AMREX_GPU_HOST_DEVICE
static bool isNeutral(int s, const ProblemParams& params) {
    const int nsp = static_cast<int>(params.get("nspecies", 1.0));
    const int with_neutral = static_cast<int>(params.get("with_neutral", 0.0));
    return with_neutral && s == nsp;
}

AMREX_GPU_HOST_DEVICE
void ProblemInitCell(Real x, Real y, Real z, int s, SpeciesPrimitiveState& prim, MagneticState& mag,
                     const ProblemParams& params) {
    amrex::ignore_unused(z);
    const int mode = static_cast<int>(params.get("mode", 0.0));
    const Real f = fraction(s, params);
    const Real mass = (s == 1 && params.get("nspecies", 1.0) > 1.5) ? params.get("mass_b", 4.0) : Real(1.0);
    const Real Ti = params.get("Ti", 1.0);
    mag.Bx = params.get("Bx", 0.0); mag.By = params.get("By", 0.0); mag.Bz = params.get("Bz", 0.0); mag.psi = 0.0;
    prim.vx = 0.0; prim.vy = 0.0; prim.vz = 0.0;

    Real rho_tot = params.get("rho0", 1.0);
    Real T_s = Ti;
    if (mode == 0) {
        const Real amp = params.get("amp", 1.0e-3), k = 2.0 * kPi * params.get("nwave", 1.0);
        const Real g = params.get("gamma_i", 5.0 / 3.0);
        const FastMode fm = fastIonAcousticMode(params);
        const int slot = (s == 0 || params.get("nspecies", 1.0) < 1.5) ? 0 : 1;
        const Real q = 1.0 + amp * fm.w[slot] * std::sin(k * x);   // density perturbation of this species
        rho_tot *= q;
        T_s = Ti * std::pow(q, g - 1.0);                        // isentropic ions
        prim.vx = std::sqrt(fm.v2) * amp * fm.w[slot] * std::sin(k * x);   // right-going fast mode
    } else if (mode == 1) {
        const bool left = (x < 0.5 * (params.get("xmin", 0.0) + params.get("xmax", 1.0)));
        rho_tot = left ? params.get("rho_L", 1.0) : params.get("rho_R", 0.125);
        T_s = left ? params.get("Ti_L", 1.0) : params.get("Ti_R", 0.8);
    } else if (mode == 2) {
        const Real g = 5.0 / 3.0;
        rho_tot = g * g;
        T_s = Ti;
        prim.vx = -std::sin(y);
        prim.vy = std::sin(x);
        mag.Bx = -std::sin(y);
        mag.By = std::sin(2.0 * x);
        mag.Bz = 0.0;
        const Real T_ref = g / (g * g);                        // p = g, rho = g^2 for the total of all species
        T_s = T_ref;
    } else if (mode == 4 || mode == 5) {
        // uniform ions at rest; the electrons carry the structure (ProblemInitElectronTemperature)
    } else if (mode == 6) {
        // uniform density and velocity; the ion pressure completes the electron pressure to the uniform total n (Ti + Te)
        const Real amp = params.get("amp", 0.5), k = 2.0 * kPi * params.get("nwave", 1.0);
        const Real Te = params.get("Te", 1.0);
        prim.vx = params.get("u0", 1.0);
        T_s = Ti + Te - Te * (1.0 + amp * std::sin(k * x));
    } else if (mode == 7) {
        const Real k = 2.0 * kPi * params.get("nwave", 1.0);
        const Real sn = std::sin(k * x), cs = std::cos(k * x);
        const bool neu = isNeutral(s, params);
        const Real rho0 = rho_tot * f;
        const Real drho = neu ? params.get("s_rho_N") * sn + params.get("c_rho_N") * cs : params.get("s_rho_A") * sn + params.get("c_rho_A") * cs;
        const Real dvx = neu ? params.get("s_vx_N") * sn + params.get("c_vx_N") * cs : params.get("s_vx_A") * sn + params.get("c_vx_A") * cs;
        const Real dp = neu ? params.get("s_p_N") * sn + params.get("c_p_N") * cs : params.get("s_p_A") * sn + params.get("c_p_A") * cs;
        prim.rho = rho0 + drho;
        prim.vx = dvx;
        prim.pressure = (rho0 / mass) * Ti + dp;
        return;
    } else {
        // hydrostatic: d(p_i + p_e)/dy = -rho g_y with p = n (T_i + T_e) (Z = 1, single ion): H = (T_i + T_e) / (m g)
        // ions (with their electrons): H = (T_i + T_e) / (m g); a neutral has no electron pressure: H = T_i / (m g)
        const Real H = (Ti + (isNeutral(s, params) ? Real(0.0) : params.get("Te", 1.0))) / (mass * params.get("gy"));
        rho_tot = params.get("rho0", 1.0) * std::exp(-y / H);
    }
    prim.rho = f * rho_tot;
    // problem.p_factor multiplies the pressure: 1 (default) = ion pressure (electron_model none / evolved); 1 + Z for
    // electron_model = equal_e_i_temp, whose species pressure includes the electrons (Z = 1: 2)
    prim.pressure = params.get("p_factor", 1.0) * (prim.rho / mass) * T_s;
}

/// Electron temperature of the initial state
AMREX_GPU_HOST_DEVICE
Real ProblemInitElectronTemperature(Real x, Real y, Real z, Real T_ion, const ProblemParams& params) {
    amrex::ignore_unused(y, z);
    const int mode = static_cast<int>(params.get("mode", 0.0));
    if (mode == 0) {
        // isentropic electrons: T_e = Te (n_e / n_e0)^(gamma_e - 1), so that K_e is uniform; n_e / n_e0 = 1 + amp sum_s f_s w_s sin kx
        const Real amp = params.get("amp", 1.0e-3), k = 2.0 * kPi * params.get("nwave", 1.0);
        const FastMode fm = fastIonAcousticMode(params);
        const int nsp = static_cast<int>(params.get("nspecies", 1.0));
        const Real rho0 = params.get("rho0", 1.0), fA = params.get("fA", 1.0), fB = (nsp > 1) ? params.get("fB", 0.0) : Real(0.0);
        const Real mb = params.get("mass_b", 4.0), zb = params.get("charge_b", 1.0);
        const Real nA = rho0 * fA, nB = rho0 * fB / mb, ne0 = nA + zb * nB;
        const Real q = 1.0 + amp * (nA * fm.w[0] + zb * nB * fm.w[1]) / ne0 * std::sin(k * x);
        return params.get("Te", 1.0) * std::pow(q, params.get("gamma_e", 5.0 / 3.0) - 1.0);
    }
    if (mode == 1) {
        const bool left = (x < 0.5 * (params.get("xmin", 0.0) + params.get("xmax", 1.0)));
        return left ? params.get("Te_L", 1.0) : params.get("Te_R", 0.8);
    }
    if (mode == 2) return T_ion;                               // thermal equilibrium
    if (mode == 6) return params.get("Te", 1.0) * (1.0 + params.get("amp", 0.5) * std::sin(2.0 * kPi * params.get("nwave", 1.0) * x));
    if (mode == 7) {
        const Real k = 2.0 * kPi * params.get("nwave", 1.0);
        return params.get("Te", 1.0) + params.get("s_Te") * std::sin(k * x) + params.get("c_Te") * std::cos(k * x);
    }
    if (mode == 4) {
        // cos(pi (x/dx - 1/2)) = (-1)^i at the centre of cell i
        return params.get("Te", 1.0) * (1.0 + params.get("chk", 0.5) * std::cos(kPi * (x / params.get("dxc", 1.0) - 0.5)));
    }
    return params.get("Te", 1.0);
}

AMREX_GPU_HOST_DEVICE
void ProblemBodyForce(Real x, Real y, Real z, Real time, int s, Vector3& g, const ProblemParams& params) {
    amrex::ignore_unused(x, y, z, time, s);
    g = Vector3{0.0, -params.get("gy", 0.0), 0.0};
}

/// Optional fixed refinement boxes for the AMR conservation tests: problem.tag_x0..tag_y1 (level 0 -> 1) and
/// problem.tag1_x0..tag1_y1 (level 1 -> 2); without them the density-gradient criterion is used
AMREX_GPU_HOST_DEVICE
bool ProblemTagCell(int lev, Real x, Real y, Real z, const amrex::Array4<const Real>& cons, int i, int j, int k,
                    const ProblemParams& params) {
    amrex::ignore_unused(z);
    if (params.has("tag_x0")) {
        if (lev == 0) return x >= params.get("tag_x0") && x <= params.get("tag_x1") && y >= params.get("tag_y0") && y <= params.get("tag_y1");
        if (lev == 1 && params.has("tag1_x0"))
            return x >= params.get("tag1_x0") && x <= params.get("tag1_x1") && y >= params.get("tag1_y0") && y <= params.get("tag1_y1");
        return false;
    }
    const Real rho_px = cons(i + 1, j, k, D_INDEX), rho_mx = cons(i - 1, j, k, D_INDEX);
    const Real thresh = params.has("amr_thresh") ? params.get("amr_thresh") : 0.1;
    return (amrex::Math::abs(rho_px - rho_mx) > thresh * amrex::min(rho_px, rho_mx));
}

} // namespace Tulip
