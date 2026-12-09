/**
 * @file SundialsOdeSolver.cpp
 * @brief Implementation of SUNDIALS CVODE integration engine for stiff cell-local physical source terms.
 */

#include "src/Numerics/SundialsOdeSolver.H"
#include "src/Physics/Sources/ElectronBookkeeping.H"
#include "src/Core/Floors.H"

#include <sundials/sundials_types.h>
#include <sundials/sundials_context.h>
#include <sundials/sundials_config.h>
#include <cvode/cvode.h>
#include <cvode/cvode_ls.h>
#include <nvector/nvector_serial.h>
#include <sunmatrix/sunmatrix_dense.h>
#include <sunlinsol/sunlinsol_dense.h>

#include <AMReX_MFIter.H>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <algorithm>
#include <sstream>
#include <fstream>

namespace {
/**
 * Readable summary of the initial state of a cell whose stiff integration failed (printed with the abort): per species the mass
 * fraction, velocity, temperature T_s = p_s m_s / (thermal_particles_s rho_s) (code units) and the ratio of thermal to total
 * energy; marks a species whose velocity differs from the mass-weighted mean by more than its own sound speed (a drift the
 * collisions must remove) or whose temperature is below 1e-2 of the cell's (sum_s p_s / sum_s thermal_particles_s n_s), and appends what the stiff sources report about the cell (describeCell, e.g.
 * the frozen forces of the force split).
 */
std::string describeFailedCell(const Tulip::SpeciesRegistry& reg, const std::vector<std::shared_ptr<Tulip::SourceTerm>>& sources,
                               const Tulip::Real* y) {
    using namespace Tulip;
    const int ns = reg.numSpecies();
    std::vector<Real> rho(ns), vx(ns), vy(ns), vz(ns), pr(ns), eth(ns), gam(ns), Ts(ns);
    Real R = 0.0, mx = 0.0, my = 0.0, mz = 0.0, P = 0.0, Np = 0.0;
    for (int s = 0; s < ns; ++s) {
        const Real* u = y + s * NUM_ODE_VARS;
        const auto& sp = reg.getSpecies(s);
        gam[s] = sp.eos ? sp.eos->gamma() : Real(5.0 / 3.0);
        rho[s] = u[D_INDEX];
        const Real r = (rho[s] > 0.0) ? rho[s] : Real(1.0e-300);
        vx[s] = u[MX_INDEX] / r; vy[s] = u[MY_INDEX] / r; vz[s] = u[MZ_INDEX] / r;
        const Real ke = 0.5 * (u[MX_INDEX] * vx[s] + u[MY_INDEX] * vy[s] + u[MZ_INDEX] * vz[s]);
        pr[s] = (gam[s] - 1.0) * (u[ENG_INDEX] - ke);
        eth[s] = (u[ENG_INDEX] != 0.0) ? (u[ENG_INDEX] - ke) / u[ENG_INDEX] : Real(0.0);
        const Real np = sp.thermal_particles * rho[s] / sp.mass;   // particles (with the carried electrons) per volume
        Ts[s] = (np > 0.0) ? pr[s] / np : Real(0.0);
        if (rho[s] > 0.0) { R += rho[s]; mx += u[MX_INDEX]; my += u[MY_INDEX]; mz += u[MZ_INDEX]; P += pr[s]; Np += np; }
    }
    std::ostringstream o;
    o << std::setprecision(3);
    if (!(R > 0.0)) return "  (no species with positive density)\n";
    const Real ux = mx / R, uy = my / R, uz = mz / R, T_cell = (Np > 0.0) ? P / Np : Real(0.0);
    o << "  cell: rho = " << R << ", mass-weighted velocity (" << ux << ", " << uy << ", " << uz << "), temperature " << T_cell
      << " (code units)\n";
    o << "  species: mass fraction | velocity | temperature | thermal/total energy\n";
    for (int s = 0; s < ns; ++s) {
        o << "    " << reg.getSpecies(s).name << ": " << rho[s] / R << " | (" << vx[s] << ", " << vy[s] << ", " << vz[s] << ") | ";
        if (rho[s] > 0.0) o << Ts[s]; else o << "-";
        o << " | " << eth[s];
        if (rho[s] > 0.0) {
            const Real dv = std::sqrt((vx[s] - ux) * (vx[s] - ux) + (vy[s] - uy) * (vy[s] - uy) + (vz[s] - uz) * (vz[s] - uz));
            const Real cs = std::sqrt(std::max(gam[s] * pr[s] / rho[s], Real(0.0)));
            if (dv > cs) o << "   <-- drifts " << dv << " against the gas (> own sound speed " << cs << ")";
            if (Ts[s] < 1.0e-2 * T_cell) o << "   <-- much colder than the gas";
            if (!(pr[s] > 0.0)) o << "   <-- non-positive pressure";
        }
        o << "\n";
    }
    for (const auto& src : sources) {
        const std::string d = src->describeCell(reg);
        if (!d.empty()) o << "  " << src->name() << ": " << d << "\n";
    }
    return o.str();
}
} // namespace

extern "C" {
/**
 * @brief SUNDIALS C-style RHS callback function evaluating stiff derivative vector ydot.
 */
static int cvodeRhsFunc(sunrealtype t, N_Vector y, N_Vector ydot, void* user_data) {
    auto* data = static_cast<Tulip::SundialsOdeUserData*>(user_data);
    if (!data || !data->registry || !data->stiff_sources) return -1;

    const sunrealtype* yv = N_VGetArrayPointer(y);
    sunrealtype* ydv = N_VGetArrayPointer(ydot);
    const int n = static_cast<int>(N_VGetLength(y));
    const int mb = data->mag_base;
    Tulip::Real* yf = data->y_full;
    Tulip::Real* df = data->ydot_full;

    // ODE components -> full cell state: the species, then (after the fixed field and GLM scalar) the electron energy
    for (int i = 0; i < mb; ++i) yf[i] = static_cast<Tulip::Real>(yv[i]);
    if (n > mb) yf[mb + Tulip::NUM_MAG_VARS] = static_cast<Tulip::Real>(yv[mb]);

    Tulip::evaluateStiffRates(*(data->registry), *(data->stiff_sources), data->electrons, yf, df,
                              data->t_start + static_cast<Tulip::Real>(t), data->neq_full);

    for (int c = 0; c < Tulip::NUM_MAG_VARS; ++c) {
        if (df[mb + c] != 0.0) {
            amrex::Abort("SundialsOdeSolver: a stiff source returned a non-zero rate for field component " + std::to_string(c) +
                         "; the stiff integration holds the magnetic field and the GLM scalar fixed");
        }
    }
    for (int i = 0; i < mb; ++i) ydv[i] = static_cast<sunrealtype>(df[i]);
    if (n > mb) ydv[mb] = static_cast<sunrealtype>(df[mb + Tulip::NUM_MAG_VARS]);
    return 0;
}
} // extern "C"

namespace {

/// Jacobian of one CVODE workspace when TULIP forms it (SundialsOdeSolver::setJacobianReuse)
struct JacobianReuseState {
    void* cvode_mem{nullptr};
    Tulip::Real gate{0.3};
    std::vector<sunrealtype> J;   ///< last Jacobian formed by difference quotients (column-major, n_ode x n_ode)
    std::vector<sunrealtype> y;   ///< state at which J was formed
    bool valid{false};            ///< J may be offered to the next cell of the group
    int calls{0};                 ///< Jacobian requests in the current integration
    long reused{0};               ///< Jacobians taken over in the current integration
};

/// true if every component of y is within `gate` of y0 (layout of the CVODE unknowns: NUM_ODE_VARS per species, then
/// the electron energy if evolved). Densities and energies on their own value, momenta on sqrt(2 rho E) of the species.
bool withinReuseGate(const sunrealtype* y, const std::vector<sunrealtype>& y0, int num_species, Tulip::Real gate) {
    using namespace Tulip;
    for (int s = 0; s < num_species; ++s) {
        const int b = s * NUM_ODE_VARS;
        const Real mom_scale = std::sqrt(2.0 * std::abs(y0[b + D_INDEX] * y0[b + ENG_INDEX]));
        for (int c = 0; c < NUM_ODE_VARS; ++c) {
            const bool own = (c == D_INDEX || c == ENG_INDEX);
            const Real scale = own ? std::abs(y0[b + c]) : mom_scale;
            if (!(std::abs(y[b + c] - y0[b + c]) <= gate * scale)) return false;   // also false for non-finite values
        }
    }
    for (std::size_t i = static_cast<std::size_t>(num_species) * NUM_ODE_VARS; i < y0.size(); ++i) {
        if (!(std::abs(y[i] - y0[i]) <= gate * std::abs(y0[i]))) return false;
    }
    return true;
}

/// CVLsJacFn: the previous cell's Jacobian if the gate allows it (first request of an integration only), else the
/// difference quotients of CVODE's internal dense Jacobian (cvLsDenseDQJac of SUNDIALS 6 and 7, without constraints)
int cvodeJacobian(sunrealtype t, N_Vector y, N_Vector fy, SUNMatrix Jac, void* user_data, N_Vector tmp1, N_Vector tmp2,
                  N_Vector /*tmp3*/) {
    auto* data = static_cast<Tulip::SundialsOdeUserData*>(user_data);
    auto* st = static_cast<JacobianReuseState*>(data->jacobian);
    const sunindextype N = SUNDenseMatrix_Columns(Jac);
    sunrealtype* y_data = N_VGetArrayPointer(y);
    sunrealtype* J_data = SUNDenseMatrix_Data(Jac);

    ++st->calls;
    if (st->calls == 1 && st->valid && static_cast<sunindextype>(st->y.size()) == N &&
        withinReuseGate(y_data, st->y, data->mag_base / Tulip::NUM_ODE_VARS, st->gate)) {
        std::memcpy(J_data, st->J.data(), sizeof(sunrealtype) * static_cast<std::size_t>(N * N));
        ++st->reused;
        return 0;
    }

    sunrealtype h = 0.0;
    if (CVodeGetCurrentStep(st->cvode_mem, &h) != 0 || CVodeGetErrWeights(st->cvode_mem, tmp2) != 0) return -1;
    const sunrealtype* ewt_data = N_VGetArrayPointer(tmp2);
    const sunrealtype uround = SUN_UNIT_ROUNDOFF;
    const sunrealtype srur = std::sqrt(uround);
    const sunrealtype fnorm = N_VWrmsNorm(fy, tmp2);
    const sunrealtype minInc = (fnorm != 0.0) ? (1000.0 * std::abs(h) * uround * N * fnorm) : 1.0;
    N_Vector ftemp = tmp1;
    N_Vector jthCol = N_VCloneEmpty(tmp1);
    int retval = 0;
    for (sunindextype j = 0; j < N; ++j) {
        N_VSetArrayPointer(SUNDenseMatrix_Column(Jac, j), jthCol);
        const sunrealtype yjsaved = y_data[j];
        const sunrealtype inc = std::max(srur * std::abs(yjsaved), minInc / ewt_data[j]);
        y_data[j] += inc;
        retval = cvodeRhsFunc(t, y, ftemp, user_data);
        y_data[j] = yjsaved;
        if (retval != 0) break;
        const sunrealtype inc_inv = 1.0 / inc;
        N_VLinearSum(inc_inv, ftemp, -inc_inv, fy, jthCol);
    }
    N_VSetArrayPointer(nullptr, jthCol);
    N_VDestroy(jthCol);
    if (retval != 0) {
        st->valid = false;
        return retval;
    }
    st->J.assign(J_data, J_data + N * N);
    st->y.assign(y_data, y_data + N);
    st->valid = true;
    return 0;
}

/// Dense LU with partial pivoting (tulip.cvode_fast_lu): SUNDlsMat_denseGETRF / denseGETRS on the contiguous column-major
/// data of a SUNDenseMatrix (same pivots, same operations in the same order)
struct FastDenseLUContent {
    std::vector<sunindextype> pivots;
    sunindextype last_flag{0};
};

SUNLinearSolver_Type fastLUGetType(SUNLinearSolver) { return SUNLINEARSOLVER_DIRECT; }
SUNLinearSolver_ID fastLUGetID(SUNLinearSolver) { return SUNLINEARSOLVER_CUSTOM; }

int fastLUSetup(SUNLinearSolver S, SUNMatrix A) {
    auto* c = static_cast<FastDenseLUContent*>(S->content);
    const sunindextype n = SUNDenseMatrix_Columns(A);
    c->pivots.resize(static_cast<std::size_t>(n));
    sunrealtype* a = SUNDenseMatrix_Data(A);
    sunindextype* p = c->pivots.data();
    for (sunindextype k = 0; k < n; ++k) {
        sunrealtype* col_k = a + k * n;
        sunindextype l = k;
        for (sunindextype i = k + 1; i < n; ++i) {
            if (std::abs(col_k[i]) > std::abs(col_k[l])) l = i;
        }
        p[k] = l;
        if (col_k[l] == 0.0) {
            c->last_flag = k + 1;
            return SUNLS_LUFACT_FAIL;
        }
        if (l != k) {
            for (sunindextype j = 0; j < n; ++j) std::swap(a[j * n + l], a[j * n + k]);
        }
        const sunrealtype mult = 1.0 / col_k[k];
        for (sunindextype i = k + 1; i < n; ++i) col_k[i] *= mult;
        for (sunindextype j = k + 1; j < n; ++j) {
            sunrealtype* col_j = a + j * n;
            const sunrealtype a_kj = col_j[k];
            if (a_kj != 0.0) {
                for (sunindextype i = k + 1; i < n; ++i) col_j[i] -= a_kj * col_k[i];
            }
        }
    }
    c->last_flag = 0;
    return 0;
}

int fastLUSolve(SUNLinearSolver S, SUNMatrix A, N_Vector x, N_Vector b, sunrealtype /*tol*/) {
    auto* c = static_cast<FastDenseLUContent*>(S->content);
    const sunindextype n = SUNDenseMatrix_Columns(A);
    const sunrealtype* a = SUNDenseMatrix_Data(A);
    const sunindextype* p = c->pivots.data();
    N_VScale(1.0, b, x);
    sunrealtype* xd = N_VGetArrayPointer(x);
    for (sunindextype k = 0; k < n; ++k) {
        if (p[k] != k) std::swap(xd[k], xd[p[k]]);
    }
    for (sunindextype k = 0; k < n - 1; ++k) {
        const sunrealtype* col_k = a + k * n;
        for (sunindextype i = k + 1; i < n; ++i) xd[i] -= col_k[i] * xd[k];
    }
    for (sunindextype k = n - 1; k > 0; --k) {
        const sunrealtype* col_k = a + k * n;
        xd[k] /= col_k[k];
        for (sunindextype i = 0; i < k; ++i) xd[i] -= col_k[i] * xd[k];
    }
    xd[0] /= a[0];
    c->last_flag = 0;
    return 0;
}

sunindextype fastLULastFlag(SUNLinearSolver S) { return static_cast<FastDenseLUContent*>(S->content)->last_flag; }

#if defined(SUNDIALS_VERSION_MAJOR) && (SUNDIALS_VERSION_MAJOR >= 7)
SUNErrCode fastLUFree(SUNLinearSolver S)
#else
int fastLUFree(SUNLinearSolver S)
#endif
{
    if (!S) return 0;
    delete static_cast<FastDenseLUContent*>(S->content);
    S->content = nullptr;
    SUNLinSolFreeEmpty(S);
    return 0;
}

SUNLinearSolver newFastDenseLU(SUNContext sunctx) {
    SUNLinearSolver S = SUNLinSolNewEmpty(sunctx);
    if (!S) return nullptr;
    S->ops->gettype = fastLUGetType;
    S->ops->getid = fastLUGetID;
    S->ops->setup = fastLUSetup;
    S->ops->solve = fastLUSolve;
    S->ops->lastflag = fastLULastFlag;
    S->ops->free = fastLUFree;
    S->content = new FastDenseLUContent();
    return S;
}

} // namespace

namespace Tulip {

void evaluateStiffRates(const SpeciesRegistry& registry,
                        const std::vector<std::shared_ptr<SourceTerm>>& stiff_sources,
                        const ElectronBookkeeping* electrons, const Real* y, Real* dydt, Real time, int neq) {
    for (int i = 0; i < neq; ++i) dydt[i] = 0.0;
    // the sources of this evaluation share the primitive states and the ElectronCellState of y (computed once)
    const StiffEvaluationCache cache(y, registry.numSpecies());
    for (const auto& src : stiff_sources) {
        if (src && src->isStiff()) src->computeRHS(registry, y, dydt, time);
    }
    if (electrons) electrons->apply(registry, y, dydt);
    // Trace species (user guide, chapter "Trace Species and Dual Energy"): a trace has no velocity or temperature of its own, so the momentum and energy
    // sources of the stiff step belong to its group. The trace keeps the momentum and energy of the mass it gains or loses, at the
    // specific values of its parent (d m_j = d rho_j u_f, d E_j = d rho_j E_f / rho_f); the rest of its sources goes to the parent.
    // Totals are unchanged. Without this, a source booked on a trace of 1e-30 of the cell (the electron energy of an excitation that
    // produces He(2^3S)) drives its energy to values of the cell's order and CVODE's error test fails (hydrogen-helium escape, 3D).
    const int ns = registry.numSpecies();
    for (int j = 0; j < ns; ++j) {
        const int f = registry.getSpecies(j).trace_parent;
        if (f < 0 || f == j) continue;
        const int bj = j * NUM_ODE_VARS, bf = f * NUM_ODE_VARS;
        const Real rf = y[bf + D_INDEX];
        if (!(rf > 0.0)) continue;
        const Real drho = dydt[bj + D_INDEX];
        for (int c = MX_INDEX; c <= ENG_INDEX; ++c) {
            const Real own = drho * y[bf + c] / rf;
            dydt[bf + c] += dydt[bj + c] - own;
            dydt[bj + c] = own;
        }
    }
    // Negligible species: a species of a tiny fraction of the cell's mass (at the density floor, 1e-35, in a gas of order 1) has no
    // meaningful velocity or temperature (its E / rho is round-off of tiny numbers), yet the rates of the collisions and reactions
    // depend on them. It keeps the momentum and energy of the mass it gains or loses at the specific values of the rest of the gas;
    // the rest of its sources goes to the rest of the gas (momentum by mass, energy by heat capacity). Totals are unchanged.
    // hydrogen-helium escape, 3D: He+ at 6e-35 of a cell's mass got a collisional energy rate of order 1 and CVODE failed. NUMERICAL:
    // the limits NEGLIGIBLE_FRACTION_LO/HI (Floors.H; compile time, TULIP_NEGLIGIBLE_FRACTION_LO/HI in the problem's Config.H). The
    // switch is smooth: a species takes the weight w = smoothstep in log10 of its mass fraction, 1 below LO and 0 above HI; it hands
    // the fraction w of these sources to the rest, and the rest of the gas is weighted by 1 - w. A sharp switch makes the rates jump
    // when a species crosses it during a step, and CVODE's error test fails (hydrogen-helium escape, 3D: He+ at 1.00002e-20 of the
    // cell's mass, t = 2.6).
    if constexpr (NEGLIGIBLE_FRACTION_LO <= 0.0) return;
    constexpr Real kNegLo = NEGLIGIBLE_FRACTION_LO, kNegHi = NEGLIGIBLE_FRACTION_HI;
    Real rho = 0.0;
    for (int s = 0; s < ns; ++s) rho += std::max(y[s * NUM_ODE_VARS + D_INDEX], Real(0.0));
    if (!(rho > 0.0)) return;
    Real w[kMaxSpecies];
    int n_neg = 0;
    Real rR = 0.0, PR[3] = {0.0, 0.0, 0.0}, ER = 0.0, CR = 0.0;
    for (int s = 0; s < ns; ++s) {
        const int b = s * NUM_ODE_VARS;
        const Real x = y[b + D_INDEX] / rho;
        if (!(x > kNegLo)) w[s] = 1.0;
        else if (x >= kNegHi) w[s] = 0.0;
        else {
            const Real t = (std::log10(x) - std::log10(kNegLo)) / (std::log10(kNegHi) - std::log10(kNegLo));
            w[s] = 1.0 - t * t * (3.0 - 2.0 * t);
        }
        if (w[s] > 0.0) ++n_neg;
        const Real k = 1.0 - w[s];
        if (!(k > 0.0)) continue;
        const Species& sp = registry.getSpecies(s);
        rR += k * y[b + D_INDEX];
        PR[0] += k * y[b + MX_INDEX]; PR[1] += k * y[b + MY_INDEX]; PR[2] += k * y[b + MZ_INDEX]; ER += k * y[b + ENG_INDEX];
        CR += k * sp.thermal_particles / sp.mass * y[b + D_INDEX] / (sp.eos->gamma() - 1.0);
    }
    if (n_neg == 0 || !(rR > 0.0) || !(CR > 0.0)) return;
    Real dM[3] = {0.0, 0.0, 0.0}, dE = 0.0;
    for (int j = 0; j < ns; ++j) {
        if (!(w[j] > 0.0)) continue;
        const int bj = j * NUM_ODE_VARS;
        const Real drho = dydt[bj + D_INDEX];
        for (int c = 0; c < 3; ++c) {
            const Real moved = w[j] * (dydt[bj + MX_INDEX + c] - drho * PR[c] / rR);
            dM[c] += moved;
            dydt[bj + MX_INDEX + c] -= moved;
        }
        const Real moved = w[j] * (dydt[bj + ENG_INDEX] - drho * ER / rR);
        dE += moved;
        dydt[bj + ENG_INDEX] -= moved;
    }
    for (int s = 0; s < ns; ++s) {
        const Real k = 1.0 - w[s];
        if (!(k > 0.0)) continue;
        const int b = s * NUM_ODE_VARS;
        const Species& sp = registry.getSpecies(s);
        for (int c = 0; c < 3; ++c) dydt[b + MX_INDEX + c] += dM[c] * k * y[b + D_INDEX] / rR;
        dydt[b + ENG_INDEX] += dE * (k * sp.thermal_particles / sp.mass * y[b + D_INDEX] / (sp.eos->gamma() - 1.0)) / CR;
    }
}

std::vector<Real> SundialsOdeSolver::cellAbsTolerances(const Real* y, int num_species, bool has_ee, Real atol_frac, Real rtol) {
    const int mag_base = num_species * NUM_ODE_VARS;
    const int neq = mag_base + NUM_MAG_VARS + (has_ee ? 1 : 0);
    Real rho_tot = 0.0, E_tot = 0.0;
    for (int s = 0; s < num_species; ++s) {
        rho_tot += std::abs(y[s * NUM_ODE_VARS + D_INDEX]);
        E_tot += std::abs(y[s * NUM_ODE_VARS + ENG_INDEX]);
    }
    if (has_ee) E_tot += std::abs(y[mag_base + NUM_MAG_VARS]);
    Real BB = 0.0;
    for (int c = 0; c < NUM_MAG_VARS; ++c) BB += y[mag_base + c] * y[mag_base + c];

    // group totals G (a group whose total vanishes takes 1: this is only an error weight, no state changes)
    auto total = [](Real G) { return (G > 0.0) ? G : Real(1.0); };
    const Real G_rho = total(rho_tot), G_E = total(E_tot), G_mom = total(std::sqrt(2.0 * rho_tot * E_tot)),
               G_B = total(std::sqrt(BB + 2.0 * E_tot));
    const Real own = 0.01 * rtol;
    // smaller of (atol_frac * G) and (0.01 rtol * own scale), but not below 1e-6 atol_frac * G
    auto tol = [&](Real G, Real S) {
        return std::max(std::min(atol_frac * G, own * std::abs(S)), 1.0e-6 * atol_frac * G);
    };
    std::vector<Real> atol(neq);
    for (int s = 0; s < num_species; ++s) {
        const int b = s * NUM_ODE_VARS;
        const Real rho = std::abs(y[b + D_INDEX]), E = std::abs(y[b + ENG_INDEX]);
        const Real S_mom = std::sqrt(2.0 * rho * E);
        atol[b + D_INDEX] = tol(G_rho, rho);
        atol[b + MX_INDEX] = tol(G_mom, S_mom);
        atol[b + MY_INDEX] = tol(G_mom, S_mom);
        atol[b + MZ_INDEX] = tol(G_mom, S_mom);
        atol[b + ENG_INDEX] = tol(G_E, E);
    }
    for (int c = 0; c < NUM_MAG_VARS; ++c) atol[mag_base + c] = atol_frac * G_B;
    if (has_ee) atol[mag_base + NUM_MAG_VARS] = tol(G_E, y[mag_base + NUM_MAG_VARS]);
    return atol;
}

#ifndef SUN_COMM_NULL
#define SUN_COMM_NULL nullptr
#endif

/// CVODE objects of one cell system (full length neq, CVODE size neq - NUM_MAG_VARS), created once and reused
/// (CVodeReInit) for every cell
struct SundialsOdeSolver::CvodeWorkspace {
    int neq{0};                     ///< length of the full cell state
    int n_ode{0};                   ///< number of CVODE unknowns: the full state without the field and the GLM scalar
    std::vector<Real> y_full;       ///< full cell state seen by the sources (field and GLM scalar fixed)
    std::vector<Real> ydot_full;    ///< rates of the full cell state
    SUNContext sunctx{nullptr};
    N_Vector y{nullptr};
    N_Vector atol{nullptr};
    void* cvode_mem{nullptr};
    SUNMatrix A{nullptr};
    SUNLinearSolver LS{nullptr};
    bool initialized{false};        ///< CVodeInit has been called (later cells use CVodeReInit)
    bool fast_lu{false};            ///< LS is TULIP's dense LU (setFastDenseLU), else SUNLinSol_Dense
    bool own_jacobian{false};       ///< TULIP forms the Jacobian (setJacobianReuse), else CVODE's internal one
    JacobianReuseState jac;         ///< Jacobian state when own_jacobian
    SundialsOdeUserData user_data;  ///< filled before every integration

    CvodeWorkspace(int n, bool use_fast_lu, bool use_own_jacobian)
        : neq(n), n_ode(n - NUM_MAG_VARS), y_full(n, 0.0), ydot_full(n, 0.0), fast_lu(use_fast_lu), own_jacobian(use_own_jacobian) {
        if (SUNContext_Create(SUN_COMM_NULL, &sunctx) != 0) { sunctx = nullptr; return; }
#if defined(SUNDIALS_VERSION_MAJOR) && (SUNDIALS_VERSION_MAJOR >= 7)
        SUNContext_ClearErrHandlers(sunctx);
#endif
        y = N_VNew_Serial(n_ode, sunctx);
        atol = N_VNew_Serial(n_ode, sunctx);
        cvode_mem = CVodeCreate(CV_BDF, sunctx);
        A = SUNDenseMatrix(n_ode, n_ode, sunctx);
        if (y && A) LS = fast_lu ? newFastDenseLU(sunctx) : SUNLinSol_Dense(y, A, sunctx);
    }
    ~CvodeWorkspace() {
        if (cvode_mem) CVodeFree(&cvode_mem);
        if (LS) SUNLinSolFree(LS);
        if (A) SUNMatDestroy(A);
        if (atol) N_VDestroy(atol);
        if (y) N_VDestroy(y);
        if (sunctx) SUNContext_Free(&sunctx);
    }
    bool valid() const { return sunctx && y && atol && cvode_mem && A && LS; }
    CvodeWorkspace(const CvodeWorkspace&) = delete;
    CvodeWorkspace& operator=(const CvodeWorkspace&) = delete;
};

SundialsOdeSolver::SundialsOdeSolver() = default;
SundialsOdeSolver::~SundialsOdeSolver() = default;

/// Explicit Heun-Euler step of one cell (SundialsOdeSolver::setExplicitPrestep). On entry y is the state and f0 = f(y);
/// returns true and replaces y by the Heun step if the Euler error estimate dt (f1 - f0) / 2 is below the CVODE tolerances
/// (weighted RMS norm < 1 over the CVODE unknowns, i.e. all but the field and GLM scalar, which no stiff source changes)
/// and the result is finite with non-negative densities and energies; otherwise y is unchanged and the result is false.
bool SundialsOdeSolver::explicitHeunStep(const SpeciesRegistry& registry, const std::vector<std::shared_ptr<SourceTerm>>& stiff_sources,
                                      const ElectronBookkeeping* electrons, std::vector<Real>& y, const std::vector<Real>& f0,
                                      const std::vector<Real>& atol, Real rtol, Real dt, Real time, bool has_ee) {
    const int neq = static_cast<int>(y.size());
    const int num_sp = registry.numSpecies();
    const int mag_base = num_sp * NUM_ODE_VARS;
    std::vector<Real> y1(y), f1(neq, 0.0);
    for (int v = 0; v < neq; ++v) y1[v] = y[v] + dt * f0[v];
    evaluateStiffRates(registry, stiff_sources, electrons, y1.data(), f1.data(), time + dt, neq);

    Real sum = 0.0;
    int n_ode = 0;
    for (int v = 0; v < neq; ++v) {
        if (v >= mag_base && v < mag_base + NUM_MAG_VARS) continue;
        const Real r = 0.5 * dt * (f1[v] - f0[v]) / (rtol * std::abs(y[v]) + atol[v]);
        sum += r * r;
        ++n_ode;
    }
    if (!(std::sqrt(sum / n_ode) < 1.0)) return false;   // also false for a non-finite norm

    for (int v = 0; v < neq; ++v) y1[v] = y[v] + 0.5 * dt * (f0[v] + f1[v]);
    for (int v = 0; v < neq; ++v) {
        if (!std::isfinite(y1[v])) return false;
    }
    for (int s = 0; s < num_sp; ++s) {
        if (y1[s * NUM_ODE_VARS + D_INDEX] < 0.0 || y1[s * NUM_ODE_VARS + ENG_INDEX] < 0.0) return false;
    }
    if (has_ee && y1[mag_base + NUM_MAG_VARS] < 0.0) return false;
    y = y1;
    return true;
}


bool SundialsOdeSolver::solveCell(
    Real* y_data,
    int neq,
    Real dt,
    const SpeciesRegistry& registry,
    const std::vector<std::shared_ptr<SourceTerm>>& stiff_sources,
    Real reltol,
    const std::vector<Real>& abstol,
    long max_steps,
    SundialsOdeStats* stats,
    const ElectronBookkeeping* electrons,
    Real t_start) const
{
    if (neq <= 0 || dt <= 0.0 || stiff_sources.empty()) return true;
    if (static_cast<int>(abstol.size()) != neq) {
        amrex::Abort("SundialsOdeSolver::solveCell: the absolute tolerance vector must have one entry per equation");
    }

    // layout of the full cell state: species, field and GLM scalar, electron energy (if evolved)
    const int mag_base = registry.numSpecies() * NUM_ODE_VARS;
    if (neq != mag_base + NUM_MAG_VARS && neq != mag_base + NUM_MAG_VARS + 1) {
        amrex::Abort("SundialsOdeSolver::solveCell: neq must be numSpecies * NUM_ODE_VARS + NUM_MAG_VARS (+1 with the electron energy)");
    }
    const bool has_ee = (neq == mag_base + NUM_MAG_VARS + 1);

    if (!m_ws || m_ws->neq != neq || m_ws->fast_lu != m_fast_lu || m_ws->own_jacobian != m_jac_reuse) {
        m_ws.reset();
        m_ws = std::make_unique<CvodeWorkspace>(neq, m_fast_lu, m_jac_reuse);
    }
    CvodeWorkspace& ws = *m_ws;
    if (!ws.valid()) {
        m_ws.reset();
        return false;
    }

    // CVODE integrates a copy: the caller's state is changed only if the integration succeeds. The ODE vector holds the
    // species and the electron energy; the full state (with the fixed field and GLM scalar) is the input of the sources.
    sunrealtype* yv = N_VGetArrayPointer(ws.y);
    sunrealtype* av = N_VGetArrayPointer(ws.atol);
    for (int i = 0; i < mag_base; ++i) {
        yv[i] = static_cast<sunrealtype>(y_data[i]);
        av[i] = static_cast<sunrealtype>(abstol[i]);
    }
    if (has_ee) {
        yv[mag_base] = static_cast<sunrealtype>(y_data[mag_base + NUM_MAG_VARS]);
        av[mag_base] = static_cast<sunrealtype>(abstol[mag_base + NUM_MAG_VARS]);
    }
    for (int i = 0; i < neq; ++i) ws.y_full[i] = y_data[i];
    ws.user_data = SundialsOdeUserData{&registry, &stiff_sources, electrons, ws.y_full.data(), ws.ydot_full.data(), neq, mag_base,
                                       t_start, ws.own_jacobian ? &ws.jac : nullptr};

    // first cell: CVodeInit and the settings that persist; every later cell: CVodeReInit (step size, order, history,
    // Jacobian and counters start afresh, as for a new integrator)
    int setup = 0;
    if (!ws.initialized) {
        setup |= CVodeInit(ws.cvode_mem, cvodeRhsFunc, 0.0, ws.y);
        setup |= CVodeSetUserData(ws.cvode_mem, &ws.user_data);
        setup |= CVodeSetLinearSolver(ws.cvode_mem, ws.LS, ws.A);
        if (ws.own_jacobian) {
            setup |= CVodeSetJacFn(ws.cvode_mem, cvodeJacobian);
            ws.jac.cvode_mem = ws.cvode_mem;
        }
        ws.initialized = (setup == 0);
    } else {
        setup |= CVodeReInit(ws.cvode_mem, 0.0, ws.y);
    }
    setup |= CVodeSVtolerances(ws.cvode_mem, static_cast<sunrealtype>(reltol), ws.atol);
    setup |= CVodeSetMaxNumSteps(ws.cvode_mem, max_steps);
    if (setup != 0) {
        m_ws.reset();
        return false;
    }

    ws.jac.gate = m_jac_reuse_gate;
    ws.jac.calls = 0;
    ws.jac.reused = 0;

    sunrealtype tret = 0.0;
    const int flag = CVode(ws.cvode_mem, static_cast<sunrealtype>(dt), ws.y, &tret, CV_NORMAL);

    if (stats) {
        long nsteps = 0, nfevals = 0, nsetups = 0, nniters = 0;
        CVodeGetNumSteps(ws.cvode_mem, &nsteps);
        CVodeGetNumRhsEvals(ws.cvode_mem, &nfevals);
        CVodeGetNumLinSolvSetups(ws.cvode_mem, &nsetups);
        CVodeGetNumNonlinSolvIters(ws.cvode_mem, &nniters);

        stats->num_steps += nsteps;
        stats->num_rhs_evals += nfevals;
        stats->num_lin_setups += nsetups;
        stats->num_nonlin_iters += nniters;
        stats->max_steps_cell = std::max(stats->max_steps_cell, nsteps);
        stats->max_nonlin_cell = std::max(stats->max_nonlin_cell, nniters);
        long njevals = 0;
        CVodeGetNumJacEvals(ws.cvode_mem, &njevals);
        stats->num_jac_evals += njevals;
        stats->num_jac_reused += ws.jac.reused;
    }
    if (flag >= 0) {
        for (int i = 0; i < mag_base; ++i) y_data[i] = static_cast<Real>(yv[i]);
        if (has_ee) y_data[mag_base + NUM_MAG_VARS] = static_cast<Real>(yv[mag_base]);
    } else {
        // diagnosis of a failure: the components with the largest weighted local error estimate (|est| * weight; CVODE's error
        // test fails where the largest of these exceeds 1), at most a few reports per rank
        static int reports = 0;
        if (reports < 4) {
            ++reports;
            N_Vector ele = N_VClone(ws.y), ewt = N_VClone(ws.y);
            if (ele && ewt && CVodeGetEstLocalErrors(ws.cvode_mem, ele) == 0 && CVodeGetErrWeights(ws.cvode_mem, ewt) == 0) {
                const sunrealtype* e = N_VGetArrayPointer(ele);
                const sunrealtype* w = N_VGetArrayPointer(ewt);
                const int n_ode = static_cast<int>(N_VGetLength(ws.y));
                std::vector<std::pair<Real, int>> r;
                for (int i = 0; i < n_ode; ++i) r.emplace_back(std::abs(static_cast<Real>(e[i] * w[i])), i);
                std::sort(r.begin(), r.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
                static const char* var[NUM_ODE_VARS] = {"rho", "mx", "my", "mz", "E"};
                std::ostringstream os;
                sunrealtype tcur = 0.0, hlast = 0.0;
                CVodeGetCurrentTime(ws.cvode_mem, &tcur);
                CVodeGetLastStep(ws.cvode_mem, &hlast);
                os << "SundialsOdeSolver: CVODE flag " << flag << " at t = " << tcur << " of " << dt << " (last h " << hlast
                   << "); largest weighted error estimates:";
                for (int q = 0; q < std::min(4, n_ode); ++q) {
                    const int i = r[q].second;
                    os << " [";
                    if (i < mag_base) os << registry.getSpecies(i / NUM_ODE_VARS).name << " " << var[i % NUM_ODE_VARS];
                    else os << "electron energy";
                    os << ": " << r[q].first << ", y = " << yv[i] << "]";
                }
                // the rate of the largest component from each stiff source, at the state of the failure
                const int i0 = r[0].second;
                if (i0 < mag_base) {
                    std::vector<Real> yf(ws.y_full), d(neq, 0.0);
                    for (int i = 0; i < mag_base; ++i) yf[i] = static_cast<Real>(yv[i]);
                    os << "; its rate by source:";
                    for (const auto& src : stiff_sources) {
                        if (!src || !src->isStiff()) continue;
                        std::fill(d.begin(), d.end(), 0.0);
                        src->computeRHS(registry, yf.data(), d.data(), t_start + tcur);
                        os << " " << src->name() << " " << d[i0];
                    }
                    if (electrons) {
                        std::fill(d.begin(), d.end(), 0.0);
                        electrons->apply(registry, yf.data(), d.data());
                        os << " electrons " << d[i0];
                    }
                    os << "; at the start:";
                    for (const auto& src : stiff_sources) {
                        if (!src || !src->isStiff()) continue;
                        std::fill(d.begin(), d.end(), 0.0);
                        src->computeRHS(registry, y_data, d.data(), t_start);
                        os << " " << src->name() << " " << d[i0];
                    }
                    os << " (y0 " << y_data[i0] << ")";
                    os << " (species rho:";
                    for (int s2 = 0; s2 < registry.numSpecies(); ++s2) os << " " << yf[s2 * NUM_ODE_VARS + D_INDEX];
                    os << ")";
                }
                amrex::AllPrint() << os.str() << "\n";
            }
            if (ele) N_VDestroy(ele);
            if (ewt) N_VDestroy(ewt);
        }
    }

    return (flag >= 0);
}

void SundialsOdeSolver::solveMultiFab(
    MultifluidState& state,
    int lev,
    Real dt,
    const std::vector<std::shared_ptr<SourceTerm>>& stiff_sources,
    Real time,
    SundialsOdeStats* stats,
    const amrex::iMultiFab* skip_mask) const
{
    if (stiff_sources.empty() || dt <= 0.0) return;
    // The cell loop runs on the host: wait for the device kernels that produced the state (GPU builds, managed memory)
    amrex::Gpu::streamSynchronize();

    int num_sp = state.registry().numSpecies();
    const bool has_ee = state.hasElectrons();
    const Real gamma_e = state.registry().gammaElectron();
    const Real dual_select = m_dual_select;
    int neq = num_sp * NUM_ODE_VARS + NUM_MAG_VARS + (has_ee ? 1 : 0);
    int ee_base = num_sp * NUM_ODE_VARS + NUM_MAG_VARS;
    const auto& mag_mf = state.magneticField(lev);

    for (amrex::MFIter mfi(mag_mf); mfi.isValid(); ++mfi) {
        const auto& box = mfi.validbox();
        const auto lo = box.smallEnd();
        const auto hi = box.bigEnd();

        std::vector<amrex::Array4<Real>> species_arr(num_sp);
        for (int s = 0; s < num_sp; ++s) {
            species_arr[s] = state.speciesConserved(lev, s).array(mfi);
        }
        auto mag_arr = state.magneticField(lev).array(mfi);
        auto ee_arr = has_ee ? state.electronEntropy(lev).array(mfi) : amrex::Array4<Real>{};
        const bool has_skip = (skip_mask != nullptr);
        amrex::Array4<const int> skip_arr = has_skip ? skip_mask->const_array(mfi) : amrex::Array4<const int>{};

        // Cache FAB-level array pointers for all stiff sources (e.g. flux arrays)
        for (const auto& src : stiff_sources) {
            if (src) {
                src->setFabContext(mfi, lev);
            }
        }

        int k_lo = (AMREX_SPACEDIM == 3) ? lo[2] : 0;
        int k_hi = (AMREX_SPACEDIM == 3) ? hi[2] : 0;

        // Jacobian reuse (setJacobianReuse): the group of a cell is (box, k, j, floor(i / group)); a new group forgets the
        // saved Jacobian
        const int jac_group = m_jac_reuse_group;
        int last_k = 0, last_j = 0, last_g = 0;
        bool have_group = false;
        if (m_ws) m_ws->jac.valid = false;

        for (int k = k_lo; k <= k_hi; ++k) {
            for (int j = (AMREX_SPACEDIM >= 2 ? lo[AMREX_SPACEDIM >= 2 ? 1 : 0] : 0); j <= (AMREX_SPACEDIM >= 2 ? hi[AMREX_SPACEDIM >= 2 ? 1 : 0] : 0); ++j) {
                for (int i = lo[0]; i <= hi[0]; ++i) {
                    if (has_skip && skip_arr(i, j, k) != 0) continue;
                    // Flatten multi-species conserved variables, magnetic fields, and electron energy into vector y
                    std::vector<Real> y(neq, 0.0);

                    // Copy conserved fluid variables: rho, mx, my, mz, E. Dual energy (setDualEnergy): where the pressure comes from
                    // the advanced internal energy e, the integration starts from E' = e + rho u^2 / 2 and E - E' is kept aside
                    Real e_offset[kMaxSpecies];
                    for (int s = 0; s < num_sp; ++s) {
                        int base = s * NUM_ODE_VARS;
                        y[base + D_INDEX]   = species_arr[s](i, j, k, D_INDEX);
                        y[base + MX_INDEX]  = species_arr[s](i, j, k, MX_INDEX);
                        y[base + MY_INDEX]  = species_arr[s](i, j, k, MY_INDEX);
                        y[base + MZ_INDEX]  = species_arr[s](i, j, k, MZ_INDEX);
                        y[base + ENG_INDEX] = species_arr[s](i, j, k, ENG_INDEX);
                        e_offset[s] = 0.0;
                        const Real r = y[base + D_INDEX];
                        if (dual_select >= 0.0 && r > 0.0) {
                            const Real E0 = y[base + ENG_INDEX];
                            const Real ke = 0.5 * (y[base + MX_INDEX] * y[base + MX_INDEX] + y[base + MY_INDEX] * y[base + MY_INDEX] +
                                                   y[base + MZ_INDEX] * y[base + MZ_INDEX]) / r;
                            const Real e = species_arr[s](i, j, k, DUAL_INDEX), eE = E0 - ke;
                            if (e > 0.0 && (!(eE > 0.0) || eE < dual_select * E0)) {   // thermalEnergy (Floors.H) selects e
                                y[base + ENG_INDEX] = e + ke;
                                e_offset[s] = E0 - y[base + ENG_INDEX];
                            }
                        }
                    }
                    // Copy Dedner GLM magnetic field variables: Bx, By, Bz, psi (a non-finite value is a bug upstream: stop)
                    int mag_base = num_sp * NUM_ODE_VARS;
                    for (int c = 0; c < NUM_MAG_VARS; ++c) {
                        const Real v = mag_arr(i, j, k, c);
                        if (!std::isfinite(v)) {
                            amrex::Abort("SundialsOdeSolver: non-finite magnetic variable " + std::to_string(c) + " in cell (" +
                                         std::to_string(i) + "," + std::to_string(j) + "," + std::to_string(k) + ") on level " + std::to_string(lev));
                        }
                        y[mag_base + c] = v;
                    }
                    // Electron variable: the advected entropy density S_e is carried through the stiff integration as the
                    // thermal energy density e_e = S_e n_e^(gamma_e - 1) / (gamma_e - 1), with the n_e of the cell at entry
                    if (has_ee) {
                        const Real n_e0 = StateVectorView(y.data(), num_sp).getElectronDensity(state.registry());
                        y[ee_base] = electronEnergyFromEntropy(ee_arr(i, j, k, 0), n_e0, gamma_e);
                    }

                    // Cell-local context of the sources (e.g. the photon flux entering the cell from the ray transport)
                    for (const auto& src : stiff_sources) {
                        if (src) {
                            src->setCellContext(i, j, k, lev);
                        }
                    }

                    if (stats) {
                        stats->num_cells++;
                    }

                    // Modular Multi-Source Screening (Tier 1):
                    // Check if ANY registered stiff source has active physics in this cell.
                    // If all sources report false, dy/dt = 0 identically (quiescent / shadow / ambient).
                    bool cell_is_active = false;
                    for (const auto& src : stiff_sources) {
                        if (src && src->isStiff()) {
                            if (src->isActive(state.registry(), y.data())) {
                                cell_is_active = true;
                                break;
                            }
                        }
                    }

                    if (!cell_is_active) {
                        if (stats) {
                            stats->num_cells_skipped++;
                        }
                        // Fast-path: y(t + dt) = y(t). Skip CVODE solve for invariant state.
                        continue;
                    }

                    // Tier 2: if the summed rates vanish identically (an exact test, no threshold), the cell is in
                    // equilibrium of the stiff sources and y(t + dt) = y(t)
                    std::vector<Real> dydt(neq, 0.0);
                    evaluateStiffRates(state.registry(), stiff_sources, m_electrons, y.data(), dydt.data(), time, neq);
                    bool any_rate = false;
                    for (int v = 0; v < neq; ++v) {
                        if (dydt[v] != 0.0) { any_rate = true; break; }
                    }

                    if (!any_rate) {
                        if (stats) {
                            stats->num_cells_skipped++;
                        }
                        continue;
                    }

                    if (stats) {
                        stats->num_cells_active++;
                    }

                    const std::vector<Real> atol = cellAbsTolerances(y.data(), num_sp, has_ee, m_atol_frac, m_rtol);

                    // Explicit Heun-Euler pre-step with the CVODE tolerances (tulip.ode_optimise): accepted cells skip CVODE
                    if (m_explicit_prestep &&
                        explicitHeunStep(state.registry(), stiff_sources, m_electrons, y, dydt, atol, m_rtol, dt, time, has_ee)) {
                        if (stats) stats->num_cells_explicit++;
                    } else {
                        if (m_jac_reuse) {
                            const int g = (i >= 0) ? i / jac_group : -((-i + jac_group - 1) / jac_group);
                            if (!have_group || k != last_k || j != last_j || g != last_g) {
                                if (m_ws) m_ws->jac.valid = false;
                                last_k = k; last_j = j; last_g = g; have_group = true;
                            }
                        }
                        // Implicit integration over dt; on failure from the initial state again in 4, then 16 sub-intervals
                        const std::vector<Real> y0 = y;
                        bool success = solveCell(y.data(), neq, dt, state.registry(), stiff_sources, m_rtol, atol, m_max_steps,
                                                 stats, m_electrons, time);
                        for (int nsub : {4, 16}) {
                            if (success) break;
                            y = y0;
                            success = true;
                            for (int n = 0; n < nsub && success; ++n) {
                                success = solveCell(y.data(), neq, dt / nsub, state.registry(), stiff_sources, m_rtol, atol,
                                                    m_max_steps, stats, m_electrons, time + n * (dt / nsub));
                            }
                            if (success && stats) stats->num_cells_retried++;
                        }
                        if (!success) {
                            std::ostringstream msg;
                            msg << std::setprecision(17) << "SundialsOdeSolver: CVODE failed to integrate the stiff sources of cell ("
                                << i << "," << j << "," << k << ") on level " << lev << " over dt = " << dt
                                << " (also in 4 and 16 sub-intervals); initial state y =";
                            for (int v = 0; v < neq; ++v) msg << " " << y0[v];
                            msg << ".\n" << describeFailedCell(state.registry(), stiff_sources, y0.data());
                            {
                                // the neighbourhood of the failed cell (the state the stiff step started from where the cell
                                // has not been integrated yet): a failure caused by a neighbour's face pressure or flux shows
                                // there, not in the failed cell
                                const std::string fname = "cvode_failure_neighbourhood." + std::to_string(amrex::ParallelDescriptor::MyProc()) + ".txt";
                                std::ofstream nb(fname);
                                nb << std::setprecision(6) << "# level " << lev << " failed cell (" << i << "," << j << "," << k << ") t = " << time
                                   << " dt = " << dt << "\n# di dj dk valid species rho vx vy vz E-ke\n";
                                const amrex::Box vbx = mfi.validbox();
                                for (int dk = -2; dk <= 2; ++dk) for (int dj = -2; dj <= 2; ++dj) for (int di = -2; di <= 2; ++di) {
                                    const int a = i + di, b = j + dj, c = k + dk;
                                    if (!species_arr[0].contains(a, b, c)) continue;
                                    const int valid = vbx.contains(amrex::IntVect(AMREX_D_DECL(a, b, c))) ? 1 : 0;
                                    for (int s = 0; s < num_sp; ++s) {
                                        const Real r = species_arr[s](a, b, c, D_INDEX);
                                        const Real mx = species_arr[s](a, b, c, MX_INDEX), my = species_arr[s](a, b, c, MY_INDEX),
                                                   mz = species_arr[s](a, b, c, MZ_INDEX);
                                        const Real ke = (r > 0.0) ? 0.5 * (mx * mx + my * my + mz * mz) / r : Real(0.0);
                                        nb << di << " " << dj << " " << dk << " " << valid << " " << state.registry().getSpecies(s).name << " " << r
                                           << " " << ((r > 0.0) ? mx / r : 0.0) << " " << ((r > 0.0) ? my / r : 0.0) << " "
                                           << ((r > 0.0) ? mz / r : 0.0) << " " << species_arr[s](a, b, c, ENG_INDEX) - ke << "\n";
                                    }
                                }
                                msg << "  neighbourhood (+-2 cells, all species) written to " << fname << "\n";
                            }
                            msg << "Tolerances are rarely the cause (a failure that persists in 16 sub-intervals is a property of the "
                                   "state or of the frozen forces): look first at a species marked above, and at the boundaries and "
                                   "the setup near this cell; tulip.cvode_rtol / cvode_atol_frac / cvode_max_steps only if nothing is.";
                            amrex::Abort(msg.str());
                        }
                    }

                    // Unpack the solution into the MultiFab arrays
                    for (int s = 0; s < num_sp; ++s) {
                        const int base = s * NUM_ODE_VARS;
                        {   // dual energy: the internal energy changes by the change of the total energy minus that of the kinetic energy
                            auto kin = [](const Real* q) { return (q[D_INDEX] > 0.0) ? 0.5 * (q[MX_INDEX] * q[MX_INDEX] + q[MY_INDEX] * q[MY_INDEX] + q[MZ_INDEX] * q[MZ_INDEX]) / q[D_INDEX] : Real(0.0); };
                            const Real* q1 = &y[base];
                            const Real dE = (y[base + ENG_INDEX] + e_offset[s]) - species_arr[s](i, j, k, ENG_INDEX);
                            const Real k0 = (species_arr[s](i, j, k, D_INDEX) > 0.0)
                                ? 0.5 * (species_arr[s](i, j, k, MX_INDEX) * species_arr[s](i, j, k, MX_INDEX) + species_arr[s](i, j, k, MY_INDEX) * species_arr[s](i, j, k, MY_INDEX) + species_arr[s](i, j, k, MZ_INDEX) * species_arr[s](i, j, k, MZ_INDEX)) / species_arr[s](i, j, k, D_INDEX)
                                : Real(0.0);
                            const Real de = dE - (kin(q1) - k0);
                            species_arr[s](i, j, k, DUAL_INDEX) = amrex::max(species_arr[s](i, j, k, DUAL_INDEX) + de, Real(0.0));
                        }
                        species_arr[s](i, j, k, D_INDEX)   = y[base + D_INDEX];
                        species_arr[s](i, j, k, MX_INDEX)  = y[base + MX_INDEX];
                        species_arr[s](i, j, k, MY_INDEX)  = y[base + MY_INDEX];
                        species_arr[s](i, j, k, MZ_INDEX)  = y[base + MZ_INDEX];
                        species_arr[s](i, j, k, ENG_INDEX) = y[base + ENG_INDEX] + e_offset[s];   // conserved: the change of E' only
                    }
                    mag_arr(i, j, k, BX_INDEX)  = y[mag_base + BX_INDEX];
                    mag_arr(i, j, k, BY_INDEX)  = y[mag_base + BY_INDEX];
                    mag_arr(i, j, k, BZ_INDEX)  = y[mag_base + BZ_INDEX];
                    mag_arr(i, j, k, PSI_INDEX) = y[mag_base + PSI_INDEX];
                    if (has_ee) {
                        // back to the entropy density with the n_e of the cell after the integration
                        const Real n_e1 = StateVectorView(y.data(), num_sp).getElectronDensity(state.registry());
                        ee_arr(i, j, k, 0) = electronEntropyFromEnergy(y[ee_base], n_e1, gamma_e);
                    }
                }
            }
        }
    }
}

} // namespace Tulip
