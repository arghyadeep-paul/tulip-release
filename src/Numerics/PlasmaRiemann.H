#ifndef TULIP_PLASMA_RIEMANN_H
#define TULIP_PLASMA_RIEMANN_H

#pragma once

/**
 * @file PlasmaRiemann.H
 * @brief HLL Riemann solvers of the split multi-fluid GLM-MHD formulation (default build).
 *
 * Formulation (user guide, chapters "The Physical Model" and "Numerical Methods"):
 *   - Every species (charged or neutral) carries ONLY hydrodynamic variables
 *     (rho_s, rho_s u_s, E_s = e_s + rho_s u_s^2 / 2). Magnetic energy belongs to the field.
 *   - All charged species are coupled to ONE magnetic field. The field is frozen into the
 *     charge-weighted ion ("plasma") velocity u_+ = sum_s (Z_s rho_s/m_s) u_s / sum_s (Z_s rho_s/m_s).
 *   - The bulk plasma Riemann problem (this file, `PlasmaRiemann::solve`) uses the total ion
 *     mass density rho_b = sum_s rho_s, u_+, p_b = sum_s p_s and the field B = B0 + B1. It returns
 *       * the induction + Dedner GLM flux of (B1, psi),
 *       * the momentum flux of the Maxwell stress M (split form of Tanaka 1994 when B0 != 0),
 *       * the flux of magnetic energy B1^2/2 (Poynting flux, including the dissipative HLL term),
 *       * the plasma fast-magnetosonic speeds on both sides of the face.
 *   - Each species gets a purely hydrodynamic HLL flux (`PlasmaRiemann::speciesFlux`) whose
 *     signal speeds use the plasma fast speed for charged species (acoustic speed for neutrals).
 *   - The Maxwell stress is distributed to the ion species as a source, f_s (-div M), with
 *     f_s = Z_s n_s / n_e (sum_s f_s = 1), see AmrMultifluidSolver::assembleRHS.
 *
 * Decomposition identity (used by the unit tests): with common signal speeds S_L, S_R, the sum of
 * the species hydrodynamic HLL flux and the Maxwell/Poynting HLL fluxes of this file equals the
 * classical single-fluid GLM-MHD HLL flux (Tanaka B0/B1 split when B0 != 0) exactly.
 *
 * Electron pressure (electron_model = evolved). The electron pressure p_e does NOT enter any flux of this
 * file: it acts as the ambipolar force -f_s grad p_e, a source of the ion momentum equations that the solver
 * assembles from the face value of p_e (AmrMultifluidSolver::computeFaceFluxes, assembleRHS). The only place where
 * p_e enters the Riemann solver is the signal speed: the plasma fast speed c_f of the dissipation terms is
 * built from the ion-acoustic speed c_ia^2 = (gamma_b p_b + gamma_e p_e) / rho_b, so that the numerical
 * dissipation of the HLL fluxes acts on the waves that the ambipolar force supports (`ge_pe_L`, `ge_pe_R`
 * = gamma_e p_e of the two adjacent cells; zero without evolved electrons, which reproduces the fluxes
 * exactly). The electron thermal speed and the electron timescales never enter.
 *
 * References:
 *   Harten, Lax & van Leer (1983), SIAM Rev. 25, 35: the HLL flux.
 *   Davis (1988), SIAM J. Sci. Stat. Comput. 9, 445: signal speeds from the extreme characteristic speeds of both states.
 *   Einfeldt, Munz, Roe & Sjogreen (1991), J. Comput. Phys. 92, 273: positivity of HLL with bounding signal speeds.
 *   Dedner, Kemm, Kroener, Munz, Schnitzer & Wesenberg (2002), J. Comput. Phys. 175, 645: GLM cleaning, exact solution of
 *     the (B_n, psi) subsystem.
 *   Mignone & Tzeferacos (2010), J. Comput. Phys. 229, 2117: the GLM normal field B_n^m used by both sides of the face.
 *   Tanaka (1994), J. Comput. Phys. 111, 381; Powell, Roe, Linde, Gombosi & De Zeeuw (1999), J. Comput. Phys. 154, 284:
 *     the B = B0 + B1 splitting of the Maxwell stress and of the energy.
 *   Glocer, Toth, Ma, et al. (2009), J. Geophys. Res. 114, A12203; Toth, van der Holst, Sokolov, et al. (2012), J. Comput. Phys. 231, 870:
 *     the multi-ion MHD equations whose force on the ions (f_s (J x B - grad p_e)) the split formulation distributes.
 */

#include "src/Core/Types.H"
#include "src/Numerics/RiemannSolver.H"

#include <algorithm>
#include <cmath>

namespace Tulip {

/// Result of the bulk plasma Riemann solve on one cell face.
struct PlasmaFaceResult {
    Real flux_B[4]{0.0, 0.0, 0.0, 0.0}; ///< Fluxes of Bx, By, Bz (B1) and psi
    Real maxwell[3]{0.0, 0.0, 0.0};     ///< x, y, z momentum flux of the Maxwell stress
    Real poynting{0.0};                 ///< Flux of magnetic energy density B1^2/2
    Real cf_L{0.0};                     ///< Plasma fast magnetosonic speed, left state
    Real cf_R{0.0};                     ///< Plasma fast magnetosonic speed, right state
};

class PlasmaRiemann {
public:
    /// Fast magnetosonic speed c_f = sqrt(0.5 (a^2 + vA^2 + sqrt((a^2+vA^2)^2 - 4 a^2 vAn^2)))
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    static Real fastMagnetosonicSpeed(Real a, Real vA2, Real vAn2) {
        Real a2 = a * a;
        Real sum = a2 + vA2;
        Real disc = amrex::max(Real(0.0), sum * sum - 4.0 * a2 * vAn2);
        return std::sqrt(0.5 * (sum + std::sqrt(disc)));
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    static Real normal(Real x, Real y, Real z, Direction dir) {
        return (dir == Direction::X) ? x : ((dir == Direction::Y) ? y : z);
    }

    /**
     * @brief HLL solution of the bulk plasma Riemann problem on one face.
     *
     * @param left, right   Bulk plasma primitive states: rho = sum_s rho_s, (vx,vy,vz) = u_+,
     *                      pressure = sum_s p_s (ions only).
     * @param gamma_L, gamma_R  Effective adiabatic index of the bulk state (sum_s gamma_s p_s / p_b).
     * @param mag_left, mag_right  Reconstructed evolved field B1 (equal to the total field if B0 = 0) and psi.
     * @param dir           Face normal direction.
     * @param ch_speed      Dedner GLM cleaning speed c_h.
     * @param B0            Static background field at the face (zero when splitting is disabled).
     * @param ge_pe_L, ge_pe_R  gamma_e * p_e of the cells left/right of the face (0 without evolved electrons);
     *                      added to gamma_b p_b in the sound speed of the signal-speed estimate only.
     * @param rho_w_L, rho_w_R, gp_w_L, gp_w_R  Lorentz split (tulip.lorentz_split): mass density of all species and
     *                      sum_s gamma_s p_s + gamma_e p_e of the cells left/right of the face. If rho_w > 0 the fast speed of
     *                      the signal-speed estimate is that of the coupled gas, a^2 = gp_w / rho_w, v_A^2 = B^2 / rho_w (the
     *                      Lorentz force of the fluid step acts on all species by mass); 0 (default): the ions alone.
     * @param cleaning_energy_flux  tulip.glm_energy = conserved: the energy flux (poynting) gets psi* B1n*, the energy flux of
     *                      the cleaning energy psi^2 / (2 c_h^2) + B1n^2 / 2 of the linear GLM system, evaluated with the face
     *                      states (B1m, psim) of its exact Riemann solution; false (default): no such term.
     */
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    static PlasmaFaceResult solve(const SpeciesPrimitiveState& left,
                                  const SpeciesPrimitiveState& right,
                                  Real gamma_L, Real gamma_R,
                                  const MagneticState& mag_left,
                                  const MagneticState& mag_right,
                                  Direction dir, Real ch_speed,
                                  const Vector3& B0,
                                  Real ge_pe_L = Real(0.0), Real ge_pe_R = Real(0.0),
                                  Real rho_w_L = Real(0.0), Real rho_w_R = Real(0.0),
                                  Real gp_w_L = Real(0.0), Real gp_w_R = Real(0.0),
                                  bool cleaning_energy_flux = false) {
        PlasmaFaceResult res;
        const Real ch = ch_speed;
        const Real inv_ch = (ch > 0.0) ? Real(1.0) / ch : Real(0.0); // exact 2x2 GLM solution; ch = 0: no cleaning

        const Real un_L = normal(left.vx, left.vy, left.vz, dir);
        const Real un_R = normal(right.vx, right.vy, right.vz, dir);
        const Real B1n_L = normal(mag_left.Bx, mag_left.By, mag_left.Bz, dir);
        const Real B1n_R = normal(mag_right.Bx, mag_right.By, mag_right.Bz, dir);
        const Real B0n = normal(B0.x, B0.y, B0.z, dir);

        // Exact Dedner GLM 2x2 Riemann solution for the normal field and psi
        const Real dB1 = B1n_R - B1n_L;
        const Real dpsi = mag_right.psi - mag_left.psi;
        const Real B1m = 0.5 * (B1n_L + B1n_R) - 0.5 * inv_ch * dpsi;
        const Real psim = 0.5 * (mag_left.psi + mag_right.psi) - 0.5 * ch * dB1;
        const Real Btot_n = B0n + B1m;

        // Effective states with continuous normal field
        MagneticState mL = mag_left, mR = mag_right;
        if (dir == Direction::X) { mL.Bx = B1m; mR.Bx = B1m; }
        else if (dir == Direction::Y) { mL.By = B1m; mR.By = B1m; }
        else { mL.Bz = B1m; mR.Bz = B1m; }
        mL.psi = psim; mR.psi = psim;

        const Vector3 BtL{B0.x + mL.Bx, B0.y + mL.By, B0.z + mL.Bz};
        const Vector3 BtR{B0.x + mR.Bx, B0.y + mR.By, B0.z + mR.Bz};

        // Plasma fast magnetosonic speeds with the TOTAL field and the total ion mass density
        Real cf_L = 0.0, cf_R = 0.0;
        if (rho_w_L > 0.0) {
            cf_L = fastMagnetosonicSpeed(std::sqrt(gp_w_L / rho_w_L), BtL.norm2() / rho_w_L, Btot_n * Btot_n / rho_w_L);
        } else if (left.rho > 0.0) {
            const Real a = std::sqrt((gamma_L * left.pressure + ge_pe_L) / left.rho);
            cf_L = fastMagnetosonicSpeed(a, BtL.norm2() / left.rho, Btot_n * Btot_n / left.rho);
        }
        if (rho_w_R > 0.0) {
            cf_R = fastMagnetosonicSpeed(std::sqrt(gp_w_R / rho_w_R), BtR.norm2() / rho_w_R, Btot_n * Btot_n / rho_w_R);
        } else if (right.rho > 0.0) {
            const Real a = std::sqrt((gamma_R * right.pressure + ge_pe_R) / right.rho);
            cf_R = fastMagnetosonicSpeed(a, BtR.norm2() / right.rho, Btot_n * Btot_n / right.rho);
        }
        res.cf_L = cf_L;
        res.cf_R = cf_R;

        Real SL = amrex::min(un_L - cf_L, un_R - cf_R);
        Real SR = amrex::max(un_L + cf_L, un_R + cf_R);

        // Physical fluxes on each side
        Real FB_L[3], FB_R[3], M_L[3], M_R[3];
        Real P_L, P_R;
        physicalFluxes(left, mL, BtL, B0, B1m, Btot_n, dir, FB_L, M_L, P_L);
        physicalFluxes(right, mR, BtR, B0, B1m, Btot_n, dir, FB_R, M_R, P_R);

        const Real E1_L = 0.5 * mL.B2();   // magnetic energy B1^2/2 of the effective states
        const Real E1_R = 0.5 * mR.B2();

        if (SL >= 0.0) {
            for (int c = 0; c < 3; ++c) { res.flux_B[c] = FB_L[c]; res.maxwell[c] = M_L[c]; }
            res.poynting = P_L;
        } else if (SR <= 0.0) {
            for (int c = 0; c < 3; ++c) { res.flux_B[c] = FB_R[c]; res.maxwell[c] = M_R[c]; }
            res.poynting = P_R;
        } else {
            const Real inv_dS = 1.0 / (SR - SL); // SL < 0 < SR in this branch
            const Real sl_sr = SL * SR;
            const Real dBt[3] = {mR.Bx - mL.Bx, mR.By - mL.By, mR.Bz - mL.Bz};
            for (int c = 0; c < 3; ++c) {
                res.flux_B[c] = (SR * FB_L[c] - SL * FB_R[c] + sl_sr * dBt[c]) * inv_dS;
                res.maxwell[c] = (SR * M_L[c] - SL * M_R[c]) * inv_dS;
            }
            res.poynting = (SR * P_L - SL * P_R + sl_sr * (E1_R - E1_L)) * inv_dS;
        }

        // Exact GLM fluxes of the normal field component and psi
        const int n = (dir == Direction::X) ? 0 : ((dir == Direction::Y) ? 1 : 2);
        res.flux_B[n] = psim;
        res.flux_B[3] = ch * ch * B1m;
        if (cleaning_energy_flux) res.poynting += psim * B1m;
        return res;
    }

    /**
     * @brief Purely hydrodynamic HLL flux of one species (mass, momentum, hydrodynamic energy).
     *
     * @param plasma_cf_L, plasma_cf_R  Plasma fast speeds from `solve` (used only if `charged`).
     * Signal speeds: S_L = min(u_L - c_L, u_R - c_R), S_R = max(u_L + c_L, u_R + c_R) with
     * c = max(a_s, c_f,plasma) for charged species and c = a_s for neutrals.
     */
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    static SpeciesFlux speciesFlux(Real gamma, bool charged,
                                   const SpeciesPrimitiveState& left,
                                   const SpeciesPrimitiveState& right,
                                   Direction dir, Real plasma_cf_L, Real plasma_cf_R,
                                   Real gas_c_L = 0.0, Real gas_c_R = 0.0) {
        const Real gm1 = gamma - 1.0; // gamma > 1 is verified at start-up
        const Real rhoL = left.rho;
        const Real rhoR = right.rho;
        const Real pL = left.pressure;
        const Real pR = right.pressure;

        const Real un_L = normal(left.vx, left.vy, left.vz, dir);
        const Real un_R = normal(right.vx, right.vy, right.vz, dir);

        Real cL = 0.0, cR = 0.0;
        if (rhoL > 0.0) {
            cL = std::sqrt(gamma * pL / rhoL);
            if (charged) cL = amrex::max(cL, plasma_cf_L);
        }
        if (rhoR > 0.0) {
            cR = std::sqrt(gamma * pR / rhoR);
            if (charged) cR = amrex::max(cR, plasma_cf_R);
        }
        // pressure split: the sound speed of the coupled gas, sqrt(sum_s gamma_s p_s / rho), as a lower bound (0 otherwise)
        cL = amrex::max(cL, gas_c_L);
        cR = amrex::max(cR, gas_c_R);

        const Real SL = amrex::min(un_L - cL, un_R - cR);
        const Real SR = amrex::max(un_L + cL, un_R + cR);

        const Real UL[5] = {rhoL, rhoL * left.vx, rhoL * left.vy, rhoL * left.vz,
                            pL / gm1 + 0.5 * rhoL * (left.vx * left.vx + left.vy * left.vy + left.vz * left.vz)};
        const Real UR[5] = {rhoR, rhoR * right.vx, rhoR * right.vy, rhoR * right.vz,
                            pR / gm1 + 0.5 * rhoR * (right.vx * right.vx + right.vy * right.vy + right.vz * right.vz)};
        Real FL[5], FR[5];
        hydroFlux(UL, pL, un_L, dir, FL);
        hydroFlux(UR, pR, un_R, dir, FR);

        Real F[5];
        Real P, Dm = 0.0;
        if (SL >= 0.0) {
            for (int c = 0; c < 5; ++c) F[c] = FL[c];
            P = pL;
        } else if (SR <= 0.0) {
            for (int c = 0; c < 5; ++c) F[c] = FR[c];
            P = pR;
        } else {
            const Real inv_dS = 1.0 / (SR - SL); // SL < 0 < SR in this branch
            const Real sl_sr = SL * SR;
            for (int c = 0; c < 5; ++c) {
                F[c] = (SR * FL[c] - SL * FR[c] + sl_sr * (UR[c] - UL[c])) * inv_dS;
            }
            P = (SR * pL - SL * pR) * inv_dS;
            Dm = sl_sr * (UR[0] - UL[0]) * inv_dS;
        }
        SpeciesFlux out;
        out.face_pressure = P;
        out.mass_diss = Dm;
        out.mass_flux = F[0];
        out.mom_x_flux = F[1];
        out.mom_y_flux = F[2];
        out.mom_z_flux = F[3];
        out.energy_flux = F[4];
        return out;
    }

private:
    /// Euler flux of (rho, rho u, E) along `dir`
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    static void hydroFlux(const Real U[5], Real p, Real un, Direction dir, Real F[5]) {
        F[0] = U[0] * un;
        F[1] = U[1] * un;
        F[2] = U[2] * un;
        F[3] = U[3] * un;
        const int n = (dir == Direction::X) ? 1 : ((dir == Direction::Y) ? 2 : 3);
        F[n] += p;
        F[4] = (U[4] + p) * un;
    }

    /// Induction, Maxwell-stress and Poynting fluxes of one side (effective field B1*, total Btot)
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    static void physicalFluxes(const SpeciesPrimitiveState& u, const MagneticState& B1,
                               const Vector3& Btot, const Vector3& B0, Real B1n, Real Btot_n,
                               Direction dir, Real FB[3], Real M[3], Real& P) {
        const Real un = normal(u.vx, u.vy, u.vz, dir);
        const Real v[3] = {u.vx, u.vy, u.vz};
        const Real Bt[3] = {Btot.x, Btot.y, Btot.z};
        const Real b1[3] = {B1.Bx, B1.By, B1.Bz};
        const Real b0[3] = {B0.x, B0.y, B0.z};
        const int n = (dir == Direction::X) ? 0 : ((dir == Direction::Y) ? 1 : 2);

        // Induction: F(B_i) = u_n Btot_i - Btot_n u_i  (i != n); the normal component is set by GLM
        for (int c = 0; c < 3; ++c) FB[c] = (c == n) ? 0.0 : (un * Bt[c] - Btot_n * v[c]);

        // Maxwell stress (Tanaka split): M_i = (B1^2/2 + B0.B1) delta_in - [Btot_n B1_i + B1_n B0_i]
        const Real B0dotB1 = b0[0] * b1[0] + b0[1] * b1[1] + b0[2] * b1[2];
        const Real p_mag = 0.5 * B1.B2() + B0dotB1;
        for (int c = 0; c < 3; ++c) {
            M[c] = ((c == n) ? p_mag : 0.0) - (Btot_n * b1[c] + B1n * b0[c]);
        }

        // Flux of B1^2/2: (B1^2 + B0.B1) u_n - Btot_n (u . B1)
        const Real udotB1 = v[0] * b1[0] + v[1] * b1[1] + v[2] * b1[2];
        P = (B1.B2() + B0dotB1) * un - Btot_n * udotB1;
    }
};

} // namespace Tulip

#endif // TULIP_PLASMA_RIEMANN_H
