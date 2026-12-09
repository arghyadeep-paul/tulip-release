#ifndef TULIP_HLL_SOLVER_BACKGROUND_FIELD_H
#define TULIP_HLL_SOLVER_BACKGROUND_FIELD_H

/**
 * @file HLLSolverBackgroundField.H
 * @brief Harten-Lax-van Leer (HLL) Riemann solver with static background magnetic field splitting
 *        (B = B0 + B1) for multi-fluid MHD and Dedner GLM divergence cleaning.
 * 
 * Based on the background field splitting formulation of:
 * - Tanaka (1994, JCP)
 * - Powell et al. (1999, JCP)
 * - Miyoshi, Kusano, & Inoue (2010, JCP)
 * - PLUTO code (Mignone et al., BACKGROUND_FIELD == YES)
 * 
 * Mathematical Formulation:
 * 1. Magnetic Field Decomposition:
 *    B(x, t) = B0(x) + B1(x, t)
 *    where B0 is a static, curl-free (J0 = 0) and divergence-free (div B0 = 0) background field.
 * 2. Evolved Energy Density (omits B0^2 / 2 to preserve numerical stability in low-beta regimes):
 *    E1 = p / (gamma - 1) + 0.5 * rho * u^2 + 0.5 * fs * B1^2
 *    Thermal pressure recovery is well-conditioned:
 *    p = (gamma - 1) * (E1 - 0.5 * rho * u^2 - 0.5 * fs * B1^2)
 * 3. Total Magnetic Pressure:
 *    ptot = p + fs * (0.5 * B1^2 + B0 . B1)
 * 4. Momentum Flux along normal direction n (div(B0 B0 - 0.5 B0^2 I) = 0 vanishes identically):
 *    F_m = rho * u_n * u + ptot * n - fs * [ (B1_n + B0_n) * B1 + B1_n * B0 ]
 * 5. Energy Flux:
 *    F_E = (E1 + ptot) * u_n - fs * (B1_n + B0_n) * (u . B1)
 * 6. Induction Flux for perturbation field B1:
 *    F(B1_t) = u_n * (B1_t + B0_t) - (B1_n + B0_n) * u_t
 * 7. Dedner GLM cleaning couples strictly to perturbation field B1:
 *    F(B1_n) = psi*,  F(psi) = ch^2 * B1_n*
 * 8. Physical wave speeds (fast magnetosonic and Alfven) are evaluated using the TOTAL field B = B0 + B1.
 * 9. Multi-Fluid Separation:
 *    - Neutrals (fs = 0): pure Euler hydrodynamics, completely decoupled from B0 and B1.
 *    - Charged ions (fs > 0): partitioned cross-stress and Poynting flux such that sum(fs) = 1.0.
 */

#include "src/Numerics/RiemannSolver.H"
#include <algorithm>
#include <cmath>

namespace Tulip {

/**
 * @class HLLSolverBackgroundField
 * @brief HLL approximate Riemann solver for multi-fluid MHD with background magnetic field splitting.
 */
class HLLSolverBackgroundField : public RiemannSolver {
public:
    AMREX_GPU_HOST_DEVICE
    HLLSolverBackgroundField() = default;

    AMREX_GPU_HOST_DEVICE
    virtual ~HLLSolverBackgroundField() override = default;

    /// Calculates physical fast magnetosonic wave speed using total magnetic field:
    /// cf = sqrt(0.5 * ((a^2 + vA^2) + sqrt(max(0, (a^2 + vA^2)^2 - 4 * a^2 * vAn^2))))
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    static Real fastMagnetosonicSpeed(Real a, Real vA2, Real vAn2) {
        Real a2 = a * a;
        Real sum = a2 + vA2;
        Real disc = std::max(Real(0.0), sum * sum - 4.0 * a2 * vAn2);
        return std::sqrt(0.5 * (sum + std::sqrt(disc)));
    }

    /// Utility extracting vector component along normal direction (X -> x, Y -> y, Z -> z)
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    static Real getNormalVal(Real x, Real y, Real z, Direction dir) {
        if (dir == Direction::X) return x;
        if (dir == Direction::Y) return y;
        return z;
    }

    /// Utility extracting normal velocity component
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    static Real getNormalVelocity(const SpeciesPrimitiveState& state, Direction dir) {
        return getNormalVal(state.vx, state.vy, state.vz, dir);
    }

    /// Utility extracting normal magnetic field component
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    static Real getNormalBField(const MagneticState& state, Direction dir) {
        return getNormalVal(state.Bx, state.By, state.Bz, dir);
    }

    /// Fully coupled Dedner GLM-MHD HLL Riemann solver with background field B0
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    MHDFlux solveMHDFluxWithB0(
        Real gamma,
        bool is_charged,
        const SpeciesPrimitiveState& left,
        const SpeciesPrimitiveState& right,
        const MagneticState& mag_left,
        const MagneticState& mag_right,
        Direction dir,
        Real ch_speed,
        Real fs_L,
        Real fs_R,
        const EquationOfState* eos,
        const Vector3& B0) const {

        MHDFlux flux;

        // Default fs to 1.0 for charged, 0.0 for neutrals if not specified
        Real eff_fs_L = (fs_L >= 0.0) ? fs_L : (is_charged ? 1.0 : 0.0);
        Real eff_fs_R = (fs_R >= 0.0) ? fs_R : (is_charged ? 1.0 : 0.0);

        Real ch = std::max(ch_speed, Real(1.0e-12));

        // 1. Normal fluid velocities along interface direction dir
        Real un_L = getNormalVelocity(left, dir);
        Real un_R = getNormalVelocity(right, dir);

        // 2. Normal perturbation magnetic field B1_n
        Real B1n_L = getNormalBField(mag_left, dir);
        Real B1n_R = getNormalBField(mag_right, dir);

        // 3. Normal static background magnetic field B0_n
        Real B0n = getNormalVal(B0.x, B0.y, B0.z, dir);

        // 4. Exact 2x2 Riemann solver for hyperbolic Dedner GLM system acting on B1 and psi:
        Real dB1  = B1n_R - B1n_L;
        Real dpsi = mag_right.psi - mag_left.psi;

        Real B1m  = 0.5 * (B1n_L + B1n_R) - 0.5 / ch * dpsi;
        Real psim = 0.5 * (mag_left.psi + mag_right.psi) - 0.5 * ch * dB1;

        // Total continuous normal magnetic field at interface
        Real Bm_tot = B0n + B1m;

        // Form effective left and right perturbation magnetic states with continuous normal B1m
        MagneticState m_star_L = mag_left;
        MagneticState m_star_R = mag_right;
        if (dir == Direction::X) {
            m_star_L.Bx = B1m; m_star_R.Bx = B1m;
        } else if (dir == Direction::Y) {
            m_star_L.By = B1m; m_star_R.By = B1m;
        } else {
            m_star_L.Bz = B1m; m_star_R.Bz = B1m;
        }
        m_star_L.psi = psim;
        m_star_R.psi = psim;

        // Total magnetic field states: B_tot = B0 + B1
        Vector3 Btot_L{B0.x + m_star_L.Bx, B0.y + m_star_L.By, B0.z + m_star_L.Bz};
        Vector3 Btot_R{B0.x + m_star_R.Bx, B0.y + m_star_R.By, B0.z + m_star_R.Bz};
        Real B2_tot_L = Btot_L.x * Btot_L.x + Btot_L.y * Btot_L.y + Btot_L.z * Btot_L.z;
        Real B2_tot_R = Btot_R.x * Btot_R.x + Btot_R.y * Btot_R.y + Btot_R.z * Btot_R.z;

        // Perturbation field magnitudes for conserved energy
        Real B1_2_L = m_star_L.B2();
        Real B1_2_R = m_star_R.B2();

        // 5. Physical fast magnetosonic wave speeds using TOTAL magnetic field:
        Real a_L = 0.0, a_R = 0.0;
        Real cf_L = 0.0, cf_R = 0.0;
        if (left.rho > 0.0) {
            Real p_L = std::max(left.pressure, Real(0.0));
            a_L = eos ? eos->soundSpeed(left.rho, p_L) : std::sqrt(gamma * p_L / left.rho);
            Real vA2_L  = (eff_fs_L > 0.0) ? (eff_fs_L * B2_tot_L / left.rho) : 0.0;
            Real vAn2_L = (eff_fs_L > 0.0) ? (eff_fs_L * Bm_tot * Bm_tot / left.rho) : 0.0;
            cf_L = (eff_fs_L > 0.0) ? fastMagnetosonicSpeed(a_L, vA2_L, vAn2_L) : a_L;
        }
        if (right.rho > 0.0) {
            Real p_R = std::max(right.pressure, Real(0.0));
            a_R = eos ? eos->soundSpeed(right.rho, p_R) : std::sqrt(gamma * p_R / right.rho);
            Real vA2_R  = (eff_fs_R > 0.0) ? (eff_fs_R * B2_tot_R / right.rho) : 0.0;
            Real vAn2_R = (eff_fs_R > 0.0) ? (eff_fs_R * Bm_tot * Bm_tot / right.rho) : 0.0;
            cf_R = (eff_fs_R > 0.0) ? fastMagnetosonicSpeed(a_R, vA2_R, vAn2_R) : a_R;
        }

        // HLL outermost wave signal speeds (Davis 1988 estimate)
        Real SL = std::min(un_L - cf_L, un_R - cf_R);
        Real SR = std::max(un_L + cf_L, un_R + cf_R);

        // 6. Conserved perturbation states U1_L and U1_R (storing 0.5 * fs * B1^2, omitting B0^2 / 2)
        SpeciesConservedState UL, UR;
        UL.rho = std::max(left.rho, Real(0.0));
        UL.mx  = UL.rho * left.vx;
        UL.my  = UL.rho * left.vy;
        UL.mz  = UL.rho * left.vz;
        Real p_L = std::max(left.pressure, Real(0.0));
        Real e_int_L = (gamma > 1.0 && UL.rho > 0.0) ? (p_L / (gamma - 1.0)) : 0.0;
        Real E_kin_L = 0.5 * UL.rho * (left.vx * left.vx + left.vy * left.vy + left.vz * left.vz);
        UL.energy = e_int_L + E_kin_L + ((eff_fs_L > 0.0) ? (eff_fs_L * 0.5 * B1_2_L) : 0.0);

        UR.rho = std::max(right.rho, Real(0.0));
        UR.mx  = UR.rho * right.vx;
        UR.my  = UR.rho * right.vy;
        UR.mz  = UR.rho * right.vz;
        Real p_R = std::max(right.pressure, Real(0.0));
        Real e_int_R = (gamma > 1.0 && UR.rho > 0.0) ? (p_R / (gamma - 1.0)) : 0.0;
        Real E_kin_R = 0.5 * UR.rho * (right.vx * right.vx + right.vy * right.vy + right.vz * right.vz);
        UR.energy = e_int_R + E_kin_R + ((eff_fs_R > 0.0) ? (eff_fs_R * 0.5 * B1_2_R) : 0.0);

        // 7. Physical nonlinear flux evaluation with background field splitting
        SpeciesFlux sp_FL = computeSpeciesPhysicalFluxWithB0(left, UL, m_star_L, dir, eff_fs_L, B0);
        SpeciesFlux sp_FR = computeSpeciesPhysicalFluxWithB0(right, UR, m_star_R, dir, eff_fs_R, B0);

        MagneticFlux mag_FL = computeMagneticPhysicalFluxWithB0(left, m_star_L, dir, ch, B0);
        MagneticFlux mag_FR = computeMagneticPhysicalFluxWithB0(right, m_star_R, dir, ch, B0);

        // 8. HLL Riemann state averaging
        Real dS = SR - SL;
        if (dS <= Real(1.0e-12)) {
            dS = Real(1.0e-12);
            SR = SL + dS;
        }

        if (SL >= 0.0) {
            flux.species = sp_FL;
            flux.magnetic = mag_FL;
        } else if (SR <= 0.0) {
            flux.species = sp_FR;
            flux.magnetic = mag_FR;
        } else {
            Real inv_dS = 1.0 / dS;
            Real sl_sr  = SL * SR;

            // Fluid species HLL intermediate state fluxes
            flux.species.mass_flux   = (SR * sp_FL.mass_flux   - SL * sp_FR.mass_flux   + sl_sr * (UR.rho - UL.rho)) * inv_dS;
            flux.species.mom_x_flux  = (SR * sp_FL.mom_x_flux  - SL * sp_FR.mom_x_flux  + sl_sr * (UR.mx - UL.mx)) * inv_dS;
            flux.species.mom_y_flux  = (SR * sp_FL.mom_y_flux  - SL * sp_FR.mom_y_flux  + sl_sr * (UR.my - UL.my)) * inv_dS;
            flux.species.mom_z_flux  = (SR * sp_FL.mom_z_flux  - SL * sp_FR.mom_z_flux  + sl_sr * (UR.mz - UL.mz)) * inv_dS;
            flux.species.energy_flux = (SR * sp_FL.energy_flux - SL * sp_FR.energy_flux + sl_sr * (UR.energy - UL.energy)) * inv_dS;

            // Magnetic field and Dedner GLM cleaning HLL fluxes
            if (dir == Direction::X) {
                flux.magnetic.Bx_flux  = psim;
                flux.magnetic.By_flux  = (SR * mag_FL.By_flux - SL * mag_FR.By_flux + sl_sr * (m_star_R.By - m_star_L.By)) * inv_dS;
                flux.magnetic.Bz_flux  = (SR * mag_FL.Bz_flux - SL * mag_FR.Bz_flux + sl_sr * (m_star_R.Bz - m_star_L.Bz)) * inv_dS;
                flux.magnetic.psi_flux = ch * ch * B1m;
            } else if (dir == Direction::Y) {
                flux.magnetic.Bx_flux  = (SR * mag_FL.Bx_flux - SL * mag_FR.Bx_flux + sl_sr * (m_star_R.Bx - m_star_L.Bx)) * inv_dS;
                flux.magnetic.By_flux  = psim;
                flux.magnetic.Bz_flux  = (SR * mag_FL.Bz_flux - SL * mag_FR.Bz_flux + sl_sr * (m_star_R.Bz - m_star_L.Bz)) * inv_dS;
                flux.magnetic.psi_flux = ch * ch * B1m;
            } else {
                flux.magnetic.Bx_flux  = (SR * mag_FL.Bx_flux - SL * mag_FR.Bx_flux + sl_sr * (m_star_R.Bx - m_star_L.Bx)) * inv_dS;
                flux.magnetic.By_flux  = (SR * mag_FL.By_flux - SL * mag_FR.By_flux + sl_sr * (m_star_R.By - m_star_L.By)) * inv_dS;
                flux.magnetic.Bz_flux  = psim;
                flux.magnetic.psi_flux = ch * ch * B1m;
            }
        }

        return flux;
    }

    /// Evaluates physical species flux vector F(U) with background field splitting
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    static SpeciesFlux computeSpeciesPhysicalFluxWithB0(
        const SpeciesPrimitiveState& prim,
        const SpeciesConservedState& cons,
        const MagneticState& mag,
        Direction dir,
        Real fs,
        const Vector3& B0) {

        SpeciesFlux F;
        Real un = getNormalVelocity(prim, dir);
        F.mass_flux = cons.rho * un;

        if (fs > 0.0) {
            // Normal components of B1 and B0
            Real B1n = getNormalBField(mag, dir);
            Real B0n = getNormalVal(B0.x, B0.y, B0.z, dir);
            Real Btot_n = B1n + B0n;

            // Cross-product B0 . B1 and perturbation B1^2
            Real B0_dot_B1 = B0.x * mag.Bx + B0.y * mag.By + B0.z * mag.Bz;
            Real B1_sq_half = 0.5 * mag.B2();

            // Total magnetic pressure: ptot = p + fs * (0.5 * B1^2 + B0 . B1)
            Real p_tot = prim.pressure + fs * (B1_sq_half + B0_dot_B1);

            // Momentum fluxes: F_m = rho * u_n * u + ptot * n - fs * [ (B1_n + B0_n) * B1 + B1_n * B0 ]
            if (dir == Direction::X) {
                F.mom_x_flux = cons.mx * prim.vx + p_tot - fs * (Btot_n * mag.Bx + B1n * B0.x);
                F.mom_y_flux = cons.my * prim.vx         - fs * (Btot_n * mag.By + B1n * B0.y);
                F.mom_z_flux = cons.mz * prim.vx         - fs * (Btot_n * mag.Bz + B1n * B0.z);
            } else if (dir == Direction::Y) {
                F.mom_x_flux = cons.mx * prim.vy         - fs * (Btot_n * mag.Bx + B1n * B0.x);
                F.mom_y_flux = cons.my * prim.vy + p_tot - fs * (Btot_n * mag.By + B1n * B0.y);
                F.mom_z_flux = cons.mz * prim.vy         - fs * (Btot_n * mag.Bz + B1n * B0.z);
            } else { // Direction::Z
                F.mom_x_flux = cons.mx * prim.vz         - fs * (Btot_n * mag.Bx + B1n * B0.x);
                F.mom_y_flux = cons.my * prim.vz         - fs * (Btot_n * mag.By + B1n * B0.y);
                F.mom_z_flux = cons.mz * prim.vz + p_tot - fs * (Btot_n * mag.Bz + B1n * B0.z);
            }

            // Energy flux: F_E = (E1 + ptot) * u_n - fs * (B1_n + B0_n) * (u . B1)
            Real u_dot_B1 = prim.vx * mag.Bx + prim.vy * mag.By + prim.vz * mag.Bz;
            F.energy_flux = (cons.energy + p_tot) * un - fs * Btot_n * u_dot_B1;
        } else {
            // Pure hydrodynamic Euler flux for neutrals (no magnetic forces / Poynting flux)
            Real p = prim.pressure;
            if (dir == Direction::X) {
                F.mom_x_flux = cons.mx * prim.vx + p;
                F.mom_y_flux = cons.my * prim.vx;
                F.mom_z_flux = cons.mz * prim.vx;
            } else if (dir == Direction::Y) {
                F.mom_x_flux = cons.mx * prim.vy;
                F.mom_y_flux = cons.my * prim.vy + p;
                F.mom_z_flux = cons.mz * prim.vy;
            } else { // Direction::Z
                F.mom_x_flux = cons.mx * prim.vz;
                F.mom_y_flux = cons.my * prim.vz;
                F.mom_z_flux = cons.mz * prim.vz + p;
            }

            F.energy_flux = (cons.energy + p) * un;
        }

        return F;
    }

    /// Evaluates physical magnetic field induction flux vector F(B1) with background field splitting
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    static MagneticFlux computeMagneticPhysicalFluxWithB0(
        const SpeciesPrimitiveState& prim,
        const MagneticState& mag,
        Direction dir,
        Real ch_speed,
        const Vector3& B0) {

        MagneticFlux F;
        // Total magnetic field B_tot = B0 + B1
        Vector3 Btot{B0.x + mag.Bx, B0.y + mag.By, B0.z + mag.Bz};

        if (dir == Direction::X) {
            F.Bx_flux  = mag.psi;
            F.By_flux  = prim.vx * Btot.y - Btot.x * prim.vy;
            F.Bz_flux  = prim.vx * Btot.z - Btot.x * prim.vz;
            F.psi_flux = ch_speed * ch_speed * mag.Bx;
        } else if (dir == Direction::Y) {
            F.Bx_flux  = prim.vy * Btot.x - Btot.y * prim.vx;
            F.By_flux  = mag.psi;
            F.Bz_flux  = prim.vy * Btot.z - Btot.y * prim.vz;
            F.psi_flux = ch_speed * ch_speed * mag.By;
        } else { // Direction::Z
            F.Bx_flux  = prim.vz * Btot.x - Btot.z * prim.vx;
            F.By_flux  = prim.vz * Btot.y - Btot.z * prim.vy;
            F.Bz_flux  = mag.psi;
            F.psi_flux = ch_speed * ch_speed * mag.Bz;
        }

        return F;
    }

    // Override base class pure virtual methods (defaulting B0 to zero)
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    MHDFlux solveMHDFlux(
        Real gamma,
        bool is_charged,
        const SpeciesPrimitiveState& left,
        const SpeciesPrimitiveState& right,
        const MagneticState& mag_left,
        const MagneticState& mag_right,
        Direction dir,
        Real ch_speed,
        Real fs_L = -1.0,
        Real fs_R = -1.0,
        const EquationOfState* eos = nullptr) const override {
        return solveMHDFluxWithB0(gamma, is_charged, left, right, mag_left, mag_right,
                                  dir, ch_speed, fs_L, fs_R, eos, Vector3{0.0, 0.0, 0.0});
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    SpeciesFlux solveSpeciesFlux(
        Real gamma,
        bool is_charged,
        const SpeciesPrimitiveState& left,
        const SpeciesPrimitiveState& right,
        const MagneticState& mag_left,
        const MagneticState& mag_right,
        Direction dir,
        Real fs_L = -1.0,
        Real fs_R = -1.0,
        const EquationOfState* eos = nullptr) const override {
        return solveMHDFlux(gamma, is_charged, left, right, mag_left, mag_right,
                            dir, 1.0, fs_L, fs_R, eos).species;
    }

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    MagneticFlux solveMagneticFlux(
        const SpeciesPrimitiveState& ion_left,
        const SpeciesPrimitiveState& ion_right,
        const MagneticState& mag_left,
        const MagneticState& mag_right,
        Direction dir,
        Real ch_speed,
        Real gamma = 5.0 / 3.0,
        const Vector3* E_left = nullptr,
        const Vector3* E_right = nullptr) const override {
        amrex::ignore_unused(E_left, E_right);
        MHDFlux mhd = solveMHDFlux(gamma, true, ion_left, ion_right, mag_left, mag_right, dir, ch_speed, 1.0, 1.0);
        return mhd.magnetic;
    }
};

} // namespace Tulip

#endif // TULIP_HLL_SOLVER_BACKGROUND_FIELD_H
