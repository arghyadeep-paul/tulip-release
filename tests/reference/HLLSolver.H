#ifndef TULIP_HLL_SOLVER_H
#define TULIP_HLL_SOLVER_H

/**
 * @file HLLSolver.H
 * @brief Harten-Lax-van Leer (HLL) approximate Riemann solver for multi-fluid MHD and Dedner GLM cleaning.
 * 
 * Implements:
 * 1. Physical fast magnetosonic wave speed:
 *    \f[ c_f = \sqrt{\frac{1}{2}\left(a^2 + v_A^2 + \sqrt{(a^2 + v_A^2)^2 - 4 a^2 v_{An}^2}\right)} \f]
 * 2. HLL signal speeds: \f$ S_L = \min(u_{n,L} - c_{f,L}, u_{n,R} - c_{f,R}) \f$, \f$ S_R = \max(u_{n,L} + c_{f,L}, u_{n,R} + c_{f,R}) \f$.
 * 3. HLL interface flux formula:
 *    \f[ F^{\text{HLL}} = \frac{S_R F_L - S_L F_R + S_L S_R (U_R - U_L)}{S_R - S_L} \f]
 * 4. Hybrid Dedner GLM approach: HLL solver for transverse magnetic induction, combined with exact
 *    Dedner GLM 2x2 Riemann solution for interface normal magnetic field \f$ B_n \f$ and divergence cleaning scalar \f$ \psi \f$:
 *    \f[ \psi^* = \frac{1}{2}(\psi_L + \psi_R) - \frac{c_h}{2}(B_{n,R} - B_{n,L}) \f]
 *    \f[ B_n^* = \frac{1}{2}(B_{n,L} + B_{n,R}) - \frac{1}{2 c_h}(\psi_R - \psi_L) \f]
 *    \f[ F_{B_n} = \psi^*, \quad F_{\psi} = c_h^2 B_n^* \f]
 * 5. Magnetic energy global coupling: only charged species couple to the magnetic field and include
 *    \f$ \frac{1}{2} B^2 \f$ in their total energy to avoid double-counting across species.
 */

#include "src/Numerics/RiemannSolver.H"
#include <algorithm>
#include <cmath>

namespace Tulip {

/**
 * @class HLLSolver
 * @brief HLL approximate Riemann solver for fluid species and Dedner GLM magnetic fields.
 */
class HLLSolver : public RiemannSolver {
public:
    AMREX_GPU_HOST_DEVICE
    HLLSolver() = default;

    AMREX_GPU_HOST_DEVICE
    virtual ~HLLSolver() override = default;

    /// Calculates physical fast magnetosonic wave speed:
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
    static Real getNormalVelocity(const SpeciesPrimitiveState& prim, Direction dir) {
        return getNormalVal(prim.vx, prim.vy, prim.vz, dir);
    }

    /// Utility extracting normal magnetic field component
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    static Real getNormalBField(const MagneticState& mag, Direction dir) {
        return getNormalVal(mag.Bx, mag.By, mag.Bz, dir);
    }

    /// Fully coupled Dedner GLM-MHD HLL Riemann solver (scalar properties overload)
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

        MHDFlux flux;

        // Default fs to 1.0 for charged, 0.0 for neutrals if not specified
        Real eff_fs_L = (fs_L >= 0.0) ? fs_L : (is_charged ? 1.0 : 0.0);
        Real eff_fs_R = (fs_R >= 0.0) ? fs_R : (is_charged ? 1.0 : 0.0);

        Real ch = std::max(ch_speed, Real(1.0e-12));

        // 1. Extract normal fluid flow velocities along interface direction dir
        Real un_L = getNormalVelocity(left, dir);
        Real un_R = getNormalVelocity(right, dir);

        // 2. Extract normal magnetic field components (Bn) along interface direction dir
        Real Bn_L = getNormalBField(mag_left, dir);
        Real Bn_R = getNormalBField(mag_right, dir);

        // 3. Exact 2x2 Riemann solver for hyperbolic Dedner GLM system (Dedner et al. 2002):
        // Solves the linear 2x2 characteristic wave equations:
        //   d B_n / dt + d psi / dn = 0
        //   d psi / dt + c_h^2 * d B_n / dn = - (c_h / c_p)^2 * psi
        // Across the interface, jumps in B_n and psi propagate at speed +/- c_h:
        //   Bm   = 0.5 * (Bn_L + Bn_R) - 0.5 / c_h * (psi_R - psi_L)
        //   psim = 0.5 * (psi_L + psi_R) - 0.5 * c_h * (Bn_R - Bn_L)
        Real dB   = Bn_R - Bn_L;
        Real dpsi = mag_right.psi - mag_left.psi;

        Real Bm   = 0.5 * (Bn_L + Bn_R) - 0.5 / ch * dpsi;
        Real psim = 0.5 * (mag_left.psi + mag_right.psi) - 0.5 * ch * dB;

        // Form effective left and right magnetic states with normal component replaced by continuous Bm
        // This eliminates spurious magnetic monopoles and discontinuous normal stresses at cell faces
        MagneticState m_star_L = mag_left;
        MagneticState m_star_R = mag_right;
        if (dir == Direction::X) {
            m_star_L.Bx = Bm; m_star_R.Bx = Bm;
        } else if (dir == Direction::Y) {
            m_star_L.By = Bm; m_star_R.By = Bm;
        } else {
            m_star_L.Bz = Bm; m_star_R.Bz = Bm;
        }
        m_star_L.psi = psim;
        m_star_R.psi = psim;

        Real B2_L = m_star_L.B2();
        Real B2_R = m_star_R.B2();

        // 4. Acoustic sound speed and physical fast magnetosonic wave speed:
        // c_f = sqrt( 0.5 * ( a^2 + v_A^2 + sqrt((a^2 + v_A^2)^2 - 4 * a^2 * v_An^2) ) )
        Real a_L = 0.0, a_R = 0.0;
        Real cf_L = 0.0, cf_R = 0.0;
        if (left.rho > 0.0) {
            Real p_L = std::max(left.pressure, Real(0.0));
            a_L = eos ? eos->soundSpeed(left.rho, p_L) : std::sqrt(gamma * p_L / left.rho);
            // Effective Alfven speeds using species continuous charge fraction eff_fs
            Real vA2_L = (eff_fs_L > 0.0) ? (eff_fs_L * B2_L / left.rho) : 0.0;
            Real vAn2_L = (eff_fs_L > 0.0) ? (eff_fs_L * Bm * Bm / left.rho) : 0.0;
            cf_L = (eff_fs_L > 0.0) ? fastMagnetosonicSpeed(a_L, vA2_L, vAn2_L) : a_L;
        }
        if (right.rho > 0.0) {
            Real p_R = std::max(right.pressure, Real(0.0));
            a_R = eos ? eos->soundSpeed(right.rho, p_R) : std::sqrt(gamma * p_R / right.rho);
            Real vA2_R = (eff_fs_R > 0.0) ? (eff_fs_R * B2_R / right.rho) : 0.0;
            Real vAn2_R = (eff_fs_R > 0.0) ? (eff_fs_R * Bm * Bm / right.rho) : 0.0;
            cf_R = (eff_fs_R > 0.0) ? fastMagnetosonicSpeed(a_R, vA2_R, vAn2_R) : a_R;
        }

        // HLL outermost wave signal speeds (Davis 1988 estimate)
        Real SL = std::min(un_L - cf_L, un_R - cf_R);
        Real SR = std::max(un_L + cf_L, un_R + cf_R);

        // 5. Conserved states U_L and U_R including partitioned magnetic energy eff_fs * B^2 / 2
        SpeciesConservedState UL, UR;
        UL.rho = std::max(left.rho, Real(0.0));
        UL.mx  = UL.rho * left.vx;
        UL.my  = UL.rho * left.vy;
        UL.mz  = UL.rho * left.vz;
        Real p_L = std::max(left.pressure, Real(0.0));
        Real e_int_L = (gamma > 1.0 && UL.rho > 0.0) ? (p_L / (gamma - 1.0)) : 0.0;
        Real E_kin_L = 0.5 * UL.rho * (left.vx * left.vx + left.vy * left.vy + left.vz * left.vz);
        UL.energy = e_int_L + E_kin_L + ((eff_fs_L > 0.0) ? (eff_fs_L * 0.5 * B2_L) : 0.0);

        UR.rho = std::max(right.rho, Real(0.0));
        UR.mx  = UR.rho * right.vx;
        UR.my  = UR.rho * right.vy;
        UR.mz  = UR.rho * right.vz;
        Real p_R = std::max(right.pressure, Real(0.0));
        Real e_int_R = (gamma > 1.0 && UR.rho > 0.0) ? (p_R / (gamma - 1.0)) : 0.0;
        Real E_kin_R = 0.5 * UR.rho * (right.vx * right.vx + right.vy * right.vy + right.vz * right.vz);
        UR.energy = e_int_R + E_kin_R + ((eff_fs_R > 0.0) ? (eff_fs_R * 0.5 * B2_R) : 0.0);

        // 6. Physical nonlinear flux evaluation F(U_L) and F(U_R)
        SpeciesFlux sp_FL = computeSpeciesPhysicalFlux(left, UL, m_star_L, dir, eff_fs_L);
        SpeciesFlux sp_FR = computeSpeciesPhysicalFlux(right, UR, m_star_R, dir, eff_fs_R);

        MagneticFlux mag_FL = computeMagneticPhysicalFlux(left, m_star_L, dir, ch);
        MagneticFlux mag_FR = computeMagneticPhysicalFlux(right, m_star_R, dir, ch);

        // 7. Standard HLL approximate Riemann flux formula:
        // F^{HLL} = (S_R * F_L - S_L * F_R + S_L * S_R * (U_R - U_L)) / (S_R - S_L)
        if (SL >= 0.0) {
            // Supersonic flow to the right: upwind left state
            flux.species = sp_FL;
            flux.magnetic = mag_FL;
        } else if (SR <= 0.0) {
            // Supersonic flow to the left: upwind right state
            flux.species = sp_FR;
            flux.magnetic = mag_FR;
        } else {
            // Subsonic flow: intermediate state flux blending
            Real denom = SR - SL;
            Real inv_denom = (denom > 1.0e-14) ? (1.0 / denom) : 0.0;
            Real sl_sr = SL * SR;

            flux.species.mass_flux  = (SR * sp_FL.mass_flux  - SL * sp_FR.mass_flux  + sl_sr * (UR.rho - UL.rho)) * inv_denom;
            flux.species.mom_x_flux = (SR * sp_FL.mom_x_flux - SL * sp_FR.mom_x_flux + sl_sr * (UR.mx - UL.mx)) * inv_denom;
            flux.species.mom_y_flux = (SR * sp_FL.mom_y_flux - SL * sp_FR.mom_y_flux + sl_sr * (UR.my - UL.my)) * inv_denom;
            flux.species.mom_z_flux = (SR * sp_FL.mom_z_flux - SL * sp_FR.mom_z_flux + sl_sr * (UR.mz - UL.mz)) * inv_denom;
            flux.species.energy_flux= (SR * sp_FL.energy_flux- SL * sp_FR.energy_flux+ sl_sr * (UR.energy - UL.energy)) * inv_denom;

            flux.magnetic.Bx_flux  = (SR * mag_FL.Bx_flux  - SL * mag_FR.Bx_flux  + sl_sr * (m_star_R.Bx - m_star_L.Bx)) * inv_denom;
            flux.magnetic.By_flux  = (SR * mag_FL.By_flux  - SL * mag_FR.By_flux  + sl_sr * (m_star_R.By - m_star_L.By)) * inv_denom;
            flux.magnetic.Bz_flux  = (SR * mag_FL.Bz_flux  - SL * mag_FR.Bz_flux  + sl_sr * (m_star_R.Bz - m_star_L.Bz)) * inv_denom;
            flux.magnetic.psi_flux = (SR * mag_FL.psi_flux - SL * mag_FR.psi_flux + sl_sr * (m_star_R.psi - m_star_L.psi)) * inv_denom;
        }

        // Apply exact Dedner GLM normal interface fluxes:
        // F(B_n) = psi^*,  F(psi) = c_h^2 * B_n^*
        if (dir == Direction::X) {
            flux.magnetic.Bx_flux  = psim;
            flux.magnetic.psi_flux = ch * ch * Bm;
        } else if (dir == Direction::Y) {
            flux.magnetic.By_flux  = psim;
            flux.magnetic.psi_flux = ch * ch * Bm;
        } else {
            flux.magnetic.Bz_flux  = psim;
            flux.magnetic.psi_flux = ch * ch * Bm;
        }

        return flux;
    }

    /// Fully coupled Dedner GLM-MHD HLL Riemann solver (Species wrapper)
    inline
    MHDFlux solveMHDFlux(
        const Species& species,
        const SpeciesPrimitiveState& left,
        const SpeciesPrimitiveState& right,
        const MagneticState& mag_left,
        const MagneticState& mag_right,
        Direction dir,
        Real ch_speed,
        Real fs_L = -1.0,
        Real fs_R = -1.0) const override {
        Real gamma = species.eos ? species.eos->gamma() : (5.0 / 3.0);
        return solveMHDFlux(gamma, species.is_charged, left, right, mag_left, mag_right, dir, ch_speed, fs_L, fs_R, species.eos.get());
    }

    /// Computes HLL numerical interface flux for a fluid species (scalar properties overload)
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
        MHDFlux mhd = solveMHDFlux(gamma, is_charged, left, right, mag_left, mag_right, dir, 1.0, fs_L, fs_R, eos);
        return mhd.species;
    }

    /// Computes HLL numerical interface flux for a fluid species (calls solveMHDFlux)
    inline
    SpeciesFlux solveSpeciesFlux(
        const Species& species,
        const SpeciesPrimitiveState& left,
        const SpeciesPrimitiveState& right,
        const MagneticState& mag_left,
        const MagneticState& mag_right,
        Direction dir,
        Real fs_L = -1.0,
        Real fs_R = -1.0) const override {
        Real gamma = species.eos ? species.eos->gamma() : (5.0 / 3.0);
        return solveSpeciesFlux(gamma, species.is_charged, left, right, mag_left, mag_right, dir, fs_L, fs_R, species.eos.get());
    }

    /// Computes HLL numerical interface flux for magnetic field and Dedner GLM scalar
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
        MHDFlux mhd = solveMHDFlux(gamma, true, ion_left, ion_right, mag_left, mag_right, dir, ch_speed, 1.0, 1.0);
        return mhd.magnetic;
    }

private:
    /// Evaluates physical species flux vector F(U) with continuous charge fraction fs
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    static SpeciesFlux computeSpeciesPhysicalFlux(
        const SpeciesPrimitiveState& prim,
        const SpeciesConservedState& cons,
        const MagneticState& mag,
        Direction dir,
        Real fs) {

        SpeciesFlux F;
        Real un = getNormalVelocity(prim, dir);
        F.mass_flux = cons.rho * un;

        if (fs > 0.0) {
            Real Bn = getNormalBField(mag, dir);
            Real B2_half = 0.5 * mag.B2();
            Real p_tot = prim.pressure + fs * B2_half;
            Real u_dot_B = prim.vx * mag.Bx + prim.vy * mag.By + prim.vz * mag.Bz;

            if (dir == Direction::X) {
                F.mom_x_flux = cons.mx * prim.vx + p_tot - fs * Bn * mag.Bx;
                F.mom_y_flux = cons.my * prim.vx - fs * Bn * mag.By;
                F.mom_z_flux = cons.mz * prim.vx - fs * Bn * mag.Bz;
            } else if (dir == Direction::Y) {
                F.mom_x_flux = cons.mx * prim.vy - fs * Bn * mag.Bx;
                F.mom_y_flux = cons.my * prim.vy + p_tot - fs * Bn * mag.By;
                F.mom_z_flux = cons.mz * prim.vy - fs * Bn * mag.Bz;
            } else { // Direction::Z
                F.mom_x_flux = cons.mx * prim.vz - fs * Bn * mag.Bx;
                F.mom_y_flux = cons.my * prim.vz - fs * Bn * mag.By;
                F.mom_z_flux = cons.mz * prim.vz + p_tot - fs * Bn * mag.Bz;
            }

            // Total MHD Poynting energy flux: (E_tot + p_tot) * u_n - fs * B_n * (u \cdot B)
            F.energy_flux = (cons.energy + p_tot) * un - fs * Bn * u_dot_B;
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

    /// Evaluates physical magnetic field flux vector F(B) from electric field E
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    static MagneticFlux computeMagneticPhysicalFlux(
        const MagneticState& mag,
        const Vector3& E_field,
        Direction dir,
        Real ch_speed) {

        MagneticFlux F;
        if (dir == Direction::X) {
            F.Bx_flux  = mag.psi;
            F.By_flux  = -E_field.z;
            F.Bz_flux  =  E_field.y;
            F.psi_flux = ch_speed * ch_speed * mag.Bx;
        } else if (dir == Direction::Y) {
            F.Bx_flux  =  E_field.z;
            F.By_flux  = mag.psi;
            F.Bz_flux  = -E_field.x;
            F.psi_flux = ch_speed * ch_speed * mag.By;
        } else { // Direction::Z
            F.Bx_flux  = -E_field.y;
            F.By_flux  =  E_field.x;
            F.Bz_flux  = mag.psi;
            F.psi_flux = ch_speed * ch_speed * mag.Bz;
        }

        return F;
    }

    /// Evaluates physical magnetic field flux vector F(B) from velocity: E = - u x B
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    static MagneticFlux computeMagneticPhysicalFlux(
        const SpeciesPrimitiveState& prim,
        const MagneticState& mag,
        Direction dir,
        Real ch_speed) {

        Vector3 E{-(prim.vy * mag.Bz - prim.vz * mag.By),
                  -(prim.vz * mag.Bx - prim.vx * mag.Bz),
                  -(prim.vx * mag.By - prim.vy * mag.Bx)};
        return computeMagneticPhysicalFlux(mag, E, dir, ch_speed);
    }
};

} // namespace Tulip

#endif // TULIP_HLL_SOLVER_H
