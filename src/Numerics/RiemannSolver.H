#ifndef TULIP_RIEMANN_SOLVER_H
#define TULIP_RIEMANN_SOLVER_H

/**
 * @file RiemannSolver.H
 * @brief Abstract base class and flux data structures for numerical Riemann solvers.
 * 
 * Defines `SpeciesFlux` (5 fluid flux components) and `MagneticFlux` (4 Dedner GLM magnetic flux components),
 * along with the `RiemannSolver` pure virtual interface for calculating interface numerical fluxes from
 * reconstructed left and right interface states.
 *
 * References:
 *   Harten, Lax & van Leer (1983), SIAM Rev. 25, 35: HLL flux.
 *   Dedner, Kemm, Kroener, Munz, Schnitzer & Wesenberg (2002), J. Comput. Phys. 175, 645: GLM divergence cleaning.
 */

#include "src/Core/Types.H"
#include "src/Core/Species.H"

namespace Tulip {

/**
 * @struct SpeciesFlux
 * @brief Numerical flux vector for a single fluid species (5 equations: mass, 3 momentum, energy).
 *
 * In direction n (X, Y, or Z), purely hydrodynamic (the magnetic stress and the magnetic energy flux are fluxes of the
 * plasma, PlasmaFaceResult in PlasmaRiemann.H, and reach the species as a force shared by the charge fractions):
 * - Mass: F_rho = rho * u_n
 * - Momentum: F_{rho u_i} = rho * u_n * u_i + p * delta_{ni}
 * - Energy: F_E = (E + p) * u_n
 */
struct SpeciesFlux {
    Real face_pressure{0.0}; ///< The pressure part of the normal-momentum flux (HLL is linear in the flux: S_R p_L - S_L p_R over S_R - S_L, or the upwind p); the pressure split (tulip.pressure_split) moves it out of the momentum flux
    Real mass_diss{0.0};     ///< The dissipative part of the HLL mass flux, S_L S_R (rho_R - rho_L) / (S_R - S_L) (0 in the supersonic branches); the coupled dissipation (tulip.coupled_dissipation) redistributes it
    Real mass_flux{0.0};  ///< Mass flux F_{rho} = rho * u_n
    Real mom_x_flux{0.0}; ///< X-momentum flux F_{rho u_x} = rho * u_n * u_x + p * delta_{nx}
    Real mom_y_flux{0.0}; ///< Y-momentum flux F_{rho u_y} = rho * u_n * u_y + p * delta_{ny}
    Real mom_z_flux{0.0}; ///< Z-momentum flux F_{rho u_z} = rho * u_n * u_z + p * delta_{nz}
    Real energy_flux{0.0};///< Energy flux F_E = (E + p) * u_n
};

/**
 * @struct MagneticFlux
 * @brief Numerical flux vector for Dedner GLM magnetic field (4 equations: Bx, By, Bz, psi).
 *
 * In direction n (X, Y, or Z):
 * - Transverse B: F_{B_t} = u_n * B_t - u_t * B_n (from Faraday's law d(B)/dt = -curl(E) where E = -u x B)
 * - Normal B: F_{B_n} = psi (Dedner GLM hyperbolic cleaning coupling)
 * - Scalar psi: F_{psi} = c_h^2 * B_n (hyperbolic propagation of div(B) at speed c_h)
 */
struct MagneticFlux {
    Real Bx_flux{0.0};  ///< Bx induction flux
    Real By_flux{0.0};  ///< By induction flux
    Real Bz_flux{0.0};  ///< Bz induction flux
    Real psi_flux{0.0}; ///< Divergence cleaning scalar psi flux F_psi = c_h^2 * B_n
};

/**
 * @struct MHDFlux
 * @brief Combined numerical flux vector for fluid species and Dedner GLM magnetic field.
 */
struct MHDFlux {
    SpeciesFlux species;   ///< Fluid species hydrodynamic flux (5 components)
    MagneticFlux magnetic; ///< Magnetic field induction and GLM cleaning flux (4 components)
};

/**
 * @class RiemannSolver
 * @brief Abstract base class interface for multi-fluid MHD Riemann solvers.
 */
class RiemannSolver {
public:
    AMREX_GPU_HOST_DEVICE
    virtual ~RiemannSolver() = default;

    /**
     * @brief Computes fully coupled MHD numerical fluxes with scalar properties (GPU device friendly).
     */
    AMREX_GPU_HOST_DEVICE
    virtual MHDFlux solveMHDFlux(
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
        const EquationOfState* eos = nullptr) const = 0;

    /**
     * @brief Computes fully coupled MHD numerical fluxes (fluid + magnetic field) across cell interfaces.
     */
    virtual MHDFlux solveMHDFlux(
        const Species& species,
        const SpeciesPrimitiveState& left,
        const SpeciesPrimitiveState& right,
        const MagneticState& mag_left,
        const MagneticState& mag_right,
        Direction dir,
        Real ch_speed,
        Real fs_L = -1.0,
        Real fs_R = -1.0) const {
        Real gamma = species.eos ? species.eos->gamma() : (5.0 / 3.0);
        return solveMHDFlux(gamma, species.is_charged, left, right, mag_left, mag_right, dir, ch_speed, fs_L, fs_R, species.eos.get());
    }

    /**
     * @brief Interface for computing species numerical fluxes with scalar properties (GPU device friendly).
     */
    AMREX_GPU_HOST_DEVICE
    virtual SpeciesFlux solveSpeciesFlux(
        Real gamma,
        bool is_charged,
        const SpeciesPrimitiveState& left,
        const SpeciesPrimitiveState& right,
        const MagneticState& mag_left,
        const MagneticState& mag_right,
        Direction dir,
        Real fs_L = -1.0,
        Real fs_R = -1.0,
        const EquationOfState* eos = nullptr) const = 0;

    /**
     * @brief Interface for computing species numerical fluxes across cell interfaces.
     */
    virtual SpeciesFlux solveSpeciesFlux(
        const Species& species,
        const SpeciesPrimitiveState& left,
        const SpeciesPrimitiveState& right,
        const MagneticState& mag_left,
        const MagneticState& mag_right,
        Direction dir,
        Real fs_L = -1.0,
        Real fs_R = -1.0) const {
        Real gamma = species.eos ? species.eos->gamma() : (5.0 / 3.0);
        return solveSpeciesFlux(gamma, species.is_charged, left, right, mag_left, mag_right, dir, fs_L, fs_R, species.eos.get());
    }

    /**
     * @brief Interface for computing magnetic field numerical fluxes across cell interfaces.
     * @param ion_left Left interface ion primitive state
     * @param ion_right Right interface ion primitive state
     * @param mag_left Left interface magnetic state
     * @param mag_right Right interface magnetic state
     * @param dir Spatial interface direction (X, Y, Z)
     * @param ch_speed Dedner GLM cleaning wave speed c_h
     * @param gamma Polytropic adiabatic index (default = 5/3)
     * @param E_left Optional left interface electric field vector
     * @param E_right Optional right interface electric field vector
     * @return Calculated numerical MagneticFlux
     */
    AMREX_GPU_HOST_DEVICE
    virtual MagneticFlux solveMagneticFlux(
        const SpeciesPrimitiveState& ion_left,
        const SpeciesPrimitiveState& ion_right,
        const MagneticState& mag_left,
        const MagneticState& mag_right,
        Direction dir,
        Real ch_speed,
        Real gamma = 5.0 / 3.0,
        const Vector3* E_left = nullptr,
        const Vector3* E_right = nullptr) const = 0;
};

} // namespace Tulip

#endif // TULIP_RIEMANN_SOLVER_H
