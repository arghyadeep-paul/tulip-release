#ifndef TULIP_TYPES_H
#define TULIP_TYPES_H

/**
 * @file Types.H
 * @brief Core fundamental types, state component indices, and GPU-compatible POD structures for Tulip.
 * 
 * This file defines:
 * 1. Array index constants for conserved, primitive, and magnetic field variables stored in AMReX MultiFabs.
 * 2. Spatial direction enums (X, Y, Z).
 * 3. Light-weight GPU-launchable Plain Old Data structs for cell-local physical states (Vector3, SpeciesConservedState, SpeciesPrimitiveState, MagneticState).
 */

#include <AMReX_REAL.H>
#include <AMReX_Array.H>
#include <AMReX_GpuQualifiers.H>
#include <cmath>

namespace Tulip {

/// Type alias mapping Tulip floating point precision to AMReX Real (float or double)
using Real = amrex::Real;

// ============================================================================
// Conserved Variable Component Index Mapping (6 components per fluid species)
// ============================================================================
constexpr int D_INDEX   = 0; ///< Component 0: Mass density \f$ \rho_s \f$
constexpr int MX_INDEX  = 1; ///< Component 1: x-momentum density \f$ \rho_s u_{x,s} \f$
constexpr int MY_INDEX  = 2; ///< Component 2: y-momentum density \f$ \rho_s u_{y,s} \f$
constexpr int MZ_INDEX  = 3; ///< Component 3: z-momentum density \f$ \rho_s u_{z,s} \f$
constexpr int ENG_INDEX = 4; ///< Component 4: Total energy density \f$ E_s \f$
/// Component 5: internal energy density e_s of the dual-energy scheme (tulip.dual_energy), advanced beside E_s; where it is not used
/// (the key is off) it is carried but never read
constexpr int DUAL_INDEX = 5;
constexpr int NUM_FLUID_VARS = 6; ///< Number of components per species MultiFab (rho, mx, my, mz, E, e)
constexpr int NUM_ODE_VARS = 5;   ///< Unknowns per species of the stiff step (rho, mx, my, mz, E): the layout of the CVODE state vector

// ============================================================================
// Primitive Variable Component Index Mapping (5 variables per fluid species)
// ============================================================================
constexpr int RHO_INDEX  = 0; ///< Component 0: Mass density \f$ \rho_s \f$
constexpr int VX_INDEX   = 1; ///< Component 1: Fluid x-velocity \f$ u_{x,s} \f$
constexpr int VY_INDEX   = 2; ///< Component 2: Fluid y-velocity \f$ u_{y,s} \f$
constexpr int VZ_INDEX   = 3; ///< Component 3: Fluid z-velocity \f$ u_{z,s} \f$
constexpr int PRES_INDEX = 4; ///< Component 4: Thermal fluid pressure \f$ p_s \f$

// ============================================================================
// Cell-centered Dedner GLM Magnetic Field Component Index Mapping (4 variables)
// ============================================================================
constexpr int BX_INDEX  = 0; ///< Component 0: Magnetic field x-component \f$ B_x \f$
constexpr int BY_INDEX  = 1; ///< Component 1: Magnetic field y-component \f$ B_y \f$
constexpr int BZ_INDEX  = 2; ///< Component 2: Magnetic field z-component \f$ B_z \f$
constexpr int PSI_INDEX = 3; ///< Component 3: Dedner GLM divergence cleaning scalar \f$ \psi \f$
constexpr int NUM_MAG_VARS = 4; ///< Total number of magnetic field variables per cell

/// Maximum number of fluid species (size of the per-cell tables used inside device kernels). A compile-time option of the
/// problem: MAX_SPECIES in its GNUmakefile or on the make command line (default 16); make/Tulip.mak passes it to every file of the
/// build as TULIP_MAX_SPECIES, so that all of them agree.
#ifndef TULIP_MAX_SPECIES
#define TULIP_MAX_SPECIES 16
#endif
constexpr int kMaxSpecies = TULIP_MAX_SPECIES;
static_assert(kMaxSpecies >= 1, "TULIP_MAX_SPECIES must be at least 1");

/// Coordinate spatial direction identifier
enum class Direction { X = 0, Y = 1, Z = 2 };

// ============================================================================
// Cell Classification Flags (Bitmask flags for cell properties)
// ============================================================================
// Bitmask cell flags indicating geometrical or boundary status
namespace CellFlags {
    // Default active fluid cell without special constraints
    constexpr uint32_t None             = 0;
    // Immersed obstacle or internal boundary cell where RHS is zeroed or reset
    constexpr uint32_t InternalBoundary = 1 << 0; ///< Cell belongs to user-defined internal boundary
}

/**
 * @struct Vector3
 * @brief Lightweight 3D vector utility class executable on both CPU Host and GPU Device.
 */
struct Vector3 {
    Real x{0.0}; ///< X component
    Real y{0.0}; ///< Y component
    Real z{0.0}; ///< Z component

    // Default constructor zero-initializing all coordinates
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    Vector3() = default;

    // Component-wise initializing constructor
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    Vector3(Real x_, Real y_, Real z_) : x(x_), y(y_), z(z_) {}

    /// Returns squared Euclidean norm: x^2 + y^2 + z^2
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    Real norm2() const { 
        // Compute sum of squared Cartesian coordinates
        return x * x + y * y + z * z; 
    }

    /// Returns Euclidean norm: sqrt(x^2 + y^2 + z^2)
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    Real norm() const { 
        // Square root of squared Euclidean magnitude
        return std::sqrt(norm2()); 
    }
};

/**
 * @struct SpeciesConservedState
 * @brief Conserved state quantities (\rho, \rho u_x, \rho u_y, \rho u_z, E) for a single species at one cell.
 */
struct SpeciesConservedState {
    Real rho{0.0};    ///< Mass density \f$ \rho \f$
    Real mx{0.0};     ///< X-momentum density \f$ \rho u_x \f$
    Real my{0.0};     ///< Y-momentum density \f$ \rho u_y \f$
    Real mz{0.0};     ///< Z-momentum density \f$ \rho u_z \f$
    // Species energy density: E = e_int + 0.5*rho*u^2
    Real energy{0.0}; ///< Species energy density \f$ E = e + \frac{1}{2}\rho u^2 \f$ (hydrodynamic).
    Real eint{0.0};   ///< Internal energy density \f$ e \f$ (component DUAL_INDEX of the state)
    Real dual_select{-1.0}; ///< tulip.dual_energy_select with the dual energy, negative without: conservedToPrimitive takes the
                            ///< pressure from eint where E - rho u^2 / 2 is below dual_select * E (thermalEnergy, Floors.H)
};

/**
 * @struct SpeciesPrimitiveState
 * @brief Primitive state quantities (\rho, u_x, u_y, u_z, p) for a single species at one cell.
 */
struct SpeciesPrimitiveState {
    Real rho{0.0};      ///< Mass density \f$ \rho \f$
    Real vx{0.0};       ///< X-velocity \f$ u_x \f$
    Real vy{0.0};       ///< Y-velocity \f$ u_y \f$
    Real vz{0.0};       ///< Z-velocity \f$ u_z \f$
    Real pressure{0.0}; ///< Hydrodynamic thermal pressure \f$ p \f$
};

/**
 * @struct MagneticState
 * @brief Magnetic field components (Bx, By, Bz) and Dedner GLM scalar \psi at one cell.
 */
struct MagneticState {
    Real Bx{0.0};  ///< X magnetic field component \f$ B_x \f$
    Real By{0.0};  ///< Y magnetic field component \f$ B_y \f$
    Real Bz{0.0};  ///< Z magnetic field component \f$ B_z \f$
    Real psi{0.0}; ///< Dedner GLM error propagation scalar \f$ \psi \f$

    /// Returns squared magnetic field magnitude B^2 = Bx^2 + By^2 + Bz^2
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    Real B2() const { 
        // Sum of squares of 3 magnetic field components (proportional to 2 * magnetic energy density)
        return Bx * Bx + By * By + Bz * Bz; 
    }
};

/**
 * @brief Coordinate of a cell centre (offset 0.5) or of a lower face (offset 0) along direction d: plo[d] + (idx + offset) dx[d],
 *        0 along a direction that the build does not have (d >= AMREX_SPACEDIM; the GpuArray of plo and dx has AMREX_SPACEDIM entries).
 */
template <class P, class D>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real cellCoord(const P &plo, const D &dx, int d, int idx, Real offset = Real(0.5)) {
    if (d >= AMREX_SPACEDIM) return Real(0.0);
    return plo[d] + (idx + offset) * dx[d];
}

} // namespace Tulip

#endif // TULIP_TYPES_H
