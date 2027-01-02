#ifndef TULIP_MULTIFLUID_STATE_H
#define TULIP_MULTIFLUID_STATE_H

/**
 * @file MultifluidState.H
 * @brief Multi-level multi-fluid grid state container managing species MultiFabs and magnetic field MultiFabs.
 * 
 * The `MultifluidState` class manages standard AMReX `MultiFab` grid data structures across all AMR mesh levels:
 * - `m_species_cons[lev][s]`: Conserved fluid variables (6 components: \rho, \rho u_x, \rho u_y, \rho u_z, E, and the internal energy e of the
 *   dual-energy scheme) for species `s` at level `lev`.
 * - `m_mag_field[lev]`: Magnetic field variables (4 components: Bx, By, Bz, \psi) at level `lev`.
 * Also provides GPU-launchable state conversion utilities between conserved and primitive variables.
 */

#include "src/Core/Types.H"
#include "src/Core/SpeciesRegistry.H"
#include "src/Core/Floors.H"
#include "src/Physics/Closures/ElectronPressure.H"
#include <AMReX_Vector.H>
#include <AMReX_MultiFab.H>
#include <AMReX_Geometry.H>

namespace Tulip {

/**
 * @class MultifluidState
 * @brief Container class holding multi-level MultiFabs for all registered species and magnetic fields.
 */
class MultifluidState {
public:
    MultifluidState() = default;

    /**
     * @brief Initializes state containers with the given species registry and maximum AMR level count.
     * @param registry SpeciesRegistry instance listing active physical species.
     * @param max_level Maximum level index in the AMR hierarchy.
     */
    void init(const SpeciesRegistry& registry, int max_level);

    // =========================================================================
    // MultiFab Grid State Accessors
    // =========================================================================

    /// Accessor for non-const species conserved MultiFab at level lev and species index s
    /// Contains 6 components: rho (density), mx, my, mz (momentum densities), E (total energy density) and e (advanced internal
    /// energy density, used with tulip.dual_energy)
    amrex::MultiFab& speciesConserved(int lev, int s) { return m_species_cons[lev][s]; }
    
    /// Accessor for const species conserved MultiFab at level lev and species index s
    const amrex::MultiFab& speciesConserved(int lev, int s) const { return m_species_cons[lev][s]; }

    /// Accessor for non-const magnetic field MultiFab at level lev
    /// Contains 4 components: Bx, By, Bz (magnetic field components) and psi (Dedner GLM divergence cleaning scalar)
    amrex::MultiFab& magneticField(int lev) { return m_mag_field[lev]; }
    
    /// Accessor for const magnetic field MultiFab at level lev
    const amrex::MultiFab& magneticField(int lev) const { return m_mag_field[lev]; }

    /// Const getter for SpeciesRegistry reference
    const SpeciesRegistry& registry() const { return m_registry; }
    
    /// Non-const getter for SpeciesRegistry reference
    SpeciesRegistry& registry() { return m_registry; }

    /// Resizes internal level vectors to hold `num_levels` levels in the AMR hierarchy
    void resizeLevels(int num_levels);

    /// Whether the electron pressure is evolved (config.electron_model = ElectronModel::Evolved)
    bool hasElectrons() const { return m_has_electrons; }

    /// Sets whether the electron pressure is evolved (must be called before allocateLevelData)
    void setHasElectrons(bool val) { m_has_electrons = val; }

    /// Accessor for non-const electron entropy-density MultiFab at level lev.
    /// Stores 1 component: S_e = p_e n_e^(1 - gamma_e) (see src/Physics/Closures/ElectronPressure.H)
    amrex::MultiFab& electronEntropy(int lev) { return m_electron_entropy[lev]; }

    /// Accessor for const electron entropy-density MultiFab at level lev
    const amrex::MultiFab& electronEntropy(int lev) const { return m_electron_entropy[lev]; }

    // =========================================================================
    // Grid Memory Management
    // =========================================================================

    /**
     * @brief Allocates MultiFab memory for level `lev` given BoxArray, DistributionMapping, and ghost cell count.
     * Allocates:
     * - m_species_cons[lev][s]: 6 components with nghost ghost cells for each species
     * - m_mag_field[lev]: 4 components with nghost ghost cells for Dedner GLM B-field
     * - m_electron_entropy[lev]: 1 component (S_e) with nghost ghost cells if the electron model is `evolved`
     * @param lev AMR level index
     * @param ba AMReX BoxArray layout for level lev
     * @param dm AMReX DistributionMapping layout for level lev
     * @param nghost Number of ghost cells surrounding valid domain boxes (default = 2)
     */
    void allocateLevelData(int lev, const amrex::BoxArray& ba, const amrex::DistributionMapping& dm, int nghost = 2);

    /// Frees MultiFab memory for level lev across all species and field containers
    void clearLevelData(int lev);

    // =========================================================================
    // Thermodynamic State Conversions & Floors (GPU Device Compatible)
    // =========================================================================

    /**
     * @brief Converts cell conserved state (rho, mx, my, mz, energy) to primitive state (rho, vx, vy, vz, pressure).
     *
     * 1. Kinetic energy E_kin = 0.5 * (mx^2 + my^2 + mz^2) / rho.
     * 2. Internal thermal energy e_int = energy - E_kin (the species energies are purely hydrodynamic: the magnetic energy
     *    belongs to the field); with the dual energy (cons.dual_select >= 0) thermalEnergy (Floors.H) picks cons.eint where
     *    energy - E_kin is below dual_select * energy.
     * 3. Pressure p = eos.pressure(rho, e_int), repaired to the positivity floor if not positive.
     *
     * @param cons Conserved state quantities
     * @param eos Thermodynamic Equation of State model
     * @return Primitive state quantities
     */
    AMREX_GPU_HOST_DEVICE static SpeciesPrimitiveState conservedToPrimitive(
        const SpeciesConservedState& cons,
        const EquationOfState& eos);

    /**
     * @brief Converts cell primitive state (rho, vx, vy, vz, pressure) to conserved state (rho, mx, my, mz, energy).
     *
     * 1. Momentum m = rho * v.
     * 2. Kinetic energy E_kin = 0.5 * rho * |v|^2.
     * 3. Internal thermal energy e_int = eos.internalEnergyDensity(rho, pressure).
     * 4. Total species energy E = e_int + E_kin (hydrodynamic).
     *
     * @param prim Primitive state quantities
     * @param eos Thermodynamic Equation of State model
     * @return Conserved state quantities
     */
    AMREX_GPU_HOST_DEVICE static SpeciesConservedState primitiveToConserved(
        const SpeciesPrimitiveState& prim,
        const EquationOfState& eos);

private:
    SpeciesRegistry m_registry; ///< Internal copy of active species registry
    amrex::Vector<amrex::Vector<amrex::MultiFab>> m_species_cons; ///< [level][species_index] -> MultiFab (6 comps: rho, mx, my, mz, E, e)
    amrex::Vector<amrex::MultiFab> m_mag_field;                  ///< [level] -> MultiFab (4 comps: Bx, By, Bz, psi)
    bool m_has_electrons{false};                                 ///< Whether the electron pressure is evolved
    amrex::Vector<amrex::MultiFab> m_electron_entropy;           ///< [level] -> MultiFab (1 comp: S_e)
};

} // namespace Tulip

#endif // TULIP_MULTIFLUID_STATE_H
