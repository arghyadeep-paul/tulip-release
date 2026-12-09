#ifndef TULIP_SOURCE_TERM_H
#define TULIP_SOURCE_TERM_H

/**
 * @file SourceTerm.H
 * @brief Abstract interface and containers for physical source terms in multi-fluid MHD.
 * 
 * Provides:
 * 1. `SpeciesSource`: POD holding mass density, 3D momentum density, and energy density source rates for one species.
 * 2. `MultifluidSource`: Vector container holding source terms across all registered species.
 * 3. `SourceTerm`: Abstract polymorphic base class for physical sources (stiff & non-stiff).
 */

#include "src/Core/Types.H"
#include "src/Core/SpeciesRegistry.H"
#include "src/Core/EquationTarget.H"
#include <vector>
#include <memory>
#include <string>
#include <AMReX_Geometry.H>
#include <AMReX_MFIter.H>
#include <AMReX_iMultiFab.H>

namespace Tulip {

/**
 * @struct SpeciesSource
 * @brief Source term rates (S_\rho, S_{\rho u_x}, S_{\rho u_y}, S_{\rho u_z}, S_E) for a single species.
 */
struct SpeciesSource {
    Real mass{0.0};       ///< Mass density rate of change \f$ S_{\rho, s} \f$
    Vector3 momentum{};   ///< Momentum density rate of change \f$ \mathbf{S}_{\rho \mathbf{u}, s} \f$
    Real energy{0.0};     ///< Energy density rate of change \f$ S_{E, s} \f$
};

/**
 * @struct MultifluidSource
 * @brief Multifluid container holding source terms for all active simulation species.
 */
struct MultifluidSource {
    std::vector<SpeciesSource> species; ///< Vector of per-species source structs
    /// Electron entropy density S_e of the cell (INPUT, set by the solver before the sources are evaluated; 0 without evolved
    /// electrons). Non-stiff sources that act on the electrons (absorbing layer) read it.
    Real electron_entropy{0.0};
    /// Rate d S_e / dt added by the sources (OUTPUT; stays 0 unless the source acts on the evolved electrons)
    Real electron_entropy_rate{0.0};
    /// Rates of the evolved field B1 and of psi added by the sources (OUTPUT; the absorbing layer relaxes the field). Applied only
    /// when a charged species exists (otherwise the field is not evolved)
    MagneticState field_rate{};

    /// Constructs container sized to num_species
    explicit MultifluidSource(size_t num_species = 0) : species(num_species) {}

    /// Zeroes out mass, momentum, and energy sources for all species
    void zero() {
        for (auto& s : species) {
            s.mass = 0.0;
            s.momentum = Vector3{0.0, 0.0, 0.0};
            s.energy = 0.0;
        }
        electron_entropy_rate = 0.0;
        field_rate = MagneticState{};
    }

    /// Adds another MultifluidSource component-wise to this instance
    void add(const MultifluidSource& rhs) {
        if (species.size() < rhs.species.size()) {
            species.resize(rhs.species.size());
        }
        for (size_t i = 0; i < rhs.species.size(); ++i) {
            species[i].mass += rhs.species[i].mass;
            species[i].momentum.x += rhs.species[i].momentum.x;
            species[i].momentum.y += rhs.species[i].momentum.y;
            species[i].momentum.z += rhs.species[i].momentum.z;
            species[i].energy += rhs.species[i].energy;
        }
        electron_entropy_rate += rhs.electron_entropy_rate;
        field_rate.Bx += rhs.field_rate.Bx;
        field_rate.By += rhs.field_rate.By;
        field_rate.Bz += rhs.field_rate.Bz;
        field_rate.psi += rhs.field_rate.psi;
    }
};

/**
 * @class SourceTerm
 * @brief Abstract base class defining interface for physical source term evaluate calls.
 * 
 * Supports both non-stiff explicit evaluations and stiff cell-local ODE evaluations.
 */
class SourceTerm {
public:
    virtual ~SourceTerm() = default;

    /// Returns whether this source term is stiff (integrated via SUNDIALS CVODE) or non-stiff (explicit RK).
    virtual bool isStiff() const { return false; }

    /// Generic force split (tulip.pressure_split; user guide, chapter "Collisionally Coupled Species"): with the split on, the momentum source F_s
    /// of a non-stiff term is a force on the species, which the fluid step gives by mass, w_s sum_j F_j (w_s = rho_s / rho), while
    /// the stiff half steps add the remainder F_s - w_s sum_j F_j together with the friction (zero for a force of the same
    /// acceleration on every species, such as gravity). A term that is not a force between the species, for example a relaxation
    /// toward a prescribed state (the absorbing layer), returns false and keeps its own momentum source.
    virtual bool isSpeciesForce() const { return true; }

    /**
     * @brief Evaluates whether this stiff source has non-negligible physical activity in the given cell.
     * @param registry SpeciesRegistry reference
     * @param y Pointer to cell state vector y (length N_eq = 5 * num_species + 4)
     * @return True if the source is active; false if identically quiescent.
     * 
     * DESIGN PRINCIPLE: Conservative fallback.
     * Returns true by default so any future or unspecialized stiff source is NEVER skipped.
     */
    virtual bool isActive(const SpeciesRegistry& registry, const Real* y) const {
        amrex::ignore_unused(registry, y);
        return true;
    }

    /**
     * @brief Computes physical source term contribution at a single cell for non-stiff explicit RHS.
     */
    virtual void compute(
        const SpeciesRegistry& registry,
        const Real* species_rho,
        const Vector3* species_vel,
        const Real* species_pressure,
        const MagneticState& mag_state,
        MultifluidSource& source,
        Real time,
        Real dt) const {
        amrex::ignore_unused(registry, species_rho, species_vel, species_pressure, mag_state, source, time, dt);
    }

    /**
     * @brief Computes spatially varying physical source term contribution at coordinate (x, y, z).
     */
    virtual void computeSpatial(
        const SpeciesRegistry& registry,
        const Real* species_rho,
        const Vector3* species_vel,
        const Real* species_pressure,
        const MagneticState& mag_state,
        MultifluidSource& source,
        Real x, Real y, Real z,
        Real time,
        Real dt) const {
        amrex::ignore_unused(x, y, z);
        compute(registry, species_rho, species_vel, species_pressure, mag_state, source, time, dt);
    }

    /**
     * @brief Computes derivative dydt for a cell state vector y in R^{N_eq} (used by SUNDIALS CVODE & ODE solvers).
     * @param registry SpeciesRegistry reference
     * @param y Pointer to cell state vector y (length N_eq = 5 * num_species + 4)
     * @param[out] dydt Pointer to derivative vector ydot (length N_eq)
     * @param time Simulation time of the evaluation (the start of the stiff half step plus the CVODE time within it)
     */
    virtual void computeRHS(
        const SpeciesRegistry& registry,
        const Real* y,
        Real* dydt,
        Real time) const {
        amrex::ignore_unused(registry, y, dydt, time);
    }

    /**
     * @brief Prepares source state (e.g. optical depth ray-tracing) across mesh in between timesteps.
     */
    virtual void prepareStep(
        const MultifluidState& state,
        int lev,
        const amrex::Geometry& geom,
        Real time,
        Real dt) {
        amrex::ignore_unused(state, lev, geom, time, dt);
    }

    /**
     * @brief Prepares source terms across the entire AMR hierarchy synchronously.
     *
     * Default implementation delegates to prepareStep level-by-level. Sources with
     * multi-level physical coupling (like column optical depth integration with fine-to-coarse
     * ray refluxing) override this to solve across all AMR levels together before local ODE updates.
     */
    virtual void prepareHierarchy(
        const MultifluidState& state,
        const amrex::Vector<amrex::Geometry>& geom,
        int finest_level,
        Real time,
        Real dt) {
        for (int lev = 0; lev <= finest_level; ++lev) {
            prepareStep(state, lev, geom[lev], time, dt);
        }
    }

    /**
     * @brief Prepares the source on the composite grid when levels are at different times (subcycling).
     *
     * `rho[lev][s]` points to the density of species s on level lev as it should be seen at `time`
     * (coarse levels interpolated in time between their old and new states). The default forwards to
     * prepareHierarchy, which uses the state as it is.
     */
    virtual void prepareComposite(
        const MultifluidState& state,
        const amrex::Vector<amrex::Vector<const amrex::MultiFab*>>& rho,
        const amrex::Vector<amrex::Geometry>& geom,
        int finest_level,
        Real time,
        Real dt) {
        amrex::ignore_unused(rho);
        prepareHierarchy(state, geom, finest_level, time, dt);
    }

    /**
     * @brief Gives the source access to the cell flags (CellFlags::InternalBoundary) of every level.
     *
     * The pointer refers to the solver's per-level flag container and stays valid for the lifetime of the
     * simulation. Sources that need the immersed-body geometry (e.g. opaque cells for radiation) override this.
     */
    virtual void setCellFlags(const amrex::Vector<amrex::iMultiFab>* flags) {
        amrex::ignore_unused(flags);
    }

    /**
     * @brief Sets FAB-level context (e.g. array pointers) once per FAB before cell iteration.
     *
     * Called by SundialsOdeSolver once per MFIter iteration before looping over cells.
     * Override this to cache FAB array pointers for efficient per-cell data access.
     */
    virtual void setFabContext(const amrex::MFIter& mfi, int lev) {
        amrex::ignore_unused(mfi, lev);
    }

    /**
     * @brief Sets cell-local context (e.g. spatial position, local flux) before CVODE solves this cell.
     *
     * Called by SundialsOdeSolver per-cell before each ODE integration.
     * Override this to cache any cell-specific data needed by computeRHS.
     */
    virtual void setCellContext(int i, int j, int k, int lev) {
        amrex::ignore_unused(i, j, k, lev);
    }

    /// Helper to add a rate value to a specific targeted equation in the flat dydt vector
    static void addRate(Real* dydt, const EquationTarget& target, int num_species, Real rate) {
        // Resolve TargetType and optional species index to flat 1D state vector index
        int idx = target.getFlatIndex(num_species);
        dydt[idx] += rate;
    }

    /// Returns human-readable source term identifier name
    virtual std::string name() const = 0;

    /// What this source knows about the current cell (its setCellContext) that is not in the state vector, for the message of
    /// a failed stiff integration (SundialsOdeSolver); empty: nothing to add. Host only, called once before the abort.
    virtual std::string describeCell(const SpeciesRegistry& registry) const {
        amrex::ignore_unused(registry);
        return std::string();
    }
};

} // namespace Tulip

#endif // TULIP_SOURCE_TERM_H
