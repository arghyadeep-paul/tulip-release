#ifndef TULIP_SOURCE_MANAGER_H
#define TULIP_SOURCE_MANAGER_H

/**
 * @file SourceManager.H
 * @brief Manager container aggregating and evaluating stiff and non-stiff
 * physical source terms.
 *
 * Maintains separate vectors of stiff and non-stiff `SourceTerm` shared
 * pointers. Computes explicit RHS rates for non-stiff terms and dispatches
 * stiff source integration to `SundialsOdeSolver`.
 *
 * References:
 *   Strang (1968), SIAM J. Numer. Anal. 5, 506: symmetric operator splitting of the stiff sources.
 *   Sportisse (2000), J. Comput. Phys. 161, 140: order reduction of the splitting for stiff couplings.
 *   Hindmarsh et al. (2005), ACM Trans. Math. Softw. 31, 363: CVODE.
 *   Shu & Osher (1988), J. Comput. Phys. 77, 439; Gottlieb, Shu & Tadmor (2001), SIAM Rev. 43, 89: SSP-RK2, in whose stages the
 *     explicit sources are evaluated.
 */

#include "src/Numerics/SundialsOdeSolver.H"
#include "src/Physics/Sources/SourceTerm.H"
#include <AMReX_Print.H>
#include <iostream>
#include <memory>
#include <vector>

namespace Tulip {

/**
 * @class SourceManager
 * @brief Manages a collection of SourceTerm objects, categorizing into stiff vs
 * non-stiff routines.
 */
class SourceManager {
public:
  SourceManager() = default;

  /**
   * @brief Registers a new physical source term to the manager pipeline.
   * Automatically classifies the source as stiff or non-stiff based on
   * source->isStiff().
   * @param source Shared pointer to SourceTerm instance
   */
  void addSource(std::shared_ptr<SourceTerm> source) {
    if (source) {
      m_sources.push_back(source);
      if (source->isStiff()) {
        m_stiff_sources.push_back(source);
      } else {
        m_non_stiff_sources.push_back(source);
      }
    }
  }

  /// CVODE settings of the stiff integration: relative tolerance, absolute tolerance as a fraction of the cell totals
  /// (SundialsOdeSolver::cellAbsTolerances) and the maximum number of internal steps
  void setOdeTolerances(Real rtol, Real atol_frac, long max_steps) {
    m_ode_rtol = rtol;
    m_ode_atol_frac = atol_frac;
    m_ode_max_steps = max_steps;
  }

  /// Explicit Heun-Euler pre-step before CVODE in every cell (SundialsOdeSolver::setExplicitPrestep; tulip.ode_optimise)
  void setOdeExplicitPrestep(bool on) { m_ode_explicit_prestep = on; }

  /// Dual energy of the stiff integration (SundialsOdeSolver::setDualEnergy): tulip.dual_energy_select, negative without
  void setOdeDualEnergy(Real select) { m_ode_dual_select = select; }

  /// Linear algebra of CVODE: TULIP's dense LU (SundialsOdeSolver::setFastDenseLU; tulip.cvode_fast_lu) and the reuse of
  /// the Jacobian between neighbouring cells (SundialsOdeSolver::setJacobianReuse; tulip.cvode_reuse_jacobian, gate
  /// tulip.cvode_reuse_jacobian_gate) in groups of group_per_level[lev] cells along x (the blocking factor of the level)
  void setOdeLinearAlgebra(bool fast_lu, bool reuse_jacobian, Real gate, std::vector<int> group_per_level) {
    m_ode_fast_lu = fast_lu;
    m_ode_reuse_jacobian = reuse_jacobian;
    m_ode_reuse_gate = gate;
    m_ode_reuse_group = std::move(group_per_level);
  }

  /// Electron-number rule applied to the summed rates of the stiff sources (see ElectronBookkeeping.H);
  /// registered by the solver when the electron model is `evolved`
  void setElectronBookkeeping(std::shared_ptr<ElectronBookkeeping> electrons) {
    m_electrons = std::move(electrons);
  }

  /// Forwards the per-level cell flags (immersed bodies) to every registered source
  void setCellFlags(const amrex::Vector<amrex::iMultiFab> *flags) {
    for (const auto &src : m_sources) {
      if (src)
        src->setCellFlags(flags);
    }
  }

  /// Returns the total number of registered source terms
  int numSources() const { return static_cast<int>(m_sources.size()); }

  /// Access all registered source terms
  const std::vector<std::shared_ptr<SourceTerm>> &getSources() const {
    return m_sources;
  }

  /// Returns count of registered non-stiff source terms
  /// Whether a non-stiff source is a force on the species (SourceTerm::isSpeciesForce, the generic force split)
  bool hasSpeciesForces() const {
    for (const auto &src : m_non_stiff_sources) {
      if (src && src->isSpeciesForce()) return true;
    }
    return false;
  }

  int numNonStiffSources() const {
    return static_cast<int>(m_non_stiff_sources.size());
  }

  /// Prints a summary of all active stiff (SUNDIALS CVODE) and non-stiff
  /// (Explicit RK) source terms.
  void printSummary() const {
    amrex::Print()
        << "========================================================\n";
    amrex::Print()
        << " IMEX Source Term Manager Summary                       \n";
    amrex::Print()
        << "========================================================\n";
    amrex::Print() << " Total Sources Registered: " << numSources() << "\n";

    amrex::Print() << " [STIFF SOURCES] (Integrated via SUNDIALS CVODE):\n";
    if (m_stiff_sources.empty()) {
      amrex::Print() << "   None\n";
    } else {
      for (const auto &src : m_stiff_sources) {
        amrex::Print() << "   - " << src->name() << "\n";
      }
    }

    amrex::Print() << " [NON-STIFF SOURCES] (Integrated via Explicit RK2):\n";
    if (m_non_stiff_sources.empty()) {
      amrex::Print() << "   None\n";
    } else {
      for (const auto &src : m_non_stiff_sources) {
        amrex::Print() << "   - " << src->name() << "\n";
      }
    }
    amrex::Print()
        << "========================================================\n";
  }

  /**
   * @brief Computes and sums net non-stiff physical source terms at spatial
   * coordinate (x, y, z).
   */
  void computeSourcesSpatial(const SpeciesRegistry &registry,
                             const Real *species_rho,
                             const Vector3 *species_vel,
                             const Real *species_pressure,
                             const MagneticState &mag_state,
                             MultifluidSource &total_source, Real x, Real y,
                             Real z, Real time, Real dt, bool forces_only = false) const {
    total_source.species.resize(registry.numSpecies());
    total_source.zero();

    MultifluidSource temp_source(registry.numSpecies());
    temp_source.electron_entropy = total_source.electron_entropy; // input of the sources that act on the electrons
    for (const auto &src : m_non_stiff_sources) {
      if (forces_only && !src->isSpeciesForce()) continue;   // (forces_only: the terms of the generic force split)
      temp_source.zero();
      src->computeSpatial(registry, species_rho, species_vel, species_pressure,
                          mag_state, temp_source, x, y, z, time, dt);
      total_source.add(temp_source);
    }
  }

  /**
   * @brief Prepares all physical source terms across the full AMR hierarchy synchronously.
   *
   * Ensures coupled multi-level physical processes (e.g. column ray-tracing with two-way
   * fine-to-coarse refluxing) are updated globally across all levels before any level
   * advances its local stiff ODEs.
   */
  void prepareHierarchy(const MultifluidState &state,
                        const amrex::Vector<amrex::Geometry> &geom,
                        int finest_level, Real time = 0.0,
                        Real dt = 0.0) const {
    for (const auto &src : m_stiff_sources) {
      if (src)
        src->prepareHierarchy(state, geom, finest_level, time, dt);
    }
    for (const auto &src : m_non_stiff_sources) {
      if (src)
        src->prepareHierarchy(state, geom, finest_level, time, dt);
    }
  }

  /**
   * @brief Composite-grid preparation for levels at different times (see SourceTerm::prepareComposite).
   */
  void prepareComposite(
      const MultifluidState &state,
      const amrex::Vector<amrex::Vector<const amrex::MultiFab *>> &rho,
      const amrex::Vector<amrex::Geometry> &geom, int finest_level, Real time,
      Real dt = 0.0) const {
    for (const auto &src : m_stiff_sources) {
      if (src)
        src->prepareComposite(state, rho, geom, finest_level, time, dt);
    }
    for (const auto &src : m_non_stiff_sources) {
      if (src)
        src->prepareComposite(state, rho, geom, finest_level, time, dt);
    }
  }

  /**
   * @brief Solves stiff physical source terms per cell across MultiFabs using
   * SUNDIALS CVODE.
   * @param state MultifluidState reference
   * @param lev AMR mesh level index
   * @param dt Time step size dt
   * @param geom Geometry for the AMR level
   * @param time Simulation physical time
   */
  void solveStiffSources(MultifluidState &state, int lev, Real dt,
                         const amrex::Geometry &geom, Real time = 0.0,
                         SundialsOdeStats *stats = nullptr,
                         const amrex::iMultiFab *skip_mask = nullptr) const {
    if (!m_stiff_sources.empty()) {
      // 1. Prepare stiff source terms on this mesh level (e.g. column optical depths)
      for (const auto &src : m_stiff_sources) {
        src->prepareStep(state, lev, geom, time, dt);
      }

      // 2. Dispatch cell-by-cell implicit ODE solve using SUNDIALS CVODE (BDF/Newton)
      SundialsOdeSolver ode_solver;
      ode_solver.setTolerances(m_ode_rtol, m_ode_atol_frac, m_ode_max_steps);
      ode_solver.setExplicitPrestep(m_ode_explicit_prestep);
      ode_solver.setDualEnergy(m_ode_dual_select);
      ode_solver.setFastDenseLU(m_ode_fast_lu);
      const int group = (lev >= 0 && lev < static_cast<int>(m_ode_reuse_group.size())) ? m_ode_reuse_group[lev] : 1;
      ode_solver.setJacobianReuse(m_ode_reuse_jacobian, m_ode_reuse_gate, group);
      ode_solver.setElectronBookkeeping(m_electrons.get());
      ode_solver.solveMultiFab(state, lev, dt, m_stiff_sources, time, stats, skip_mask);

      // 3. Synchronize periodic ghost cell boundaries after updating cell-centered conserved fields
      int num_sp = state.registry().numSpecies();
      for (int s = 0; s < num_sp; ++s) {
        state.speciesConserved(lev, s).FillBoundary(geom.periodicity());
      }
      state.magneticField(lev).FillBoundary(geom.periodicity());
      if (state.hasElectrons()) {
        state.electronEntropy(lev).FillBoundary(geom.periodicity());
      }
    }
  }

private:
  std::vector<std::shared_ptr<SourceTerm>>
      m_sources; ///< All registered sources
  std::vector<std::shared_ptr<SourceTerm>>
      m_non_stiff_sources; ///< Non-stiff sources (explicit RK)
  std::vector<std::shared_ptr<SourceTerm>>
      m_stiff_sources; ///< Stiff sources (SUNDIALS CVODE)
  Real m_ode_rtol{1.0e-6};
  Real m_ode_atol_frac{1.0e-12};
  long m_ode_max_steps{50000};
  bool m_ode_explicit_prestep{false};
  Real m_ode_dual_select{-1.0};
  bool m_ode_fast_lu{false};
  bool m_ode_reuse_jacobian{false};
  Real m_ode_reuse_gate{0.3};
  std::vector<int> m_ode_reuse_group;   ///< cells per reuse group on each level (empty: groups of 1, no reuse)
  std::shared_ptr<ElectronBookkeeping> m_electrons; ///< electron-number rule (null: electrons not evolved)
};

} // namespace Tulip

#endif // TULIP_SOURCE_MANAGER_H
