#ifndef TULIP_SUNDIALS_ODE_SOLVER_H
#define TULIP_SUNDIALS_ODE_SOLVER_H

/**
 * @file SundialsOdeSolver.H
 * @brief SUNDIALS CVODE wrapper for integrating stiff cell-local ODE physical source terms.
 * 
 * Provides cell-local and MultiFab-level stiff ODE integration using SUNDIALS CVODE (BDF solver).
 * Solves dy/dt = f_stiff(y, t) in each mesh cell over time step dt.
 *
 * References:
 *   Hindmarsh, Brown, Grant, et al. (2005), ACM Trans. Math. Softw. 31, 363; Gardner, Reynolds, Woodward & Balos (2022),
 *     ACM Trans. Math. Softw. 48, 31: SUNDIALS CVODE (variable-order BDF, modified Newton iteration, dense direct solver).
 *   Hairer & Wanner (1996), Solving Ordinary Differential Equations II, 2nd ed., Springer: BDF methods, difference-quotient
 *     Jacobians.
 *   Hairer, Norsett & Wanner (1993), Solving Ordinary Differential Equations I, 2nd ed., Springer: the embedded Heun-Euler pair
 *     of the explicit pre-step (tulip.ode_optimise).
 */

#include "src/Core/Types.H"
#include "src/Core/SpeciesRegistry.H"
#include "src/Core/MultifluidState.H"
#include "src/Physics/Sources/SourceTerm.H"

#include <sundials/sundials_types.h>
#include <vector>
#include <memory>

namespace Tulip {

class ElectronBookkeeping; // src/Physics/Sources/ElectronBookkeeping.H (included by SundialsOdeSolver.cpp)

/**
 * @struct SundialsOdeUserData
 * @brief User data context passed to SUNDIALS CVODE C-style callback function.
 *
 * Bridges the C++ object model (species registry, vector of active stiff source terms)
 * into CVODE's static C-function pointer interface (cvodeRhsFn).
 */
struct SundialsOdeUserData {
    const SpeciesRegistry* registry{nullptr};                           ///< Active species registry detailing physical charges, masses, and EOS
    const std::vector<std::shared_ptr<SourceTerm>>* stiff_sources{nullptr}; ///< Active stiff source terms to accumulate into dydt
    const ElectronBookkeeping* electrons{nullptr};                      ///< Electron-number rule applied to the summed rates (null: electrons not evolved)
    Real* y_full{nullptr};     ///< full cell state (species, field and GLM scalar held fixed, e_e): input of the sources
    Real* ydot_full{nullptr};  ///< rates of the full cell state
    int neq_full{0};           ///< length of the full cell state
    int mag_base{0};           ///< index of the first field component (= number of species x NUM_ODE_VARS)
    Real t_start{0.0};         ///< simulation time at the start of the integration (CVODE integrates from t = 0)
    void* jacobian{nullptr};   ///< Jacobian state of the workspace when TULIP forms the Jacobian (setJacobianReuse), else null
};

/// Summed right-hand side of all stiff sources of a cell, followed by the electron-number rule (ElectronBookkeeping).
/// This single function defines the ODE system of the cell for CVODE and for the screening of quiescent cells.
void evaluateStiffRates(const SpeciesRegistry& registry,
                        const std::vector<std::shared_ptr<SourceTerm>>& stiff_sources,
                        const ElectronBookkeeping* electrons, const Real* y, Real* dydt, Real time, int neq);

/**
 * @struct SundialsOdeStats
 * @brief Diagnostic counters accumulating SUNDIALS CVODE solver iterations and sub-steps.
 *
 * Tracks numerical performance, stiff integration difficulty, and fast-path effectiveness
 * across all cells and time steps.
 */
struct SundialsOdeStats {
    long num_steps{0};        ///< Total internal adaptive time-substeps taken by CVODE BDF integrator
    long num_rhs_evals{0};    ///< Total RHS evaluations (computeRHS calls) across all cells
    long num_lin_setups{0};   ///< Total Jacobian / linear solver factorization setups (SUNLinSol_Dense)
    long num_nonlin_iters{0}; ///< Total nonlinear (Newton-Raphson) iterations to solve implicit BDF stages
    long num_cells{0};        ///< Total mesh cells processed across valid FAB domains
    long num_cells_active{0}; ///< Total cells with active physics solved via CVODE BDF
    long num_cells_skipped{0};///< Total quiescent cells skipped via Tier 1 (isActive) or Tier 2 (zero-RHS) fast paths
    long num_cells_retried{0};///< Cells whose integration over dt failed once and succeeded with sub-intervals (see solveMultiFab)
    long num_cells_explicit{0};///< Active cells advanced by the explicit Heun-Euler pre-step instead of CVODE (tulip.ode_optimise), a subset of num_cells_active
    long max_steps_cell{0};   ///< Maximum internal sub-steps taken by any single cell during the timestep
    long max_nonlin_cell{0};  ///< Maximum Newton iterations taken by any single cell during the timestep
    long num_jac_evals{0};    ///< Jacobians requested by CVODE (formed by difference quotients or reused, setJacobianReuse)
    long num_jac_reused{0};   ///< of these, Jacobians taken over from the previous cell of the group (setJacobianReuse)

    /// Resets all diagnostic iteration and step counters to zero at the start of a timestep
    void reset() {
        num_steps = 0;
        num_rhs_evals = 0;
        num_lin_setups = 0;
        num_nonlin_iters = 0;
        num_cells = 0;
        num_cells_active = 0;
        num_cells_skipped = 0;
        num_cells_retried = 0;
        num_cells_explicit = 0;
        max_steps_cell = 0;
        max_nonlin_cell = 0;
        num_jac_evals = 0;
        num_jac_reused = 0;
    }

    /// Thread-safe accumulation of OpenMP thread-local or FAB-local statistics into master stats
    void add(const SundialsOdeStats& other) {
        num_steps += other.num_steps;
        num_rhs_evals += other.num_rhs_evals;
        num_lin_setups += other.num_lin_setups;
        num_nonlin_iters += other.num_nonlin_iters;
        num_cells += other.num_cells;
        num_cells_active += other.num_cells_active;
        num_cells_skipped += other.num_cells_skipped;
        num_cells_retried += other.num_cells_retried;
        num_cells_explicit += other.num_cells_explicit;
        max_steps_cell = std::max(max_steps_cell, other.max_steps_cell);
        max_nonlin_cell = std::max(max_nonlin_cell, other.max_nonlin_cell);
        num_jac_evals += other.num_jac_evals;
        num_jac_reused += other.num_jac_reused;
    }
};

/**
 * @class SundialsOdeSolver
 * @brief Encapsulates SUNDIALS CVODE solver engine for stiff multi-fluid source terms.
 */
class SundialsOdeSolver {
public:
    SundialsOdeSolver();
    ~SundialsOdeSolver();
    SundialsOdeSolver(const SundialsOdeSolver&) = delete;
    SundialsOdeSolver& operator=(const SundialsOdeSolver&) = delete;

    /**
     * @brief Tolerances of solveMultiFab.
     * @param rtol      relative tolerance of every component
     * @param atol_frac absolute tolerance as a fraction of the cell total of the component's group (see cellAbsTolerances)
     * @param max_steps maximum number of internal CVODE steps per integration
     */
    void setTolerances(Real rtol, Real atol_frac, long max_steps) { m_rtol = rtol; m_atol_frac = atol_frac; m_max_steps = max_steps; }

    /**
     * @brief Explicit pre-step (tulip.ode_optimise): before CVODE, a cell takes one step of the embedded Heun-Euler pair
     *
     * With f0 = f(y) and f1 = f(y + dt f0) the Euler step has the local error estimate err = dt (f1 - f0) / 2. If its weighted
     * RMS norm over the CVODE unknowns, with the weights rtol |y| + atol of CVODE (cellAbsTolerances) and the norm of CVODE,
     * is below 1, the cell takes the Heun step y + dt (f0 + f1) / 2 (2 right-hand-side evaluations, f0 is the one of the
     * screening); otherwise, and if the Heun result has a negative density or energy or a non-finite value, CVODE integrates
     * the cell from the unchanged state. A stiff cell away from equilibrium has a large f1 - f0 and is not accepted (one at
     * equilibrium to within the tolerances is, and barely changes). The test uses only the summed rates (evaluateStiffRates),
     * so it is the same for any number of fluids and reactions; the sources are sums of exchange terms, so the step conserves
     * what they conserve. Off unless set; the run key tulip.ode_optimise (SolverRuntimeParameters.cpp) sets it, on by default.
     */
    void setExplicitPrestep(bool on) { m_explicit_prestep = on; }

    /**
     * @brief Linear solver of the Newton iterations (tulip.cvode_fast_lu)
     *
     * on: TULIP's dense LU with partial pivoting on the contiguous column-major storage of the SUNDIALS dense matrix (the
     * algorithm, pivot choice and order of operations of SUNDIALS' dense LU, SUNDlsMat_denseGETRF/GETRS, without the array of
     * column pointers, the generic index type and the calls through the library); off: SUNLinSol_Dense. Any size.
     */
    void setFastDenseLU(bool on) { m_fast_lu = on; }

    /**
     * @brief Reuse of the Jacobian between neighbouring cells (tulip.cvode_reuse_jacobian, tulip.cvode_reuse_jacobian_gate)
     *
     * CVODE starts every cell afresh (CVodeReInit) and forms a difference-quotient Jacobian of n_ode right-hand sides. With
     * reuse on, TULIP supplies the Jacobian (CVodeSetJacFn): the same difference quotients as CVODE's internal dense Jacobian
     * (cvLsDenseDQJac: increments max(sqrt(eps) |y_j|, minInc / w_j)), except that the first Jacobian a cell asks for is the
     * last one formed in the previous cell of its group, if every component of the cell state is within `gate` of the state
     * at which that Jacobian was formed (densities and energies relative to their own value, momenta relative to
     * sqrt(2 rho E) of their species, the electron energy relative to its value). The Jacobian only enters the Newton matrix:
     * the solution is still accepted by CVODE's convergence and error tests at the requested tolerances, and a Newton
     * failure makes CVODE ask for a fresh Jacobian, which is then formed by difference quotients.
     *
     * Groups are runs of `group` cells along x, aligned to multiples of `group` in the index space of the level (the
     * blocking factor of the level: every box edge lies on a multiple of it), and never extend over two boxes or two rows.
     * The cells that share a Jacobian are therefore the same for any number of processes and any box decomposition, and
     * a group of 1 never reuses. The saved Jacobian lives in this solver object, i.e. one level and one stiff half step.
     */
    void setJacobianReuse(bool on, Real gate, int group) {
        m_jac_reuse = on;
        m_jac_reuse_gate = gate;
        m_jac_reuse_group = group > 0 ? group : 1;
    }

    /**
     * @brief Dual energy (tulip.dual_energy_select; negative: off). In a cell where the pressure of a species comes from its
     *        advanced internal energy e (thermalEnergy, Floors.H), the integration starts from E' = e + rho u^2 / 2 so that the
     *        sources see the temperature of e, and the conserved E receives the change of E' only (E - E' is kept).
     */
    void setDualEnergy(Real select) { m_dual_select = select; }

    /// Electron-number rule applied by solveMultiFab to the summed rates (nullptr: electrons not evolved)
    void setElectronBookkeeping(const ElectronBookkeeping* electrons) { m_electrons = electrons; }

    /**
     * @brief Absolute tolerance of every component of a cell state y (the electron slot holds e_e).
     *
     * A single absolute tolerance in code units cannot serve a state that contains densities from 1 to 1e-12: components
     * below it would have no error control at all. Two scales are used instead:
     *   - the cell total of the component's physical group at the start of the integration, G (densities: sum_s rho_s;
     *     energies, species and electron: sum_s E_s + e_e; momenta: sqrt(2 rho_tot E_tot); field and GLM scalar:
     *     sqrt(B^2 + psi^2 + 2 E_tot)), giving the ceiling  atol_frac * G;
     *   - the component's own natural scale S_i (rho_s; E_s or e_e; sqrt(2 rho_s E_s) for the momenta; G for the field),
     *     giving  0.01 * rtol * S_i.
     * The tolerance is the smaller of the two, but never below 1e-6 * atol_frac * G (a component that is zero at the start
     * still has a positive error weight). A trace species is therefore integrated with relative accuracy rtol, down to a
     * mass fraction of about 1e-4 atol_frac / rtol (1e-10 for the defaults), and the dominant components are controlled
     * to atol_frac of the cell total. (The field and GLM entries are computed for completeness; solveCell does not integrate
     * these components.)
     */
    static std::vector<Real> cellAbsTolerances(const Real* y, int num_species, bool has_ee, Real atol_frac, Real rtol);

    /**
     * @brief Explicit Heun-Euler step of one cell (the pre-step of setExplicitPrestep)
     * @param y     full cell state; replaced by the Heun step y + dt (f0 + f1) / 2 if the step is accepted, else unchanged
     * @param f0    rates at y (evaluateStiffRates)
     * @param atol  absolute tolerances of the cell (cellAbsTolerances), rtol the relative tolerance
     * @param time  simulation time at the start of the step
     * @return true if the weighted RMS norm of the Euler error estimate dt (f1 - f0) / 2 over the CVODE unknowns (all but the
     *         field and GLM scalar) is below 1 and the result is finite with non-negative densities and energies
     */
    static bool explicitHeunStep(const SpeciesRegistry& registry, const std::vector<std::shared_ptr<SourceTerm>>& stiff_sources,
                                 const ElectronBookkeeping* electrons, std::vector<Real>& y, const std::vector<Real>& f0,
                                 const std::vector<Real>& atol, Real rtol, Real dt, Real time, bool has_ee);

    /**
     * @brief Solves the stiff cell ODE dy/dt = f_stiff(y) over [0, dt] with CVODE (BDF, Newton, dense linear solver).
     *
     * CVODE integrates only the components that the stiff sources change: the species and, if evolved, the electron energy.
     * The magnetic field and the GLM scalar (4 components) are held fixed and passed to the sources as part of the full cell
     * state; a source that returned a non-zero rate for them would stop the run (amrex::Abort).
     *
     * The CVODE objects (SUNDIALS context, state and tolerance vectors, integrator memory, dense matrix and linear solver)
     * are created at the first call and reused by the following calls of the same solver object: each cell restarts the
     * integrator with CVodeReInit, which resets the step size, the order, the history, the Jacobian and all counters, so
     * the result is that of a freshly created integrator. They are rebuilt only if neq changes. A solver object must
     * therefore not be used by several threads at the same time.
     *
     * @param y_data    cell state (5 per species, 4 field components, e_e if the electrons are evolved); overwritten
     *                  with the solution on success and left unchanged on failure
     * @param neq       length of y_data: numSpecies * NUM_ODE_VARS + NUM_MAG_VARS (+1 with the electron energy)
     * @param reltol    relative tolerance
     * @param abstol    absolute tolerance of every component of y_data (length neq; the field entries are not used)
     * @param max_steps maximum number of internal steps (CVodeSetMaxNumSteps)
     * @return true if CVODE reached dt
     */
    bool solveCell(
        Real* y_data,
        int neq,
        Real dt,
        const SpeciesRegistry& registry,
        const std::vector<std::shared_ptr<SourceTerm>>& stiff_sources,
        Real reltol,
        const std::vector<Real>& abstol,
        long max_steps,
        SundialsOdeStats* stats = nullptr,
        const ElectronBookkeeping* electrons = nullptr,
        Real t_start = 0.0) const;

    /**
     * @brief Integrates the stiff sources of every cell of level lev over dt.
     *
     * Per FAB: the sources receive the FAB context; per cell: the state is packed (S_e -> e_e), quiescent cells are
     * skipped (Tier 1: no source is active; Tier 2: the summed rates vanish identically), and the others are integrated
     * with solveCell. A cell whose integration over dt fails is integrated again from its initial state in 4 and then
     * 16 equal sub-intervals; if that fails too, the run stops with the cell's state (amrex::Abort): a cell is never left
     * without its stiff sources.
     *
     * @param time Simulation time at the start of the integration: the sources receive time + t, t in [0, dt]
     * @param skip_mask Optional per-cell mask (same grids as the state, no ghost cells): cells where it is non-zero are
     *        not integrated (cells covered by a finer level, whose values are replaced by the average-down, and
     *        immersed-body cells, whose values are reset by the internal boundary condition).
     */
    void solveMultiFab(
        MultifluidState& state,
        int lev,
        Real dt,
        const std::vector<std::shared_ptr<SourceTerm>>& stiff_sources,
        Real time,
        SundialsOdeStats* stats = nullptr,
        const amrex::iMultiFab* skip_mask = nullptr) const;

private:
    Real m_rtol{1.0e-6};
    Real m_atol_frac{1.0e-12};
    long m_max_steps{50000};
    bool m_explicit_prestep{false};
    bool m_fast_lu{false};
    bool m_jac_reuse{false};
    Real m_jac_reuse_gate{0.3};
    int m_jac_reuse_group{1};
    const ElectronBookkeeping* m_electrons{nullptr};
    Real m_dual_select{-1.0};

    struct CvodeWorkspace;                          ///< CVODE objects reused from cell to cell (SundialsOdeSolver.cpp)
    mutable std::unique_ptr<CvodeWorkspace> m_ws;   ///< created at the first solveCell, rebuilt if neq changes
};

} // namespace Tulip

#endif // TULIP_SUNDIALS_ODE_SOLVER_H
