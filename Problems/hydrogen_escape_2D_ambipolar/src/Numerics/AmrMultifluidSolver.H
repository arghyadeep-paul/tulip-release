#ifndef TULIP_AMR_MULTIFLUID_SOLVER_H
#define TULIP_AMR_MULTIFLUID_SOLVER_H

/**
 * @file AmrMultifluidSolver.H
 * @brief Core AMR multi-fluid MHD solver orchestrator inheriting from amrex::AmrCore.
 * 
 * Manages:
 * 1. AMReX mesh hierarchy (`AmrCore` virtual method overrides for level creation, remaking, clearing, and error tagging).
 * 2. Multi-level time stepping loop using 2nd-order Total Variation Diminishing Runge-Kutta (TVD-RK2).
 * 3. Face-flux computation on all levels, conservative coarse-fine refluxing, and RHS assembly
 *    (`computeRHSHierarchy`), FillPatch ghost cell exchange, and boundary conditions.
 * 4. Dedner GLM divergence cleaning, the Lorentz force of the ion species, the implicit
 *    gyro coupling of the ion species, and the conservative total-energy correction.
 * 5. AMReX MultiLevel Plotfile export (`writePlotfile`).
 */

#include "src/Core/MultifluidState.H"
#include "src/Physics/Closures/ElectronPressure.H"
#include "src/Physics/Sources/AbsorbingLayerSource.H"
#include "src/Numerics/SourceManager.H"
#include "src/Numerics/Reconstruction.H"
#include "src/Core/ProblemInterface.H"
#include "src/Numerics/PlasmaRiemann.H"
#include "src/Numerics/GyroCoupling.H"
#include "src/Shell/CellMetric.H"
#include "src/Shell/ShellCoupling.H"
#include "src/Shell/ShellRays.H"

#include <AMReX_AmrCore.H>
#include <fstream>
#include <functional>
#include <memory>
#include <AMReX_YAFluxRegister.H>
#include <memory>
#include <array>
#include <vector>
#include <AMReX_iMultiFab.H>
#include <AMReX_PlotFileUtil.H>
#include <AMReX_BCRec.H>

namespace Tulip {

/// Mode of the conservative total-energy correction of the split formulation
enum class EnergyCorrection {
    All,    ///< delta = E_tot - sum_s E_s - B^2/2 is returned to the ions as heat in every cell
    Shocks, ///< ... only in cells flagged by the compressive-shock sensor
    Off     ///< species energies are purely hydrodynamic (no energy correction)
};

/// Component layout of the face-flux MultiFabs (one set per direction):
/// species s -> 5 hydrodynamic fluxes; (Bx,By,Bz,psi); 3 momentum fluxes of the plasma stress (Maxwell stress, plus
/// the electron pressure p_e on the diagonal when the electrons are evolved without the ambipolar split); 1 magnetic-energy flux;
/// 1 electron entropy flux K_e F_ne; 1 electron enthalpy flux (e_e + p_e) u_e; 3 momentum fluxes of the electron pressure p_e I
/// with the ambipolar split (the face p_e on the diagonal; zero otherwise). With the split p_e is kept apart from the Maxwell stress
/// so that its refluxed value and its reflux correction act on all species by mass, like the rest of the fluid-step ambipolar force.
struct FluxLayout {
    int nsp{0};
    int nps{0};   ///< species with a pressure stress of their own (the pressure split, tulip.pressure_split: nsp; 0 otherwise)
    int nuf{0};   ///< species with a face velocity (dual energy: nsp; 0 otherwise)
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE int species(int s) const { return s * NUM_FLUID_VARS; }
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE int mag() const { return nsp * NUM_FLUID_VARS; }
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE int maxwell() const { return mag() + NUM_MAG_VARS; }
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE int poynting() const { return maxwell() + 3; }
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE int electron() const { return poynting() + 1; }    ///< entropy flux
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE int enthalpy() const { return electron() + 1; }    ///< enthalpy flux
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE int pe() const { return enthalpy() + 1; }          ///< electron pressure stress (3)
    /// Pressure split: the face pressure of species s as the flux of its momentum along the face normal (3 components, the
    /// normal one nonzero), removed from the species momentum flux and given to all species by mass in assembleRHS
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE int pstress(int s) const { return pe() + 3 + 3 * s; }
    /// Dual energy: the face velocity of species s along the face normal (the velocity of its mass flux), for the work -p div u
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE int uface(int s) const { return pe() + 3 + 3 * nps + s; }
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE int ncomp() const { return pe() + 3 + 3 * nps + nuf; }
};

/// Components of the cell-centred bulk-plasma / electron state of FaceFluxData::bulk
namespace BulkComp {
constexpr int rho = 0;      ///< rho_b = sum_s rho_s (charged species)
constexpr int ux = 1;       ///< charge-weighted velocity u_+ (3 components)
constexpr int p = 4;        ///< p_b = sum_s p_s (charged species)
constexpr int gamma = 5;    ///< gamma_b = sum_s gamma_s p_s / p_b
constexpr int n_e = 6;      ///< electron number density sum_s Z_s n_s
constexpr int p_e = 7;      ///< electron pressure (0 without evolved electrons)
constexpr int K_e = 8;      ///< electron adiabat K_e = S_e / n_e
constexpr int T_e = 9;      ///< electron temperature p_e / n_e
constexpr int rho_w = 10;   ///< Lorentz split: mass density of all species (0 without the split)
constexpr int gp_w = 11;    ///< Lorentz split: sum_s gamma_s p_s + gamma_e p_e over all species (0 without the split)
constexpr int count = 12;
} // namespace BulkComp

/// Species constants for ionNeutralCell (filled on the host from the registry)
struct IonNeutralConsts {
  int num_sp{0};
  bool collisions{false};                      ///< MultiFluidCollisionEngine registered (config.enable_collisional_coupling)
  amrex::GpuArray<Real, kMaxSpecies> gam{};    ///< adiabatic index
  amrex::GpuArray<Real, kMaxSpecies> mass{};   ///< particle mass m_s
  amrex::GpuArray<Real, kMaxSpecies> tp{};     ///< thermal particles per particle (temperature T_s = p_s m_s / (tp rho_s))
  amrex::GpuArray<Real, kMaxSpecies> qm{};     ///< Z_s / m_s (charge fractions f_s and the charge-weighted velocity u_+)
  amrex::GpuArray<int, kMaxSpecies> chg{};     ///< 1 for a charged species
};

/// Per-level storage of one stage's face fluxes and the cell data needed to assemble the RHS.
struct FaceFluxData {
    std::array<amrex::MultiFab, AMREX_SPACEDIM> flux; ///< face-centred fluxes, one MultiFab per direction
    amrex::MultiFab bulk;                             ///< bulk plasma and electron state, BulkComp::count components, 2 ghost cells
};

/**
 * @class AmrMultifluidSolver
 * @brief Master solver class driving adaptive mesh refinement and multi-fluid MHD time integration.
 */
class AmrMultifluidSolver : public amrex::AmrCore {
public:
    AmrMultifluidSolver();
    ~AmrMultifluidSolver() override = default;

    // =========================================================================
    // Spherical shell (src/Numerics/SolverShell.cpp): the solver on the grid of ShellGrid.H, and its coupling to the Cartesian hierarchy
    // =========================================================================
#if (AMREX_SPACEDIM == 3)
    /// The solver of the shell (one level, the index geometry of `grid`); parent: the Cartesian solver of the run
    AmrMultifluidSolver(std::unique_ptr<Shell::Grid> grid, const amrex::AmrInfo& info, const AmrMultifluidSolver& parent);
#endif
    /// Geometry of the cells of level lev for the device kernels
    CellMetric cellMetric(int lev) const;
    /// Some cells are not advanced: an immersed body, or the region that belongs to the shell
    bool hasExcludedCells() const {
        return m_physics_config.has_obstacle || (m_internal_bc_type != InternalBoundaryType::None) || m_coupling.r_interface > 0.0;
    }
    /// Radial boundaries of the shell for the reconstruction
    ShellRadialEdges shellRadialEdges() const;
    /// Radial component of the species forces per unit mass (gas at rest), one radial ghost cell
    void computeRadialAcceleration(int lev, Real time, amrex::MultiFab& g) const;
    /// Ghost cells of the shell: radial boundary conditions, then the joints of the panels
    void fillShellGhosts(Real time);
    /// Ghost cells across the joints of the panels for a cell-centred field (nothing on the Cartesian grid)
    void fillShellPanels(amrex::MultiFab& mf, int comp, int nc, const std::vector<int>& positive) const;
    /// One flux through every face on a joint of two panels (nothing on the Cartesian grid)
    void matchShellFluxes(FaceFluxData& ff) const;
    /// ambipolarRate on the shell
    void ambipolarRateShell(Real time, const amrex::MultiFab& acoef, amrex::MultiFab& rate) const;

    /// Reads the keys shell.* and creates the shell solver if shell.r_interface or shell.alone is given
    void createShell();
    /// Hooks that the boundaries shell.inner_bc and shell.outer_bc need: sets userdef if one of them takes its state from
    /// ProblemUserBoundary, body if the inner one takes it from ProblemObstacle
    static void shellBoundaryHooks(bool& userdef, bool& body);
    /// State of the shell at the start of the run, or from the restart file; exchange of the boundary states
    void initShell(const std::string& restart_file);
    /// The shell advances alone (shell.alone)
    void evolveShellAlone(Real target_time, int max_steps);
    /// Before a coarse step: boundary state of the shell, flux correction, shell to time + dt, its solution in the covered cells
    void coupleShell(Real time, Real dt);
    /// After the coarse step: the change of the content between the sphere and the staircase of the interface (SolverShell.cpp)
    void closeInterfaceStep();
    std::vector<Real> gapContent(int lev);
    /// Content of the coarsest cells cut by the interface, before (-1) and after (+1) a regrid
    void addInterfaceRegion(Real sign);
    void addCellContent(int lev, int box, int i, int j, int k, Real w, std::vector<Real>& q) const;
    /// Sub-steps of the shell to t_end; returns their number
    int advanceShellTo(Real t_end);
    /// The shell solution in the covered cells of level lev (part of applyInternalBoundary)
    void applyShellState(int lev, Real time);
    /// Mass fluxes through the interface: out of the shell (shell solver) / into the Cartesian grid, weight w_dt
    void accumulateInterfaceFlux(int lev, Real w_dt, const FaceFluxData& ff);
    void writeShellState(const std::string& dir) const;
    void readShellState(const std::string& dir);
    bool isShell() const { return m_is_shell; }

    // =========================================================================
    // Core Simulation Orchestration
    // =========================================================================

    /// Initializes simulation mesh grids and sets initial problem states (from scratch or restart).
    /// Sets up SpeciesRegistry, physics configurations, allocates Level 0, and runs ProblemInitCell.
    void initSimulation();
    /// Regrid of the whole hierarchy at the current time and the synchronization that follows it (evolve loop, restart)
    void regridHierarchy();
    /// Raises amr.n_proper to the nesting needed by the ghost-cell interpolation of the fine levels
    void ensureProperNesting();
    /// True if every fine level's ghost-cell interpolation finds all its coarse cells in the next coarser level
    bool gridsProperlyNested(bool report = false) const;
    /// Coarse cells needed by the ghost-cell interpolation of level lev that no grid of level lev-1 covers
    long uncoveredCoarseCells(int lev) const;
    /// Ghost cells of level lev from all coarser levels at one time (only while m_nesting_repair)
    void fillPatchAllLevels(int lev, Real time, const std::function<amrex::MultiFab &(int)> &level_mf, int ncomp,
                            const amrex::Vector<amrex::BCRec> &bcrec);

    /// Restores full simulation AMR hierarchy and conserved states from an existing plotfile directory.
    void restart(const std::string& restart_file);

    /// The plotfile with the largest simulation time among those with the given prefix (which may contain a directory)
    static std::string findLatestPlotfile(const std::string& prefix);

    /**
     * @brief Evolves the simulation forward in time up to target_time or max_steps.
     * Main time-stepping loop: computes CFL dt, advances TVD-RK2 step, writes plotfiles, and handles AMR regridding.
     * @param target_time Maximum physical time t_stop
     * @param max_steps Maximum number of time integration steps
     */
    void evolve(Real target_time, int max_steps);

    // =========================================================================
    // AMReX AmrCore Virtual Function Overrides
    // =========================================================================
    /// Allocates MultiFab data on level lev during initial simulation setup and fills with ProblemInitCell
    void MakeNewLevelFromScratch(int lev, Real time, const amrex::BoxArray& ba, const amrex::DistributionMapping& dm) override;

    /// Creates newly refined AMR level lev by interpolating conserved states from coarse level lev-1
    void MakeNewLevelFromCoarse(int lev, Real time, const amrex::BoxArray& ba, const amrex::DistributionMapping& dm) override;

    /// Re-allocates MultiFab data on level lev following AMR regrid and copies overlapping valid states
    void RemakeLevel(int lev, Real time, const amrex::BoxArray& ba, const amrex::DistributionMapping& dm) override;

    /// Deallocates all MultiFab containers on level lev when a refined level is destroyed
    void ClearLevel(int lev) override;

    /// Tags cells requiring mesh refinement to level lev+1 using ProblemTagCell or density gradient detectors
    void ErrorEst(int lev, amrex::TagBoxArray& tags, Real time, int ngrow) override;

    // =========================================================================
    // Time Integration & CFL Stability
    // =========================================================================

    /// Computes stable CFL-constrained time step dt across all active AMR levels dt = min_lev(dt_lev)
    Real computeTimeStep();

    /// Computes stable CFL-constrained time step dt on a specific AMR level based on max wave speed and dx
    Real computeTimeStep(int lev);

    /**
     * @brief Advances the state by dt on all levels (common time step, no subcycling):
     * Strang half step (CVODE stiff sources, implicit ion gyro coupling) -> absorbing layer dt/2, GLM damping dt/2 ->
     * SSP-RK2 with face fluxes, refluxing, source terms, total-energy correction and floors ->
     * GLM damping dt/2, absorbing layer dt/2 -> Strang half step (gyro coupling, CVODE stiff sources).
     */
    void advanceStep(Real dt);

    // =========================================================================
    // Subcycled time integration (Berger-Colella): level lev advances with dt_lev = dt_0 / prod(refinement ratios)
    // and the levels synchronize at the end of every coarse step (tulip.subcycling = 1, default).
    // =========================================================================

    /// Largest coarse step for which every level satisfies its CFL condition: min_lev( prod_{k<=lev} r_k * dt_lev^CFL )
    Real computeCoarseTimeStep();

    /// Advances all levels over one coarse step dt0 (recursive subcycling, reflux and synchronization)
    void advanceCoarseStep(Real dt0);

    /**
     * @brief Advances level lev from `time` to `time + dt` and, recursively, all finer levels with ref_ratio sub-steps.
     *
     * Sequence on level lev (Strang splitting per level):
     *   1. stiff half step dt/2 (rays on the composite grid, CVODE, gyro coupling) on the cells not covered by finer levels
     *   2. SSP-RK2 hydrodynamic step dt (ghost cells from the coarse level interpolated in time; fluxes added to the registers),
     *      between two half steps of the absorbing layer, the damping of psi and the ambipolar super time stepping
     *   3. the finer levels advance ref_ratio sub-steps of dt / ref_ratio
     *   4. synchronization: average down, reflux correction of the coarse cells next to the fine grids
     *   5. stiff half step dt/2 at `time + dt`
     */
    void advanceLevelSubcycled(int lev, Real time, Real dt);

    /// Stiff half step on level lev: rays on the composite grid at `time`, CVODE sources, gyro coupling, floors
    void stiffHalfStepLevel(int lev, Real time, Real dt_half, bool gyro_first);

    /// Hydrodynamic SSP-RK2 step of level lev (total-energy correction, floors); accumulates the flux registers
    void hydroStepLevel(int lev, Real time, Real dt);

    /// Synchronizes level lev with level lev+1: average down and reflux correction (conservative at coarse-fine faces)
    void syncLevelWithFiner(int lev, Real time);
    /// After the reflux of level lev: a species left with a negative density in a cell takes the missing mass back from its
    /// neighbours of the same level (conservative; SolverFloorsEnergy.cpp)
    void redistributeOverdraft(int lev, Real time);

    /// (Re)defines the flux registers of every fine level when the grids changed
    void defineFluxRegisters();

    /// Copies the state of level lev (valid + ghost cells) for the time interpolation of the next finer level
    void saveOldState(int lev, Real time);

    /// Rays on the composite grid at `time` as seen from level lev (coarser levels interpolated in time)
    void prepareRadiationAt(int lev, Real time);

    /// Writes native AMReX plotfile directory for visualization in VisIt / ParaView / yt
    void writePlotfile();

    /// Updates plots.visit time-series file for visualization in VisIt
    void updateVisitFile();

    // =========================================================================
    // Boundary Conditions
    // =========================================================================

    // Boundary condition types (public for NVCC extended device lambda capture)
    enum class BoundaryType {
        Periodic,     ///< Standard periodic wrap-around
        ZeroGradient, ///< Neumann zero-gradient outflow (d/dn = 0)
        Reflective,   ///< Solid wall with normal velocity inverted
        UserDef,      ///< User-defined boundary evaluated via ProblemUserBoundary hook
        Absorbing,    ///< Numerical sponge absorbing layer relaxing toward reference state
        Diode,        ///< Zero-gradient outflow; the normal velocity of a ghost state flowing into the domain is set to zero
        Body,         ///< Shell only: the state of ProblemObstacle (the immersed body)
        BodyFlow,     ///< Shell only: density and pressure of ProblemObstacle, the velocity continued from the first cell
        External,     ///< Shell only: the solution of the Cartesian hierarchy
        OpenInflow    ///< Zero-gradient outflow; a ghost state flowing into the domain is replaced by the ProblemUserBoundary state
    };

    // Internal obstacle boundary types (public for NVCC extended device lambda capture)
    enum class InternalBoundaryType {
        None,   ///< No internal immersed boundary
        Fixed   ///< Fixed prescribed obstacle state
    };

    static BoundaryType parseBoundaryType(const std::string& str);
    static InternalBoundaryType parseInternalBoundaryType(const std::string& str);

    /// Parses runtime simulation configuration from input file via amrex::ParmParse
    void readParameters();

    /// Aborts if a key of the deck was not read by anything (unknown, misspelled or obsolete key)
    void checkInputs() const;

    /// Fills ghost cells across level boundaries (FillPatchTwoLevels) and physical boundaries (Neumann outflow)
    void fillGhostCells(int lev, Real time);

    /// Enforces prescribed physical state for cells inside the internal boundary (if any)
    void applyInternalBoundary(int lev, Real time);

    /// Flags cells belonging to internal boundaries with CellFlags::InternalBoundary
    void tagInternalBoundaryCells(int lev, Real time);

    /// Sets RHS to zero in cells marked with CellFlags::InternalBoundary
    void resetInternalBoundaryRHS(int lev, Real time, amrex::Vector<amrex::MultiFab>& rhs_species, amrex::MultiFab& rhs_mag,
                                  amrex::MultiFab* rhs_ee = nullptr, amrex::MultiFab* rhs_etot = nullptr);

    /// Computes domain-wide maximum signal speed for dynamic c_h speed and CFL stability
    Real computeMaxSignalSpeed(int lev);

    /// True if the magnetic field is evolved (at least one charged species): GLM divergence cleaning is then always active
    bool glmActive() const { return m_state.registry().numChargedSpecies() > 0; }

    /// Sets the GLM speed c_h = max over all levels of computeMaxSignalSpeed (0 if !glmActive()); called before dt is chosen
    void computeGLMSpeed();

    /// gamma_e p_e of every valid cell of level lev (0 without evolved electrons): the electron contribution to the
    /// ion-acoustic speed c_ia^2 = (gamma_b p_b + gamma_e p_e) / rho_b
    amrex::MultiFab electronAcousticTerm(int lev) const;

    /// Applies 2nd-order Strang split parabolic damping for Dedner GLM psi scalar: psi *= exp(-alpha * ch / dx * dt)
    void applyGLMStrangSource(int lev, Real time, Real dt_sub);

    /// Absorbing layer over dt_sub: U -> U_ref + (U - U_ref) exp(-nu dt_sub) in its cells (nothing without a layer; SolverBoundaries.cpp).
    /// skip_covered: not in the cells that the next finer level covers (they already hold the average of its state)
    void applyAbsorbingLayer(int lev, Real time, Real dt_sub, bool skip_covered = false);

    /**
     * @brief Evaluates RHS = -div(F) + S on every AMR level with conservative coarse-fine coupling:
     * face fluxes on all levels, refluxing from fine to coarse, divergences and sources.
     * @param time Current stage time
     * @param dt Time step size
     * @param[out] rhs_species rhs_species[lev][s]: species RHS (6 components)
     * @param[out] rhs_mag rhs_mag[lev]: (Bx, By, Bz, psi) RHS
     * @param rhs_ee Optional RHS of the electron entropy density S_e (= -div of the entropy flux)
     * @param rhs_etot Optional RHS of the total energy sum_s E_s + e_e + B^2/2 (split formulation)
     * @param shock_flag Optional shock-sensor flags (energy-correction mode "shocks")
     */
    void computeRHSHierarchy(Real time, Real dt,
                             amrex::Vector<amrex::Vector<amrex::MultiFab>>& rhs_species,
                             amrex::Vector<amrex::MultiFab>& rhs_mag,
                             amrex::Vector<amrex::MultiFab>* rhs_ee,
                             amrex::Vector<amrex::MultiFab>* rhs_etot,
                             amrex::Vector<amrex::MultiFab>* shock_flag);

    /// Computes all face fluxes of level lev (species, field, Maxwell stress, magnetic energy, electron energy)
    void computeFaceFluxes(int lev, Real time, FaceFluxData& ff);

    /// Replaces coarse face fluxes at coarse-fine interfaces by the area average of the fine fluxes
    void refluxFaceFluxes(amrex::Vector<FaceFluxData>& ffs);

    /// Assembles RHS = -div(F) + S on level lev from the (refluxed) face fluxes
    void assembleRHS(int lev, Real time, Real dt, FaceFluxData& ff,
                     amrex::Vector<amrex::MultiFab>& rhs_species, amrex::MultiFab& rhs_mag,
                     amrex::MultiFab* rhs_ee, amrex::MultiFab* rhs_etot,
                     amrex::MultiFab* shock_flag);
    /// Diagnostic of the generic force split (tulip.warnings): explicit relative forces between coupled species (SolverRHS.cpp)
    void diagnoseExplicitDrift(int lev, Real dt, const amrex::Vector<amrex::MultiFab>& rhs_species);
    /// Outflow through userdef faces (SolverBoundaries.cpp): step-line tag "| userdef outflow <face> n/N" (level-0 cells next to the
    /// face with outgoing gas / cells of the face), empty if none; a one-time explanation is printed
    std::string userdefOutflowTag();
    bool m_userdef_outflow_warned{false};
    amrex::Vector<long> m_drift_diag_step;                ///< coarse step of the last diagnostic of each level
    long m_drift_warnings{0};                             ///< diagnostics that found explicit relative forces

    /// Total energy density sum_s E_s + e_e + B^2/2 (split formulation; e_e from the entropy `ee` if the electrons are evolved)
    void computeTotalEnergy(const std::vector<const amrex::MultiFab*>& cons,
                            const amrex::MultiFab& mag, const amrex::MultiFab* ee, amrex::MultiFab& etot);

    /// Returns delta = E_tot - sum_s E_s - e_e - B^2/2 to the charged species and the electrons as heat with equal
    /// temperature increments (split formulation)
    void applyEnergyCorrection(const std::vector<amrex::MultiFab*>& cons,
                               const amrex::MultiFab& mag, amrex::MultiFab* ee, const amrex::MultiFab& etot,
                               const amrex::MultiFab* shock);

    /// Positivity repair of the electron pressure (p_e <= 0 where n_e > 0 -> POSITIVITY_FLOOR, see Floors.H);
    /// `cons[s]` are the species conserved states that define n_e. Returns the number of repaired cells.
    int enforceElectronFloors(amrex::MultiFab& ee, const std::vector<const amrex::MultiFab*>& cons, int nghost = 0);

    /// Before (1) and after (-1) a stiff step: its sources in the cells cut by the interface of the shell
    void countStiffGap(int lev, Real sign);
    /// Cells skipped by the stiff integration on level lev (covered by a finer level, or immersed-body cells)
    amrex::iMultiFab buildStiffSkipMask(int lev) const;

    /// Implicit (backward Euler) gyro coupling of the ion species over dt_sub (split formulation)
    void applyGyroCoupling(int lev, Real time, Real dt_sub);

    /**
     * @brief Positivity repair of all species (and of the electron pressure, if evolved) on level lev (Floors.H):
     * rho < 0 -> POSITIVITY_FLOOR at rest; p <= 0 in a populated cell -> the temperature of the healthy species of the cell
     * (POSITIVITY_FLOOR if there is none). Nothing else is modified.
     * @param lev AMR level index
     * @param nghost Number of ghost cells to repair (default = 0: valid cells only)
     * @param verbose If true (and tulip.warnings is set), prints a summary when any cell was repaired
     * @return Total number of repaired cells
     */
    int enforceLevelFloors(int lev, Real time, int nghost = 0, bool verbose = true);

    /**
     * @brief Positivity repair of all species of a level, cell by cell with all species together (repairCellSpecies, Floors.H;
     * the rule is documented at the definition). `cons[s]` is the conserved MultiFab of species s.
     * @return Number of repaired (cell, species) pairs.
     */
    int enforceSpeciesFloors(const std::vector<amrex::MultiFab*>& cons, int lev, Real time, int nghost = 0, bool verbose = true,
                             bool ghosts_only = false);

    /// Configures default physical boundary condition records based on domain periodicity and user settings
    void setupDefaultBCs();

private:
    MultifluidState m_state;                              ///< Multifluid state container
    amrex::Vector<amrex::iMultiFab> m_cell_flags;         ///< Cell bitflags (e.g. CellFlags::InternalBoundary) on each level
    /// Ambipolar split (m_ambipolar_split; AmbipolarSplitSource.H): the hydrodynamic step gives -grad(p_e) to all species by their
    /// mass, the stiff half steps add the rest (f_s - rho_s / rho) (-grad p_e).
    /// m_ambipolar_force: input of the stiff source for the current stiff half step, 4 components per cell (no ghost cells):
    ///   0..2  -grad(p_e) of the state at the start of the half step (central difference, as the hydrodynamic step)
    ///   3     energy rate P that the half step must inject (the work withheld by the hydrodynamic step, see m_ambipolar_work)
    /// m_ambipolar_work: balance of the work of the remainder within a step (energy density, 1 component): the first stiff half step
    ///   injects its estimated work and books it as a debt, the hydrodynamic step adds the work it withheld from the total-energy
    ///   budget (dt * mean of its two stages), the second stiff half step injects the balance. Zero at the end of every step, so the
    ///   total energy is conserved exactly (as by the hydrodynamic step with energy_correction = all).
    amrex::Vector<amrex::MultiFab> m_ambipolar_force;
    amrex::Vector<amrex::MultiFab> m_ambipolar_work;
    bool m_ambipolar_split{false};                        ///< evolved electrons and at least two species
    /// Lorentz split (tulip.lorentz_split; AmbipolarSplitSource.H, which receives the sum of both forces): the hydrodynamic step
    /// gives the Lorentz force -div M to all species by their mass, the stiff half steps add the rest (f_s - rho_s / rho) J x B
    /// together with the collisions; the field waves of the fluid step carry the total mass density (lorentzSplitSpeeds).
    bool m_lorentz_split_requested{false};                ///< tulip.lorentz_split
    bool m_lorentz_split{false};                          ///< requested, at least two species and a charged one
    /// Pressure split (tulip.pressure_split; user guide, chapter "Collisionally Coupled Species"): the fluid step gives every species its mass share
    /// w_s A of the total pressure force A = sum_s A_s (A_s = -div of its face pressure), the stiff half steps add the remainder
    /// A_s - w_s A together with the collisions (AmbipolarSplitSource, per-species components of m_ambipolar_force)
    bool m_pressure_split_requested{true};                ///< tulip.pressure_split
    bool m_pressure_split{false};                         ///< requested, at least two species and the collisions on
    /// tulip.pressure_split_trace (numerical threshold, default 1e-2): where rho_s < this fraction of the cell density, the
    /// stiff step's pressure force of species s is the smaller in magnitude of the central difference of p_s and of
    /// p_s times the central difference of ln p_s (prepareAmbipolarStiff); elsewhere the central difference; <= 0: everywhere
    /// the central difference
    Real m_pressure_split_trace{1.0e-2};
    /// tulip.cell_trace (numerical threshold, default 0 = off): traces of the cell (slaveCellTraces, TraceSpecies.H)
    Real m_cell_trace{0.0};
    /// Dual energy (tulip.dual_energy): the internal energy density of every species is advanced beside E (DUAL_INDEX); the
    /// thresholds select (pressure from e where e_E < select E) and sync (e := e_E where e_E >= sync E)
    bool m_dual_energy{false};
    Real m_dual_select{1.0e-3};
    Real m_dual_sync{0.1};
    /// Coupled dissipation (tulip.coupled_dissipation; user guide, chapter "Collisionally Coupled Species"): the dissipative part of each species
    /// mass flux, chi_s D_s, is replaced by its share Y_s* sum_j chi_j D_j of the coupled gas (upwind mass fractions of the coupled
    /// species), carrying the species' mean face velocity and specific energy (computeFaceFluxes)
    bool m_coupled_dissipation_requested{true};           ///< tulip.coupled_dissipation
    bool m_coupled_dissipation{false};                    ///< requested, at least two species and the collisions on
    /// Ambipolar super time stepping (tulip.ambipolar_sts, needs the Lorentz split): the fraction chi = (x / (1 + x))^2,
    /// x = nu_d dt (ambipolarStsFraction), of the ion-neutral drift leaves the induction velocity of the fluid step, and the
    /// induction by that drift, d_t B = curl(chi w_A x B), w_A = (rho_n / rho)^2 J x B / K, is integrated by RKL2 super time
    /// stepping (applyAmbipolarSTS) around the fluid step
    bool m_ambipolar_sts_requested{false};                ///< tulip.ambipolar_sts
    bool m_ambipolar_sts{false};                          ///< requested and the Lorentz split active
    amrex::Vector<Real> m_level_dt;                       ///< step of each level (chi of the induction velocity and of the STS)
    int m_sts_stages_max{0};                              ///< largest number of RKL2 stages in the current coarse step (log)
    /// One of the two splits is active: m_ambipolar_force / m_ambipolar_work and the stiff source exist
    bool forceSplit() const { return m_ambipolar_split || m_lorentz_split || m_pressure_split; }
    /// Flux layout of the run (with the pressure stresses of the species if the pressure split is on)
    FluxLayout fluxLayout() const {
        const int n = m_state.registry().numSpecies();
        return FluxLayout{n, m_pressure_split ? n : 0, m_dual_energy ? n : 0};
    }
    /// Species constants of ionNeutralCell (SolverDetail.H)
    IonNeutralConsts ionNeutralConsts() const;
    /// tulip.dual_energy_select with the dual energy, -1 without (the dual_select of SpeciesConservedState, consAt in SolverDetail.H)
    Real dualSelect() const { return m_dual_energy ? m_dual_select : Real(-1.0); }
 public: // (device lambdas: not allowed in a private member under nvcc)
    /// Per-cell speeds of the Lorentz split on level lev (no ghost cells): 0 total mass density rho, 1 sum_s gamma_s p_s +
    /// gamma_e p_e (the fast speed of the coupled gas uses both), 2 the speed c_amb of the ambipolar drift (time step only)
    amrex::MultiFab lorentzSplitSpeeds(int lev) const;
    /// RKL2 super time step of the ambipolar induction d_t B1 = curl(chi w_A x B) on level lev over dt_sub at `time`; chi uses the
    /// step dt_level of the level. Changes B1 only (the friction heating of the drift is in the stiff step)
    void applyAmbipolarSTS(int lev, Real time, Real dt_sub, Real dt_level);
    /// d_t B1 of the ambipolar induction for the current field of level lev (ghost cells filled) and the coefficient a = chi
    /// (rho_n / rho)^2 / K per cell (1 ghost cell; negative in immersed-body cells), face-flux form
    void ambipolarRate(int lev, Real time, const amrex::MultiFab &acoef, amrex::MultiFab &rate);
 private:
    /// (Re)allocates m_ambipolar_force / m_ambipolar_work on level lev if the ambipolar split is active (the withheld work is kept
    /// where the new grids overlap the old ones)
    void defineAmbipolarForce(int lev, const amrex::BoxArray &ba, const amrex::DistributionMapping &dm);
 public: // (public, not private: it holds a device lambda, which nvcc does not allow in a private member)
    /// Fills m_ambipolar_force[lev] for a stiff half step that starts at `time` and lasts dt_half: fills the ghost cells, computes
    /// -grad(p_e) of the current state and the energy rate to inject (first half step: its estimated work; second: the balance),
    /// and updates m_ambipolar_work accordingly
    void prepareAmbipolarStiff(int lev, Real time, Real dt_half, bool second_half);
 private:
    SourceManager m_source_manager;                        ///< Physical source term manager
    PhysicsConfig m_physics_config;                       ///< Problem-configured physics switches
    ProblemParams m_prob_params;                          ///< Active problem parameters from tulip.params

    // Electron model (see src/Physics/Closures/ElectronPressure.H)
    bool m_electrons_evolved{false};       ///< electron_model = evolved: electron entropy density S_e evolved, ambipolar force on
    Real m_gamma_e{5.0 / 3.0};             ///< Electron adiabatic index gamma_e
    int m_deck_energy_routing{-1};         ///< tulip.energy_routing of the deck: -1 unset, 0 default, 1 heat_capacity
    std::string m_chemistry_file;          ///< tulip.chemistry_file of the deck (empty: no chemistry file)
    std::string m_chemistry_table;         ///< tulip.chemistry_table: file for the rate table of the chemistry file (empty: none)

    // Numerical parameters
    /// Courant number (tulip.cfl). Default 0.4 in 2D and 0.3 in 3D: the unsplit SSP-RK2/PLM update needs the Courant numbers
    /// summed over the directions below one
    Real m_cfl{(AMREX_SPACEDIM == 3) ? 0.3 : 0.4};
    LimiterType m_limiter{LimiterType::VanLeer}; ///< TVD slope limiter (VanLeer by default)
    /// Dedner GLM speed c_h: the largest signal speed max(|u| + c_f) of all levels, evaluated before the time step is chosen
    /// (computeGLMSpeed) and held fixed over the step; 0 when there is no charged species (no evolved field)
    Real m_ch_speed{0.0};
    Real m_glm_alpha{0.1};         ///< Dedner GLM damping factor GLM_ALPHA (default = 0.1)

    // Split-formulation options
    bool m_gyro_coupling{true};              ///< Implicit gyro coupling of the ion species (only acts for >= 2 charged species)
    Real m_ion_inertial_length{0.0};         ///< d_i0 / L_0 in code units; <= 0 selects the ideal limit (Omega dt -> infinity)
    EnergyCorrection m_energy_correction{EnergyCorrection::Shocks}; ///< Conservative total-energy correction mode (default: shocks)
    Real m_energy_correction_eps{0.05};      ///< Shock sensor threshold: compressive velocity change per cell > eps * c_f
    /// tulip.glm_energy = field: the field-energy change of the GLM coupling, sum_d B1_d (-d_d psi_face), is added to the total-energy
    /// target of the energy correction, so that the correction does not return it to the ions as heat (default heat: it does)
    bool m_glm_energy_in_field{false};
    /// tulip.glm_energy = conserved: the cleaning field carries the energy psi^2 / (2 c_h^2), part of the total energy; the energy
    /// flux of the plasma gets psi* B1n* (face states of the GLM Riemann solution), so that the exchange between B1^2/2 and the
    /// cleaning energy is a flux divergence; the damping of psi returns the energy it removes to the charged fluids as heat
    /// (never negative); a change of c_h between coarse steps rescales psi so that psi / c_h, and the cleaning energy, are kept
    bool m_glm_energy_conserved{false};
    Real m_ch_speed_prev{0.0};                  ///< c_h of the previous coarse step (rescaling of psi with glm_energy = conserved)

    BoundaryType m_bc_type[3][2]; ///< Boundary types: [dim 0..2][side 0=lo, 1=hi]
    AbsorbingConfig m_absorbing_config; ///< Configuration parameters for absorbing sponge layer
    bool m_has_absorbing_boundary{false}; ///< Whether any absorbing boundary/sponge is active
    std::shared_ptr<AbsorbingLayerSource> m_absorbing_layer; ///< the absorbing layer (applyAbsorbingLayer; null: none)
    InternalBoundaryType m_internal_bc_type{InternalBoundaryType::None}; ///< Internal boundary type (default = None, auto-defaults to Fixed if obstacle present)

    // Boundary conditions
    amrex::Vector<amrex::BCRec> m_bcrec; ///< Physical boundary condition records

    // Step and time tracking
    Real m_cum_time{0.0};                 ///< Accumulated simulation physical time
    int m_step_count{0};                  ///< Step index counter
    Real m_plot_dt{-1.0};                 ///< Plotfile interval in simulation time (tulip.plot_dt; default mode, see readParameters)
    int m_plot_int{-1};                   ///< Plotfile interval in steps (tulip.plot_int; used only if given and plot_dt is not)
    Real m_next_plot_time{0.0};           ///< Next output time of the time-interval mode
    int m_regrid_int{0};                  ///< AMR regrid step frequency interval
    std::string m_plot_file_prefix{"plt"};///< Plotfile output directory prefix
    bool m_plot_primitives_only{true};    ///< Output only primitive variables for each species and suppress derived quantities (default = true)
    bool m_write_plotfiles{true};         ///< false: writePlotfile does nothing (tulip.write_plotfiles = 0; benchmarks)
    bool m_only_rank0_io{false};          ///< Only rank 0 performs file I/O (gathers MultiFab data in memory via MPI to avoid hammering cluster filesystems)
    int m_plot_nfiles{64};                ///< Number of concurrent writer ranks in distributed I/O mode
    std::string m_restart_file{""};       ///< Plotfile path to restart from (if non-empty)
    bool m_restart_embed{false};          ///< tulip.restart_embed: the plotfile's domain inside a larger one (restart)
    mutable SundialsOdeStats m_step_cvode_stats; ///< Accumulated CVODE stats for current timestep
    bool m_warnings{false};               ///< Master warning toggle (tulip.warnings = 1 / true)
    std::string m_warnings_file{""};      ///< tulip.warnings_file: file of the [TULIP WARNING] lines (empty: standard output)
    std::shared_ptr<std::ofstream> m_warn_stream; ///< open warnings file (I/O rank only; null: standard output)
    /// Stream of the [TULIP WARNING] lines: the warnings file if tulip.warnings_file is set, the standard output otherwise
    /// (use with amrex::Print(warningStream()), which writes on the I/O rank only)
    std::ostream& warningStream() const { return m_warn_stream ? static_cast<std::ostream&>(*m_warn_stream) : amrex::OutStream(); }
    bool m_verbose_floors{false};         ///< Verbose floor warning prints (default = false)
    int m_step_floors_triggered{0};       ///< Number of floor enforcements triggered in current timestep

    // Subcycling
    bool m_subcycling{true};              ///< Levels advance with their own time steps (tulip.subcycling)
    /// tulip.level_schedule: (time, finest level allowed from that time on); empty = amr.max_level always
    std::vector<std::pair<Real, int>> m_level_schedule;
    int m_sched_level{-1};                ///< finest level allowed at the last step (-1: not yet evaluated), to detect a change
    /// Finest level that regrids may create at `time` (amr.max_level without a schedule)
    int allowedFinestLevel(Real time) const {
        if (m_level_schedule.empty()) return max_level;
        int lev = 0;
        for (const auto &e : m_level_schedule) {
            if (time >= e.first * (1.0 - 1.0e-12) - 1.0e-15) lev = e.second;
        }
        return std::min(lev, static_cast<int>(max_level));
    }
    Real m_radiation_interval{0.0};       ///< Subcycling: minimum simulated time between photon transport solves; 0 = off (tulip.radiation_interval)
    Real m_last_rad_time{0.0};            ///< time of the last transport solve of prepareRadiationAt
    long m_rad_generation{-1};            ///< m_grid_generation of the last transport solve (a regrid forces a new one)
    bool m_radiation_once{false};         ///< Subcycling: the photon transport is solved at the stiff half steps of level 0 only (tulip.radiation_once_per_step)
    /// Copy of a level after its first stiff half step, used with the post-hydro state to interpolate in time
    struct LevelOldState {
        amrex::Vector<amrex::MultiFab> cons; ///< species conserved variables (2 ghost cells)
        amrex::MultiFab mag;                 ///< magnetic field (2 ghost cells)
        amrex::MultiFab ee;                  ///< electron entropy density S_e (2 ghost cells), if evolved
        Real t_old{0.0};                     ///< time of the copy
        Real t_new{0.0};                     ///< time of the post-hydro state (t_old + dt_lev)
        bool valid{false};                   ///< true while the finer levels sub-cycle
    };
    amrex::Vector<LevelOldState> m_old;
    bool m_nesting_repair{false};         ///< restored grids not properly nested: fill from all levels until the next regrid
    amrex::Vector<std::unique_ptr<amrex::YAFluxRegister>> m_flux_reg; ///< m_flux_reg[lev]: register between lev-1 and lev
    int m_grid_generation{0};             ///< incremented whenever the grids change
    int m_reg_generation{-1};             ///< generation the registers were built for

    // Spherical shell
    void setup();                         ///< body of the constructors
    bool m_is_shell{false};               ///< this solver is the shell
    bool m_shell_well_balanced{true};     ///< shell.well_balanced
    Real m_interface_radius{0.0};         ///< shell solver: sphere on which the passing mass is counted
    std::vector<Real> m_shell_passed;     ///< shell solver: mass per species, total momentum and total energy through that sphere since the last reset
#if (AMREX_SPACEDIM == 3)
    std::unique_ptr<Shell::Grid> m_shell_grid;       ///< shell solver: its grid
    amrex::MultiFab m_shell_outer[2];                ///< shell solver: states beyond r_max at the times m_shell_outer_t
    Real m_shell_outer_t[2]{0.0, 0.0};
    void setShellOuter(const std::vector<Real>& v, Real t);
    int shellSampleComps() const { return 5 * m_state.registry().numSpecies() + NUM_MAG_VARS + (m_electrons_evolved ? 1 : 0); }
    /// Interpolated state (ShellCoupling.H) at x from the local data: of the shell / of the finest level at x
    void sampleShell(const Vector3& x, Real* out) const;
    void sampleHierarchy(const Vector3& x, Real* out) const;
    int shellOwner(const Vector3& x) const;          ///< rank that holds x
    void refreshCovered(int lev);                    ///< lists of the covered cells of level lev for its present grids
    void shellToCovered(int which);                  ///< present shell solution to CoveredCells::w[which] of every level
    void hierarchyToShell(Real time);                ///< present Cartesian solution to the outer ghost cells of the shell
    void correctInterfaceFlux();
    void refreshGap(int lev);                        ///< list of the cells cut by the interface for the present grids
    void addGapContent(Real sign);
    void accumulateGapSource(int lev, Real w_dt, const FaceFluxData& ff, const amrex::Vector<amrex::MultiFab>& rhs_species,
                             const amrex::MultiFab* rhs_etot);
    Shell::PointExchange m_outer_exchange;
    // Radiation
    Shell::Rays m_shell_rays;                        ///< shell solver: rays through the shell
    Shell::EntranceMap m_shell_light;                ///< shell solver: flux arriving at r_max
    void setupShellRadiation(Real spacing);          ///< connects the photoionization engines of the two solvers (Cartesian solver)
    void updateRayDensities(const MultifluidState& state);
    void shellRadiation(const MultifluidState& state, Real time, amrex::MultiFab& flux, amrex::MultiFab& path); ///< shell solver
    void hierarchyLight(Real time);                  ///< flux of the Cartesian rays at r_max to the shell
    void coveredColumns(int lev, int which);         ///< columns of the present shell in the covered cells to CoveredCells::column[which]
    void coveredTransmission(int lev, Real time, amrex::MultiFab& tr);
#endif
    std::unique_ptr<AmrMultifluidSolver> m_shell;    ///< Cartesian solver: the shell (null: none)
    Shell::Coupling m_coupling;                      ///< Cartesian solver: coupling data (r_interface = 0: none)
    bool m_shell_alone{false};                       ///< shell.alone
    int m_shell_monitor{0};                          ///< shell.monitor_int
    int m_plot_number{-1};                           ///< shell solver: number of the plotfile, given by the Cartesian solver (-1: own)
    int m_shell_substeps{0};                         ///< sub-steps of the shell in the last coarse step

};

} // namespace Tulip

#endif // TULIP_AMR_MULTIFLUID_SOLVER_H
