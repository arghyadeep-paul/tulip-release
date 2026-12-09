#ifndef TULIP_PROBLEM_INTERFACE_H
#define TULIP_PROBLEM_INTERFACE_H

/**
 * @file ProblemInterface.H
 * @brief Direct contract between problem physics and the Tulip solver core.
 * 
 * Declares the standard function hooks implemented by physics.cpp and icbc.cpp.
 * Provides inlined default implementations for optional routines (e.g. no obstacle,
 * zero gravity, default gradient tagging).
 */

#include "src/Core/Types.H"
#include "src/Core/SpeciesRegistry.H"
#include "src/Core/ProblemParams.H"
#include "src/Core/Units.H"
#include "src/Core/ParameterSet.H"
#include "src/Core/MultifluidState.H"
#include "src/Numerics/SourceManager.H"
#include "src/Core/ActiveConfig.H"
#include "src/Physics/Radiation/PhotoHooks.H"
#include "src/Physics/Closures/ElectronPressure.H"
#include "src/Physics/Sources/ElectronCoupling.H"
#include "src/Physics/Sources/ReactionNetwork.H"

#include <AMReX_Array4.H>
#include <AMReX_GpuQualifiers.H>
#include <AMReX_Extension.H>

namespace Tulip {

/**
 * @struct SpeciesSpec
 * @brief Declarative species descriptor used in ProblemSetupPhysics.
 */
struct SpeciesSpec {
    std::string name;
    Real mass{1.0};
    Real charge{0.0};
    Real gamma{5.0 / 3.0};
    /// Thermal particles per heavy particle sharing the temperature of the fluid (Species::thermal_particles): 1 (default), or
    /// 1 + Z for a charged fluid whose pressure includes its electrons (the model of electron_model = equal_e_i_temp, chosen
    /// per species without an electron model). Only valid with electron_model = none.
    Real thermal_particles{1.0};
    /// Name of the parent fluid if this species is a trace (Species::trace_parent); empty for a full fluid (default).
    std::string trace_parent;
};

/**
 * @struct PhysicsConfig
 * @brief Physics options and engine toggles configured via compile-time Config.H and physics.cpp.
 */
struct PhysicsConfig {
    // The magnetic field is evolved, with Dedner GLM divergence cleaning, whenever a charged species exists: neither is a switch.
    /// Electron model: `None` (default; no electron pressure, no ambipolar force), `Evolved` (electron entropy
    /// density evolved, ambipolar force -f_s grad(p_e) on the ions) or `EqualTemperature` (T_e = T_i: every charged fluid carries
    /// its Z_s electrons, its pressure is (1 + Z_s) n_s T and includes the electrons; ambipolar force without an electron variable).
    /// FIXED when the problem is built: there is no deck key (the model decides the layout of the state, so it cannot change during a run).
    ElectronModel electron_model{ElectronModel::None};
    Real gamma_e{5.0 / 3.0};                 ///< electron adiabatic index (model Evolved)
    /// Recipients of heating and cooling: `Default` (per channel, see ProblemEnergyRouting) or `HeatCapacity` (all components
    /// at a common temperature). The deck key tulip.energy_routing overrides it; the hook ProblemEnergyRouting overrides both.
    EnergyRoutingMode energy_routing{EnergyRoutingMode::Default};
    // Capabilities of the problem: all off by default, switched on here (ProblemSetupPhysics in physics.cpp). A feature that is on
    // needs its hook(s); the start-up check (HookCheck.H) stops the run if a hook is still the default of the core.
    bool has_obstacle{false};              ///< internal body (hook ProblemObstacle)
    bool has_body_force{false};            ///< body force / gravity (hook ProblemBodyForce)
    bool has_absorbing_boundary{false};    ///< absorbing layer at the domain boundary (hook ProblemAbsorbingTarget, deck section [absorbing])
    bool enable_background_field{false};   ///< B = B0 + B1 splitting (hook ProblemBackgroundField)

    // Multi-fluid interaction engine switches
    bool enable_collisional_coupling{false}; ///< Stiff multi-species momentum drag & thermal relaxation
    bool enable_photoionization{false};      ///< Generic photoionization module (ProblemSetupPhotoionization)
    bool enable_radiative_cooling{false};    ///< Multi-fluid optically thin radiative cooling
    bool enable_chemical_reactions{false};   ///< Multi-species chemical & reaction network

    /// Engines switched on by name (EngineRegistry.H): the built-in ones ("collisions", "photoionization", "cooling", "reactions",
    /// "body_force"; the flags above, and has_body_force, are aliases of them) and the engines that the problem or the core registers.
    std::vector<std::string> engines;
    void enableEngine(const std::string& id) { engines.push_back(id); }

    /// Names of all engines that are on, in the order in which the solver builds them: the built-in ones in a fixed order, then the
    /// others in the order of enableEngine (duplicates removed)
    std::vector<std::string> enabledEngines() const {
        std::vector<std::string> out;
        if (enable_collisional_coupling) out.push_back("collisions");
        if (enable_photoionization) out.push_back("photoionization");
        if (enable_radiative_cooling) out.push_back("cooling");
        if (enable_chemical_reactions) out.push_back("reactions");
        if (has_body_force) out.push_back("body_force");
        for (const auto& e : engines) {
            bool seen = false;
            for (const auto& o : out) seen = seen || (o == e);
            if (!seen) out.push_back(e);
        }
        return out;
    }

    // Declarative species container (src/ automatically configures registry & EOS)
    std::vector<SpeciesSpec> species;

    void addSpecies(const std::string& name, Real mass = 1.0, Real charge = 0.0, Real gamma = 5.0/3.0,
                    Real thermal_particles = 1.0, const std::string& trace_parent = std::string()) {
        species.push_back({name, mass, charge, gamma, thermal_particles, trace_parent});
    }
};

/**
 * @struct ObstacleState
 * @brief The state that ProblemObstacle prescribes in the cells of the body.
 */
struct ObstacleState {
    bool is_inside{false};          ///< free for the problem's own use: the solver does not read it (the return value marks a cell)
    Vector3 normal{0.0, 0.0, 0.0};  ///< free for the problem's own use: the solver does not read it (the surface is a staircase of cells)
    SpeciesPrimitiveState prim;
    MagneticState mag;
    /// Electron temperature inside the body (electron_model = evolved). If `has_T_e` is false the electrons take the
    /// mixture temperature of the ions of the body state (sum_s p_s / sum_s n_s over the charged species).
    bool has_T_e{false};
    Real T_e{0.0};
};

// =============================================================================
// Required Problem Hooks (Implemented by physics.cpp and icbc.cpp)
// =============================================================================

/// Configures simulation-wide physics options (MHD toggles, source engines, active species list).
/// Called once during simulation startup in AmrMultifluidSolver::initSimulation.
void ProblemSetupPhysics(PhysicsConfig& config);

/// Registers fluid species into the registry (legacy fallback if declarative species vector is unused).
void ProblemSetupSpecies(SpeciesRegistry& registry);

/// Evaluates initial primitive and magnetic conditions for a single cell on GPU device.
/// @param x, y, z Cell centroid coordinates in physical units
/// @param s Fluid species index [0 .. num_species - 1]
/// @param[out] prim Primitive state (rho, vx, vy, vz, pressure) for species s
/// @param[out] mag Shared magnetic state (Bx, By, Bz, psi)
/// @param params Problem runtime parameters dictionary parsed from tulip.params
AMREX_GPU_HOST_DEVICE
void ProblemInitCell(Real x, Real y, Real z, int s,
                     SpeciesPrimitiveState& prim,
                     MagneticState& mag,
                     const ProblemParams& params);

// =============================================================================
// Optional Problem Hooks (Declared here; default implementations in DefaultProblemHooks.cpp)
// =============================================================================

/// Declares the keys of the `[problem]` section of the deck (name, default, description, range), see ParameterSet.H. With a
/// declaration an unknown `problem.` key of the deck is an error, declared defaults are stored in ProblemParams (so
/// params.get(key) always finds the key) and values are range-checked. Default: no declaration; a deck with problem.* keys then stops the run.
void ProblemDeclareParameters(ParameterSet& params);

/// Registers custom problem-specific source terms (reactions, cooling, etc.) into the SourceManager.
void ProblemSetupSources(SourceManager& sm, const ProblemParams& params);

/// Evaluates ghost-cell state for domain boundaries configured as 'userdef' (and the inflow part of 'open_inflow').
/// Called once per species for the species ghost cells (only `prim` is used; rho <= 0 or p <= 0 makes that species
/// zero-gradient) and once more with s = 0 for the field ghost cells (only `mag` is used, as for ProblemInitCell).
/// 'open_inflow': a species ghost cell takes `prim` where the copied state of that species flows into the domain; the field ghost
/// cell takes `mag` (and, with evolved electrons, the electrons take ProblemUserBoundaryElectronTemperature) where the ions of the
/// filled ghost cell carry a net electron number flux into the domain, sum_s (Z_s/m_s) rho_s u_n,s inward; elsewhere both are
/// zero-gradient.
/// @param idim Coordinate direction (0 for x, 1 for y, 2 for z)
/// @param side Boundary side (0 for low face, 1 for high face)
/// @param x, y, z Ghost cell centroid coordinates
/// @param time Current simulation physical time
/// @param s Fluid species index (always a valid index)
/// @param[out] prim Prescribed ghost cell primitive state
/// @param[out] mag Prescribed ghost cell magnetic state (evolved field B1 and psi)
/// @param params Problem parameters dictionary
AMREX_GPU_HOST_DEVICE
void ProblemUserBoundary(int idim, int side, Real x, Real y, Real z, Real time, int s,
                         SpeciesPrimitiveState& prim,
                         MagneticState& mag,
                         const ProblemParams& params);

/// Electron temperature of the initial condition (electron_model = evolved).
/// @param x, y, z Cell centroid
/// @param T_ion Number-weighted temperature of the charged species in the cell, sum_s p_s / sum_s n_s
/// @return T_e (code units, k_B = 1); the electron pressure is p_e = n_e T_e. Default: T_ion (T_e = T_i).
/// With evolved electrons ProblemInitCell must give the ION pressures only: the electron pressure is added by this hook.
AMREX_GPU_HOST_DEVICE
Real ProblemInitElectronTemperature(Real x, Real y, Real z, Real T_ion, const ProblemParams& params);

/// Electron temperature of the ghost cells of a boundary of type 'userdef', and of the ghost cells of an 'open_inflow' boundary into
/// which the plasma flows (see ProblemUserBoundary) (electron_model = evolved).
/// @param T_ion Number-weighted temperature of the charged species of the prescribed ghost state
/// Default: T_ion.
AMREX_GPU_HOST_DEVICE
Real ProblemUserBoundaryElectronTemperature(int idim, int side, Real x, Real y, Real z, Real time,
                                            Real T_ion, const ProblemParams& params);

/// Evaluates reference/target state for absorbing sponge layer on GPU device.
/// Returns true if this species should be absorbed toward prim, or false to skip (e.g. let species exit freely via
/// zero-gradient outflow). The evolved field B1 and psi are relaxed toward the `mag` of the first species that returns true
/// (fill the same `mag` for every species); with evolved electrons S_e relaxes only if every charged species is absorbed.
AMREX_GPU_HOST_DEVICE
bool ProblemAbsorbingTarget(Real x, Real y, Real z, Real time, int s,
                            SpeciesPrimitiveState& prim,
                            MagneticState& mag,
                            const ProblemParams& params);

/// Evaluates obstacle geometry, surface outward unit normal, and surface state on GPU device.
/// The geometry (the return value) must not depend on s: the cell mask, the field and the electrons use the call for s = 0;
/// the primitive state may differ per species.
/// @param x, y, z Cell centroid coordinates
/// @param time Current physical time
/// @param s Fluid species index
/// @param[out] obs ObstacleState struct: the state held in a cell inside the body, prim of species s, mag and (evolved
///                 electrons) T_e; the solver does not read is_inside and normal.
/// @param params Problem parameters dictionary
/// @return true if cell is inside the obstacle surface, false otherwise.
AMREX_GPU_HOST_DEVICE
bool ProblemObstacle(Real x, Real y, Real z, Real time, int s,
                     ObstacleState& obs, const ProblemParams& params);

/// Evaluates local body force / gravitational acceleration vector g = (gx, gy, gz) on GPU device.
/// Force density rho_s * g and work rate rho_s * (u_s . g) are deposited into momentum and energy.
AMREX_GPU_HOST_DEVICE
void ProblemBodyForce(Real x, Real y, Real z, Real time, int s,
                      Vector3& g, const ProblemParams& params);

/// Evaluates static background magnetic field B0 = (B0x, B0y, B0z) at physical coordinates (x, y, z) on GPU device.
/// Used when config.enable_background_field is set. Default returns zero vector (B0 = 0).
AMREX_GPU_HOST_DEVICE
void ProblemBackgroundField(Real x, Real y, Real z, Real time,
                            Vector3& B0, const ProblemParams& params);

/// Evaluates AMR cell refinement criteria on GPU (gradient detectors, density thresholds, feature tagging).
/// Called once per species and cell (ErrorEst); a cell is tagged if any call returns true.
/// @param lev Current AMR level index
/// @param x, y, z Cell centroid coordinates
/// @param cons Conserved state array (5 components, D_INDEX .. ENG_INDEX) of ONE species on the current FAB; the hook is not
///             told which species it is
/// @param i, j, k Cell discrete grid indices
/// @param params Problem parameters dictionary
/// @return true if the cell requires mesh refinement to lev + 1, false otherwise.
AMREX_GPU_HOST_DEVICE
bool ProblemTagCell(int lev, Real x, Real y, Real z,
                    const amrex::Array4<const Real>& cons,
                    int i, int j, int k, const ProblemParams& params);

/// Evaluates AMR cell refinement criteria on GPU with direct magnetic field MultiFab access.
AMREX_GPU_HOST_DEVICE
bool ProblemTagCell(int lev, Real x, Real y, Real z,
                    const amrex::Array4<const Real>& cons,
                    const amrex::Array4<const Real>& mag,
                    int i, int j, int k, const ProblemParams& params);

// =============================================================================
// Multi-Fluid Engine Hooks
// =============================================================================

/// Evaluates the symmetric collision frequency nu [1 / code time] between species s1 and s2. MultiFluidCollisionEngine applies
/// the momentum exchange R_12 = nu * mu_rho * (u_2 - u_1) on species 1 (and -R_12 on species 2), mu_rho = rho_1 rho_2 / (rho_1 + rho_2),
/// i.e. nu * mu_rho = rho_1 nu_12 = rho_2 nu_21 with the usual momentum-transfer frequencies nu_12, nu_21.
AMREX_GPU_HOST_DEVICE
Real ProblemCollisionRate(int s1, int s2, Real rho1, Real rho2,
                          const Vector3& u1, const Vector3& u2,
                          Real T1, Real T2, Real v_rel,
                          const ProblemParams& params);

// Photoionization hooks (ProblemSetupPhotoionization, ProblemPhotoelectronOutcome, ProblemPhotoInflowFlux)
// are declared in src/Physics/Radiation/PhotoHooks.H.

/**
 * @brief Thermal energy exchange coefficient between the electrons and species s (electron_model = evolved).
 *
 * The stiff source ElectronThermalExchangeSource (registered automatically when the electrons are evolved) evaluates
 * for every species
 *
 *      Q_es = C_es (T_e - T_s)          [energy / (volume * time)],     d e_e / dt = - sum_s Q_es,   d E_s / dt = + Q_es,
 *
 * with the coefficient C_es >= 0 returned by this hook (energy / (volume * time * temperature)). The form guarantees that
 * heat flows from the hot to the cold component and that the total energy is conserved exactly. The same hook serves the
 * electron-ion Coulomb exchange (Z_s > 0; Braginskii: C_es = 3 (m_e / m_s) n_e nu_es with the electron-ion momentum-transfer
 * collision frequency nu_es, equivalently n_e nu_eps / (gamma_e - 1) with the NRL energy-equilibration rate nu_eps) and the
 * elastic electron-neutral exchange (Z_s = 0). TULIP contains no collision physics: the default returns 0 (no exchange). Ready-to-use implementations are in src/Physics/Sources/Templates/ProblemPhysicsTemplates.H.
 *
 * @param s Species index
 * @param cell State of the cell (n_e, T_e, and n_s, T_s, Z_s, m_s of every species), code units
 * @param params Problem parameters (use them for the unit conversion factors of the problem)
 */
Real ProblemElectronExchangeRate(int s, const ElectronCellState& cell, const ProblemParams& params);

/**
 * @brief Recipients of an energy rate of the given channel; overrides the built-in rule (see below).
 *
 * Precedence: this hook (if it returns true), then the mode tulip.energy_routing = heat_capacity (all channels: electrons if
 * evolved and every species weighted with d_s n_s/(gamma_s-1), i.e. equal temperature change of all components, debits included), then the
 * default of the channel:
 *
 * Fill `routing` (non-negative weights of the electrons and of every species; they are normalized by the engine) and return
 * true, or return false to keep the default (defaultEnergyRouting, EnergyRouting.H), the same for every channel and any
 * number of charged and neutral species: all components of the cell (every species, and the electrons if evolved) share the
 * rate, a gain in proportion to their heat capacity d_s n_s / (gamma_s - 1) (the same temperature rise for all), a debit in
 * proportion to their thermal energy p_s / (gamma_s - 1) (the same fraction of each one's thermal energy: no component is
 * driven negative unless the whole cell is). Exception with electron_model = evolved: PhotoHeating, RadiativeCooling and
 * ElectronLoss go to the electrons alone (the energy of destroyed electrons stays in the electron gas; the part that
 * recombination radiates must be in ProblemRadiativeCooling).
 * The weight w_e is ignored when the electrons are not evolved.
 */
bool ProblemEnergyRouting(EnergyChannel channel, const ElectronCellState& cell, EnergyRouting& routing,
                          const ProblemParams& params);

/// Evaluates the total optically thin radiative cooling loss Lambda [energy / (volume * time)] of a cell.
/// @param species_rho, species_T Mass density and temperature (p_s / n_s) of every species
/// @param T_mix Mixture temperature sum_s p_s / sum_s n_s
/// @param T_e Electron temperature (0 if the electron model is `none`)
/// The loss is taken from the recipients of the channel EnergyChannel::RadiativeCooling (electrons if evolved, otherwise every
/// component in proportion to its thermal energy; see ProblemEnergyRouting). Must return a value >= 0.
Real ProblemRadiativeCooling(const Real* species_rho, const Real* species_T,
                             Real T_mix, Real T_e, const ProblemParams& params);

/// Defines the reaction network (PhysicsConfig::enable_chemical_reactions): add the reactions with ReactionNetwork::add.
/// Called once at start-up after the species are registered; the network is validated (mass balance, indices).
/// Default: no reactions.
void ProblemSetupReactions(ReactionNetwork& network, const SpeciesRegistry& registry, const ProblemParams& params);

/// Rate R_r [reactions / (volume * time)] of reaction `rxn_id` (the index returned by ReactionNetwork::add) in a cell.
/// Evaluated on the host inside the stiff integration; must be >= 0 and may be arbitrarily large (CVODE integrates it
/// implicitly). A reaction consumes nu' particles of its reactants and produces nu'' of its products per event.
/// Default: 0.
Real ProblemReactionRate(int rxn_id, const ElectronCellState& cell, const ProblemParams& params);

/// BATCHED form of ProblemReactionRate: fills rates[0 .. num_reactions - 1] with the rates of ALL reactions of the cell in one call.
/// The engine calls this hook once per right-hand-side evaluation. Implement it when the rates of a cell share work (a
/// temperature, a table lookup, a common factor): the common work is then done once, without a cache of the last cell. The
/// default forwards to ProblemReactionRate(i, cell, params) for every reaction, so a problem implements ONE of the two.
/// Same rules as ProblemReactionRate: host function, rates >= 0 in events / (volume * time), code units.
void ProblemReactionRates(int num_reactions, const ElectronCellState& cell, const ProblemParams& params, Real* rates);

/// Code units of the problem: length [cm], mass density [g cm^-3], velocity [cm s^-1] and the mass of a code-mass-1 particle [g]
/// (CodeUnits, src/Core/Units.H). Required when the deck names a chemistry file (tulip.chemistry_file): the file is in physical
/// units and is converted with these units; the problem uses the same function for its own conversions. Default: stops the run.
CodeUnits ProblemCodeUnits(const ProblemParams& params);

} // namespace Tulip

#endif // TULIP_PROBLEM_INTERFACE_H
