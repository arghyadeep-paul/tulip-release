#ifndef TULIP_CHEMISTRY_MODEL_H
#define TULIP_CHEMISTRY_MODEL_H
#pragma once
/**
 * @file ChemistryModel.H
 * @brief The chemistry file of a run (tulip.chemistry_file) in code units: the default implementation of the physics hooks of
 *        the blocks that the file has (user guide, chapter "The TULIP Chemistry File", "Switches: the problem and the file").
 *
 * ChemistryModel::load reads the file (ChemistryFile.H) once at start-up, with the code units of the problem
 * (ProblemCodeUnits), and keeps it for the run. The weak defaults of the hooks (DefaultProblemHooks.cpp) call the model when it
 * has the block of their physics. The rate laws are evaluated in CGS at the temperature in kelvin and converted with CodeUnits.
 *
 * The collision frequencies are also needed in device kernels (the ion-neutral drag of the Lorentz split): their table is a
 * trivially copyable struct, copied to a device global variable on GPU builds (chemistryCollisionRate).
 */
#include "src/Physics/Chemistry/ChemistryFile.H"
#include "src/Core/HookRegistry.H"
#include "src/Core/ProblemParams.H"
#include "src/Core/Units.H"
#include <atomic>
#include <memory>
#include <string>

namespace Tulip {
struct PhysicsConfig;
class ReactionNetwork;
class SpeciesRegistry;
class PhotoChemistry;
struct PhotoQuery;
struct PhotoCellState;
struct PhotoOutcome;
struct ElectronCellState;

namespace Chem {

/// Collision laws of every ordered pair, in a form that device kernels can evaluate
struct CollisionTable {
    int active{0};
    int num_species{0};
    CollisionSpecies sp[kMaxSpecies]{};
    CollisionLaw law[kMaxSpecies][kMaxSpecies]{};   ///< law of the pair (s1, s2)
    int ion_first[kMaxSpecies][kMaxSpecies]{};      ///< LANGEVIN / RESONANT: index of the ion of the pair (the law gives nu_in)
    Real m_code[kMaxSpecies]{};                     ///< masses in code units (rho / m = n in code units)
    Real n0{0.0}, T0{0.0}, V0{0.0}, t0{0.0};
    Real T_min{0.0};                                ///< TMIN [K]
};

/// The table used by device code (a plain global variable on CPU builds)
extern AMREX_DEVICE_GLOBAL_VARIABLE(CollisionTable, g_collision_table);

/// The table in device code
AMREX_GPU_DEVICE AMREX_FORCE_INLINE const CollisionTable& deviceCollisionTable() {
#if defined(AMREX_USE_SYCL)
    return g_collision_table.get();
#else
    return g_collision_table;
#endif
}

/// The engine's collision frequency nu (nu mu_rho = rho_1 nu_12, see ProblemCollisionRate) from a table, code units
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real collisionRate(const CollisionTable& t, int s1, int s2, Real rho1, Real rho2, Real T1, Real T2, Real v_rel) {
    if (!(rho1 > 0.0) || !(rho2 > 0.0) || s1 == s2) return 0.0;
    const CollisionLaw& L = t.law[s1][s2];
    if (L.id == static_cast<int>(CollLaw::None)) return 0.0;
    const Real n1 = rho1 / t.m_code[s1] * t.n0, n2 = rho2 / t.m_code[s2] * t.n0;
    Real T1K = T1 * t.T0, T2K = T2 * t.T0;
    T1K = (T1K > t.T_min) ? T1K : t.T_min;
    T2K = (T2K > t.T_min) ? T2K : t.T_min;
    const Real v = v_rel * t.V0;
    Real nu12;
    if (L.id == static_cast<int>(CollLaw::Langevin) || L.id == static_cast<int>(CollLaw::Resonant)) {
        const int ion = t.ion_first[s1][s2];
        const bool first_is_ion = (ion == s1);
        const Real nu_in = first_is_ion ? evalCollision(L, t.sp[s1], t.sp[s2], n1, n2, T1K, T2K, v)
                                        : evalCollision(L, t.sp[s2], t.sp[s1], n2, n1, T2K, T1K, v);
        // neutral on ion: rho_n nu_ni = rho_i nu_in
        nu12 = first_is_ion ? nu_in : nu_in * rho2 / rho1;
    } else {
        nu12 = evalCollision(L, t.sp[s1], t.sp[s2], n1, n2, T1K, T2K, v);
    }
    return nu12 * t.t0 * (rho1 + rho2) / rho2;
}

class ChemistryModel {
public:
    /// Reads the file and builds the model (once, at start-up)
    static void load(const std::string& path, const ProblemParams& params, const CodeUnits& units);
    /// The model of the run, or nullptr if the run has no chemistry file (called by the hooks at every right-hand side: inline)
    static const ChemistryModel* get() { return s_model; }

    const ChemistryData& data() const { return m_data; }
    bool has(const std::string& block) const { return m_data.has(block); }
    /// The blocks that the hooks ask for at every call (set once at load; has() compares strings)
    struct Blocks { bool reactions{false}, photoionization{false}, photoelectrons{false}, cooling{false}, collisions{false}, electron_collisions{false}; };
    const Blocks& blocks() const { return m_blocks; }
    const CodeUnits& units() const { return m_units; }

    /// The species of the file into the configuration of the problem (code masses)
    void registerSpecies(PhysicsConfig& config) const;
    /// Stops the run if a switch of ProblemSetupPhysics and a block of the file disagree; records the electron model of the run
    /// (the temperature TE of the laws: T_e if evolved, the temperature of the charged fluids if equal_e_i_temp, otherwise the
    /// mixture temperature, also when a fluid carries its electrons)
    void checkSwitches(const PhysicsConfig& config, bool electrons_evolved) const;
    /// Stops the run if the problem defines a hook for physics that the file provides (call after the hook probe)
    void checkHookConflicts() const;
    /// Hooks whose physics comes from the file (they count as implemented in the start-up check)
    bool provides(Hook h) const;

    // ---- physical units (CGS): rates of the network, stellar photoionization, photochemical equilibrium of a parcel at rest
    /// Rates [cm^-3 s^-1] of every reaction: number densities n [cm^-3], temperatures of the species, of TE and of MIX [K]
    void ratesCGS(const Real* n, const Real* T_species, Real T_te, Real T_mix, Real* R) const;
    /// Photoionization rate per absorbing particle [s^-1] of every absorber (PHOTOIONIZATION lines) and the optical depth of every
    /// bin behind the columns N [cm^-2] of the species (the optically thin limit of the photon-conserving rate)
    void photoRatesCGS(const Real* N, Real* rate, Real* tau = nullptr) const;
    /// dn_s/dt [cm^-3 s^-1] of a parcel at rest at temperature T (every species and the electrons): the reactions and the
    /// photoionizations with the rates per absorber `photo_rate`
    void parcelRatesCGS(const Real* n, Real T, const Real* photo_rate, Real* dndt) const;
    struct Equilibrium {
        std::vector<Real> n;            ///< [cm^-3]
        Real n_e{0.0};                  ///< [cm^-3]
        Real max_rel_rate{0.0};         ///< max_s |dn_s/dt| / n_s of the result [s^-1]
        int steps{0};
        bool converged{false};
    };
    /// Photochemical equilibrium of a parcel at rest (temperature T [K], photoionization rates per absorber): the steady state of
    /// parcelRatesCGS from n_start [cm^-3], by backward-Euler steps of growing length (Newton, difference-quotient Jacobian) until a
    /// step of >= 1e13 s no longer changes the state. The elements are conserved exactly when every species holds one atom.
    Equilibrium photochemicalEquilibrium(const std::vector<Real>& n_start, Real T, const std::vector<Real>& photo_rate) const;
    /// Photon energy [eV] and energy flux at the planet [erg cm^-2 s^-1] of the bins
    const std::vector<BinData>& bins() const { return m_data.bins; }

    // ---- the hooks of the blocks (code units)
    void setupReactions(ReactionNetwork& network, const SpeciesRegistry& registry) const;
    void reactionRates(int num_reactions, const ElectronCellState& cell, Real* rates) const;
    void setupPhotoionization(PhotoChemistry& chem) const;
    void photoelectronOutcome(const PhotoQuery& q, const PhotoCellState& cell, PhotoOutcome& out) const;
    Real coolingRate(const Real* species_rho, const Real* species_T, Real T_mix, Real T_e) const;
    Real electronExchangeRate(int s, const ElectronCellState& cell) const;
    const CollisionTable& collisionTable() const { return m_coll; }

    /// The default of hook h ran on behalf of the file
    void served(Hook h) const {
        auto& f = m_served[static_cast<int>(h)];
        if (!f.load(std::memory_order_relaxed)) f.store(true, std::memory_order_relaxed);
    }

    /// Start-up report: every record with its reference
    void print() const;
    /// Rate coefficients, cross sections and collision frequencies on a temperature grid (deck key tulip.chemistry_table)
    void writeTable(const std::string& path) const;

private:
    ChemistryModel(ChemistryData data, const CodeUnits& units);
    void buildCollisionTable();
    Real temperatureK(TempMode mode, int species, const ElectronCellState& cell, Real T_mix) const;

    static inline const ChemistryModel* s_model{nullptr};
    ChemistryData m_data;
    Blocks m_blocks;
    CodeUnits m_units;
    std::vector<RateLawChain> m_rxn;                 ///< rate laws of the reactions
    std::vector<amrex::Parser> m_parsers;            ///< owners of the PARSER executors
    CollisionTable m_coll{};
    RateLawChain m_ecoll[kMaxSpecies]{};             ///< electron collisions: nu_es / n_s as a law of T_e
    int m_ecoll_kind[kMaxSpecies]{};                 ///< 0 none, 1 Coulomb, 2 rate law
    std::vector<RateLawChain> m_cool;
    std::vector<char> m_pe_eta_nonzero, m_pe_phi_nonzero;   ///< photoelectron bins with a non-zero fit
    Real m_rate_to_code{0.0}, m_cool_to_code{0.0};
    mutable int m_electron_model{0};                 ///< 0 none, 1 evolved, 2 equal_e_i_temp (set by checkSwitches)
    mutable std::atomic<bool> m_served[static_cast<int>(Hook::Count)]{};
};

} // namespace Chem
} // namespace Tulip

#endif // TULIP_CHEMISTRY_MODEL_H
