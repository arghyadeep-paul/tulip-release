/**
 * @file DefaultProblemHooks.cpp
 * @brief Default weak implementations of optional problem hooks.
 * 
 * If a problem does not implement one of these optional routines in its icbc.cpp
 * or physics.cpp, the linker resolves to these safe no-op or standard fallbacks.
 */

#include "src/Core/ProblemInterface.H"
#include "src/Core/HookRegistry.H"
#include "src/Core/BuildInfo.H"
#include "src/Physics/Chemistry/ChemistryModel.H"
#include <atomic>
#include <cmath>

#if defined(_MSC_VER)
#define TULIP_WEAK __declspec(selectany)
#else
#define TULIP_WEAK __attribute__((weak))
#endif

namespace Tulip {

namespace {
std::atomic<bool> g_default_called[static_cast<int>(Hook::Count)];

const HookInfo kHookInfo[static_cast<int>(Hook::Count)] = {
    {"ProblemInitCell",
     "AMREX_GPU_HOST_DEVICE void ProblemInitCell(Real x, Real y, Real z, int s, SpeciesPrimitiveState& prim, MagneticState& mag, const ProblemParams& params)",
     "uniform stationary fluid (rho = 1, p = 1, B = 0)"},
    {"ProblemUserBoundary",
     "AMREX_GPU_HOST_DEVICE void ProblemUserBoundary(int idim, int side, Real x, Real y, Real z, Real time, int s, SpeciesPrimitiveState& prim, MagneticState& mag, const ProblemParams& params)",
     "leaves the ghost state unchanged"},
    {"ProblemObstacle",
     "AMREX_GPU_HOST_DEVICE bool ProblemObstacle(Real x, Real y, Real z, Real time, int s, ObstacleState& obs, const ProblemParams& params)",
     "no obstacle anywhere"},
    {"ProblemBodyForce",
     "AMREX_GPU_HOST_DEVICE void ProblemBodyForce(Real x, Real y, Real z, Real time, int s, Vector3& g, const ProblemParams& params)",
     "zero acceleration"},
    {"ProblemBackgroundField",
     "AMREX_GPU_HOST_DEVICE void ProblemBackgroundField(Real x, Real y, Real z, Real time, Vector3& B0, const ProblemParams& params)",
     "zero background field"},
    {"ProblemAbsorbingTarget",
     "AMREX_GPU_HOST_DEVICE bool ProblemAbsorbingTarget(Real x, Real y, Real z, Real time, int s, SpeciesPrimitiveState& prim, MagneticState& mag, const ProblemParams& params)",
     "relaxes every species toward its initial state (ProblemInitCell)"},
    {"ProblemTagCell",
     "AMREX_GPU_HOST_DEVICE bool ProblemTagCell(int lev, Real x, Real y, Real z, const amrex::Array4<const Real>& cons, int i, int j, int k, const ProblemParams& params)",
     "tags a cell where the relative density difference across it, along any direction, exceeds problem.amr_thresh (0.1)"},
    {"ProblemCollisionRate",
     "AMREX_GPU_HOST_DEVICE Real ProblemCollisionRate(int s1, int s2, Real rho1, Real rho2, const Vector3& u1, const Vector3& u2, Real T1, Real T2, Real v_rel, const ProblemParams& params)",
     "zero collision frequency (no coupling)"},
    {"ProblemRadiativeCooling",
     "Real ProblemRadiativeCooling(const Real* species_rho, const Real* species_T, Real T_mix, Real T_e, const ProblemParams& params)",
     "zero cooling"},
    {"ProblemSetupReactions",
     "void ProblemSetupReactions(ReactionNetwork& network, const SpeciesRegistry& registry, const ProblemParams& params)",
     "no reactions"},
    {"ProblemReactionRate (or ProblemReactionRates)",
     "Real ProblemReactionRate(int rxn_id, const ElectronCellState& cell, const ProblemParams& params)   or, for all reactions of a cell at once,   void ProblemReactionRates(int num_reactions, const ElectronCellState& cell, const ProblemParams& params, Real* rates)",
     "zero rate"},
    {"ProblemSetupPhotoionization",
     "void ProblemSetupPhotoionization(PhotoChemistry& chem, const ProblemParams& params)",
     "stops the run"},
    {"ProblemPhotoelectronOutcome",
     "void ProblemPhotoelectronOutcome(const PhotoQuery& query, const PhotoCellState& cell, PhotoOutcome& out, const ProblemParams& params)",
     "all photoelectron energy heats the gas, no secondary ionizations"},
    {"ProblemPhotoInflowFlux",
     "AMREX_GPU_HOST_DEVICE Real ProblemPhotoInflowFlux(int bin, Real y, Real z, Real time, Real F0_b, const ProblemParams& params)",
     "uniform, constant illumination"},
    {"ProblemElectronExchangeRate",
     "Real ProblemElectronExchangeRate(int s, const ElectronCellState& cell, const ProblemParams& params)",
     "no thermal exchange between the electrons and the species"},
    {"ProblemEnergyRouting",
     "bool ProblemEnergyRouting(EnergyChannel channel, const ElectronCellState& cell, EnergyRouting& routing, const ProblemParams& params)",
     "keeps the built-in recipients of every channel"},
    {"ProblemInitElectronTemperature",
     "AMREX_GPU_HOST_DEVICE Real ProblemInitElectronTemperature(Real x, Real y, Real z, Real T_ion, const ProblemParams& params)",
     "T_e = T_ion"},
    {"ProblemUserBoundaryElectronTemperature",
     "AMREX_GPU_HOST_DEVICE Real ProblemUserBoundaryElectronTemperature(int idim, int side, Real x, Real y, Real z, Real time, Real T_ion, const ProblemParams& params)",
     "T_e = T_ion"},
    {"ProblemDeclareParameters",
     "void ProblemDeclareParameters(ParameterSet& params)",
     "no declaration (the deck must then have no problem.* keys)"},
    {"ProblemSetupSources",
     "void ProblemSetupSources(SourceManager& sm, const ProblemParams& params)",
     "no problem-specific sources"},
    {"ProblemSetupSpecies",
     "void ProblemSetupSpecies(SpeciesRegistry& registry)",
     "species are taken from PhysicsConfig::addSpecies"},
    {"ProblemCodeUnits",
     "CodeUnits ProblemCodeUnits(const ProblemParams& params)",
     "stops the run (a chemistry file needs the code units of the problem)"},
};
} // namespace

const HookInfo& hookInfo(Hook h) { return kHookInfo[static_cast<int>(h)]; }

void noteDefaultHook(Hook h) {
    auto& f = g_default_called[static_cast<int>(h)];
    if (!f.load(std::memory_order_relaxed)) f.store(true, std::memory_order_relaxed);
}

bool defaultHookCalled(Hook h) { return g_default_called[static_cast<int>(h)].load(std::memory_order_relaxed); }

} // namespace Tulip

namespace Tulip {

TULIP_WEAK
const std::vector<OverrideInfo>& overriddenCoreFiles() {
    // Default fallback: the problem directory overrides no core file (tulip_overrides_generated.cpp replaces this)
    static const std::vector<OverrideInfo> none;
    return none;
}

TULIP_WEAK
void ProblemSetupSpecies(SpeciesRegistry& registry) {
    noteDefaultHook(Hook::SetupSpecies);
    // Default fallback: do nothing, species declared via PhysicsConfig::species
    amrex::ignore_unused(registry);
}

TULIP_WEAK
void ProblemDeclareParameters(ParameterSet& params) {
    noteDefaultHook(Hook::DeclareParameters);
    // Default fallback: no declaration; the problem.* keys of the deck are not checked
    amrex::ignore_unused(params);
}

TULIP_WEAK
void ProblemSetupSources(SourceManager& sm, const ProblemParams& params) {
    noteDefaultHook(Hook::SetupSources);
    // Default fallback: do not register any custom problem sources
    amrex::ignore_unused(sm, params);
}


TULIP_WEAK AMREX_GPU_HOST_DEVICE
Real ProblemCollisionRate(int s1, int s2, Real rho1, Real rho2, const Vector3&, const Vector3&,
                          Real T1, Real T2, Real v_rel, const ProblemParams&) {
    // the COLLISIONS block of the chemistry file
    AMREX_IF_ON_DEVICE((
        const Chem::CollisionTable& t = Chem::deviceCollisionTable();
        if (t.active) return Chem::collisionRate(t, s1, s2, rho1, rho2, T1, T2, v_rel);
    ))
    AMREX_IF_ON_HOST((
        const Chem::ChemistryModel* m = Chem::ChemistryModel::get();
        if (m != nullptr && m->collisionTable().active) {
            m->served(Hook::CollisionRate);
            return Chem::collisionRate(m->collisionTable(), s1, s2, rho1, rho2, T1, T2, v_rel);
        }
        noteDefaultHook(Hook::CollisionRate);
    ))
    // Default fallback: zero collision frequency between all species pairs
    return 0.0;
}

TULIP_WEAK
void ProblemSetupPhotoionization(PhotoChemistry& chem, const ProblemParams& params) {
    if (const Chem::ChemistryModel* m = Chem::ChemistryModel::get(); m != nullptr && m->blocks().photoionization) {
        m->setupPhotoionization(chem);
        return;
    }
    noteDefaultHook(Hook::SetupPhotoionization);
    amrex::ignore_unused(chem, params);
    amrex::Abort("PhysicsConfig::enable_photoionization is set but the problem does not define "
                 "ProblemSetupPhotoionization(PhotoChemistry&, const ProblemParams&) in its physics.cpp");
}

TULIP_WEAK
void ProblemPhotoelectronOutcome(const PhotoQuery& query, const PhotoCellState& cell,
                                 PhotoOutcome& out, const ProblemParams& params) {
    if (const Chem::ChemistryModel* m = Chem::ChemistryModel::get(); m != nullptr && m->blocks().photoelectrons) {
        m->photoelectronOutcome(query, cell, out);
        return;
    }
    noteDefaultHook(Hook::PhotoelectronOutcome);
    amrex::ignore_unused(query, cell, params);
    // Default fallback: all photoelectron energy heats the gas, no secondary ionizations
    out.eta = 1.0;
}

TULIP_WEAK AMREX_GPU_HOST_DEVICE
Real ProblemPhotoInflowFlux(int bin, Real y, Real z, Real time, Real F0_b, const ProblemParams& params) {
    AMREX_IF_ON_HOST((noteDefaultHook(Hook::PhotoInflowFlux);))
    amrex::ignore_unused(bin, y, z, time, params);
    // Default fallback: uniform, constant illumination
    return F0_b;
}

TULIP_WEAK AMREX_GPU_HOST_DEVICE
Real ProblemInitElectronTemperature(Real, Real, Real, Real T_ion, const ProblemParams&) {
    AMREX_IF_ON_HOST((noteDefaultHook(Hook::InitElectronTemperature);))
    // Default fallback: the electrons start in thermal equilibrium with the ions
    return T_ion;
}

TULIP_WEAK AMREX_GPU_HOST_DEVICE
Real ProblemUserBoundaryElectronTemperature(int, int, Real, Real, Real, Real, Real T_ion, const ProblemParams&) {
    AMREX_IF_ON_HOST((noteDefaultHook(Hook::UserBoundaryElectronTemperature);))
    // Default fallback: the ghost electrons have the temperature of the ghost ions
    return T_ion;
}

TULIP_WEAK
Real ProblemElectronExchangeRate(int s, const ElectronCellState& cell, const ProblemParams&) {
    if (const Chem::ChemistryModel* m = Chem::ChemistryModel::get(); m != nullptr && m->blocks().electron_collisions) {
        return m->electronExchangeRate(s, cell);
    }
    noteDefaultHook(Hook::ElectronExchangeRate);
    // Default fallback: no thermal exchange between the electrons and the species
    return 0.0;
}

TULIP_WEAK
bool ProblemEnergyRouting(EnergyChannel, const ElectronCellState&, EnergyRouting&, const ProblemParams&) {
    noteDefaultHook(Hook::EnergyRouting);
    // Default fallback: keep the built-in recipients of every channel
    return false;
}

TULIP_WEAK
Real ProblemRadiativeCooling(const Real* species_rho, const Real* species_T, Real T_mix, Real T_e, const ProblemParams&) {
    if (const Chem::ChemistryModel* m = Chem::ChemistryModel::get(); m != nullptr && m->blocks().cooling) {
        return m->coolingRate(species_rho, species_T, T_mix, T_e);
    }
    noteDefaultHook(Hook::RadiativeCooling);
    // Default fallback: zero radiative cooling loss rate
    return 0.0;
}

TULIP_WEAK
void ProblemSetupReactions(ReactionNetwork& network, const SpeciesRegistry& registry, const ProblemParams& params) {
    if (const Chem::ChemistryModel* m = Chem::ChemistryModel::get(); m != nullptr && m->blocks().reactions) {
        m->setupReactions(network, registry);
        return;
    }
    noteDefaultHook(Hook::SetupReactions);
    // Default fallback: the problem defines no reactions
    amrex::ignore_unused(network, registry, params);
}

TULIP_WEAK
Real ProblemReactionRate(int, const ElectronCellState&, const ProblemParams&) {
    noteDefaultHook(Hook::ReactionRate);
    // Default fallback: zero reaction rate
    return 0.0;
}

TULIP_WEAK
void ProblemReactionRates(int num_reactions, const ElectronCellState& cell, const ProblemParams& params, Real* rates) {
    if (const Chem::ChemistryModel* m = Chem::ChemistryModel::get(); m != nullptr && m->blocks().reactions) {
        m->reactionRates(num_reactions, cell, rates);
        return;
    }
    // Default fallback: the rates one by one (the problem implements this or ProblemReactionRate)
    for (int i = 0; i < num_reactions; ++i) rates[i] = ProblemReactionRate(i, cell, params);
}

TULIP_WEAK AMREX_GPU_HOST_DEVICE
void ProblemUserBoundary(int idim, int side, Real x, Real y, Real z, Real time, int s,
                         SpeciesPrimitiveState& prim,
                         MagneticState& mag,
                         const ProblemParams& params) {
    AMREX_IF_ON_HOST((noteDefaultHook(Hook::UserBoundary);))
    // Default fallback: unused parameters for no-op user boundary hook
    amrex::ignore_unused(idim, side, x, y, z, time, s, prim, mag, params);
}

TULIP_WEAK AMREX_GPU_HOST_DEVICE
bool ProblemAbsorbingTarget(Real x, Real y, Real z, Real time, int s,
                            SpeciesPrimitiveState& prim,
                            MagneticState& mag,
                            const ProblemParams& params) {
    AMREX_IF_ON_HOST((noteDefaultHook(Hook::AbsorbingTarget);))
    amrex::ignore_unused(time);
    // Use initial condition state as the target relaxation reference state
    ProblemInitCell(x, y, z, s, prim, mag, params);
    // Absorb this species towards reference state
    return true;
}

TULIP_WEAK AMREX_GPU_HOST_DEVICE
bool ProblemObstacle(Real x, Real y, Real z, Real time, int s,
                     ObstacleState& obs, const ProblemParams& params) {
    AMREX_IF_ON_HOST((noteDefaultHook(Hook::Obstacle);))
    amrex::ignore_unused(x, y, z, time, s, obs, params);
    // Mark cell as outside obstacle by default
    obs.is_inside = false;
    return false;
}

TULIP_WEAK AMREX_GPU_HOST_DEVICE
void ProblemBodyForce(Real x, Real y, Real z, Real time, int s,
                      Vector3& g, const ProblemParams& params) {
    AMREX_IF_ON_HOST((noteDefaultHook(Hook::BodyForce);))
    amrex::ignore_unused(x, y, z, time, s, params);
    // Default zero gravitational / body force acceleration vector
    g = Vector3{0.0, 0.0, 0.0};
}

TULIP_WEAK AMREX_GPU_HOST_DEVICE
void ProblemBackgroundField(Real x, Real y, Real z, Real time,
                            Vector3& B0, const ProblemParams& params) {
    AMREX_IF_ON_HOST((noteDefaultHook(Hook::BackgroundField);))
    amrex::ignore_unused(x, y, z, time, params);
    // Default zero static background magnetic field
    B0 = Vector3{0.0, 0.0, 0.0};
}

TULIP_WEAK AMREX_GPU_HOST_DEVICE
bool ProblemTagCell(int lev, Real x, Real y, Real z,
                    const amrex::Array4<const Real>& cons,
                    int i, int j, int k, const ProblemParams& params) {
    AMREX_IF_ON_HOST((noteDefaultHook(Hook::TagCell);))
    amrex::ignore_unused(lev, x, y, z);
    // Relative density gradient |rho(i+1) - rho(i-1)| / min(rho(i+1), rho(i-1)) along every direction above the refinement
    // threshold (written without a division, so that vacuum neighbours need no regularization)
    const Real thresh = params.has("amr_thresh") ? params.get("amr_thresh") : 0.1;
    auto jumps = [&](Real rp, Real rm) { return amrex::Math::abs(rp - rm) > thresh * amrex::min(rp, rm); };
    bool tag = jumps(cons(i + 1, j, k, D_INDEX), cons(i - 1, j, k, D_INDEX));
#if (AMREX_SPACEDIM >= 2)
    tag = tag || jumps(cons(i, j + 1, k, D_INDEX), cons(i, j - 1, k, D_INDEX));
#endif
#if (AMREX_SPACEDIM == 3)
    tag = tag || jumps(cons(i, j, k + 1, D_INDEX), cons(i, j, k - 1, D_INDEX));
#endif
    return tag;
}

TULIP_WEAK AMREX_GPU_HOST_DEVICE
bool ProblemTagCell(int lev, Real x, Real y, Real z,
                    const amrex::Array4<const Real>& cons,
                    const amrex::Array4<const Real>& mag,
                    int i, int j, int k, const ProblemParams& params) {
    // Forward magnetic-enabled signature to standard conserved tagger
    amrex::ignore_unused(mag);
    return ProblemTagCell(lev, x, y, z, cons, i, j, k, params);
}

TULIP_WEAK AMREX_GPU_HOST_DEVICE
void ProblemInitCell(Real x, Real y, Real z, int s,
                     SpeciesPrimitiveState& prim,
                     MagneticState& mag,
                     const ProblemParams& params) {
    AMREX_IF_ON_HOST((noteDefaultHook(Hook::InitCell);))
    amrex::ignore_unused(x, y, z, s, params);
    // Default fallback initialization: uniform stationary fluid (rho=1, p=1, u=0, B=0)
    prim.rho = 1.0;
    prim.pressure = 1.0;
    prim.vx = 0.0;
    prim.vy = 0.0;
    prim.vz = 0.0;
    mag.Bx = 0.0;
    mag.By = 0.0;
    mag.Bz = 0.0;
    mag.psi = 0.0;
}

TULIP_WEAK
CodeUnits ProblemCodeUnits(const ProblemParams& params) {
    noteDefaultHook(Hook::CodeUnits);
    amrex::ignore_unused(params);
    amrex::Abort("The deck names a chemistry file (tulip.chemistry_file), but the problem does not define its code units: implement "
                 "CodeUnits ProblemCodeUnits(const ProblemParams& params) in physics.cpp (see the user guide, chapter of the chemistry file)");
    return CodeUnits(1.0, 1.0, 1.0);
}

} // namespace Tulip
