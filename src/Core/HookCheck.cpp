/**
 * @file HookCheck.cpp
 * @brief Start-up check of the problem hooks (see HookCheck.H).
 */

#include "src/Core/HookCheck.H"
#include "src/Core/HookRegistry.H"
#include "src/Physics/Sources/EngineRegistry.H"
#include "src/Physics/Chemistry/ChemistryModel.H"

#include <AMReX_Print.H>
#include <AMReX_Array4.H>

#include <array>
#include <string>
#include <vector>

namespace Tulip {

namespace {

struct Row {
    Hook hook;
    std::string needed_by;   ///< feature that needs the hook ("" for an optional hook)
    bool required;           ///< the run cannot work with the default
};

/// Cell state with every species at unit number density and unit pressure, for probing the host rate hooks
ElectronCellState probeCell(const SpeciesRegistry& registry, const HookContext& ctx) {
    ElectronCellState c;
    const int ns = registry.numSpecies();
    c.num_species = ns;
    c.electrons_evolved = ctx.electrons_evolved;
    c.equal_e_i_temp = ctx.equal_e_i_temp;
    for (int s = 0; s < ns; ++s) {
        const Species& sp = registry.getSpecies(s);
        c.m[s] = sp.mass;
        c.n[s] = 1.0;
        c.rho[s] = sp.mass;
        c.dof[s] = sp.thermal_particles;
        c.p[s] = sp.thermal_particles;       // T = p / (dof n) = 1
        c.T[s] = 1.0;
        c.Z[s] = sp.is_charged ? sp.charge_state : 0.0;
        c.gamma[s] = sp.eos ? sp.eos->gamma() : 5.0 / 3.0;
        c.n_heavy += c.n[s];
        c.n_e += c.Z[s] * c.n[s];
    }
    if (ctx.electrons_evolved || ctx.equal_e_i_temp) {
        c.T_e = 1.0;
        c.p_e = c.n_e * c.T_e;
        c.gamma_e = ctx.electrons_evolved ? ctx.gamma_e : 0.0;
    }
    return c;
}

} // namespace

void checkProblemHooks(const PhysicsConfig& config, const SpeciesRegistry& registry, const ProblemParams& params,
                       const HookContext& ctx) {
    const int ns = registry.numSpecies();
    std::vector<Row> rows;
    auto need = [&](Hook h, const std::string& by) { rows.push_back({h, by, true}); };
    auto optional = [&](Hook h, const std::string& by) { rows.push_back({h, by, false}); };

    if (!ctx.restarting) need(Hook::InitCell, "always (initial state)");
    if (ctx.userdef_boundary) need(Hook::UserBoundary, "a boundary of type userdef / open_inflow");
    if (config.has_obstacle || ctx.shell_body) need(Hook::Obstacle, config.has_obstacle ? "has_obstacle" : "shell.inner_bc = body / body_flow");
    if (config.enable_background_field) need(Hook::BackgroundField, "enable_background_field");
    // the hooks that the engines declare (EngineRegistry.H)
    for (const std::string& id : config.enabledEngines()) {
        const EngineInfo* e = EngineRegistry::instance().find(id);
        if (e == nullptr) continue;   // the solver stops on an unknown engine before this check
        for (Hook h : e->required_hooks) need(h, "engine '" + id + "'");
        for (Hook h : e->optional_hooks) optional(h, "engine '" + id + "'");
    }
    if (ctx.absorbing) optional(Hook::AbsorbingTarget, "absorbing layer");
    if (ctx.electrons_evolved) optional(Hook::ElectronExchangeRate, "electron_model = evolved");

    // ---- probe: call the hook once; a weak default records that it ran
    const ElectronCellState cell = probeCell(registry, ctx);
    SpeciesPrimitiveState prim;
    MagneticState mag;
    ObstacleState obs;
    Vector3 vec{0.0, 0.0, 0.0};
    std::array<Real, kMaxSpecies> rho_s{}, T_s{};
    for (int s = 0; s < ns; ++s) { rho_s[s] = cell.rho[s]; T_s[s] = cell.T[s]; }
    for (const Row& r : rows) {
        switch (r.hook) {
            case Hook::InitCell: ProblemInitCell(0.0, 0.0, 0.0, 0, prim, mag, params); break;
            case Hook::UserBoundary: ProblemUserBoundary(0, 0, 0.0, 0.0, 0.0, 0.0, 0, prim, mag, params); break;
            case Hook::Obstacle: ProblemObstacle(0.0, 0.0, 0.0, 0.0, 0, obs, params); break;
            case Hook::BodyForce: ProblemBodyForce(0.0, 0.0, 0.0, 0.0, 0, vec, params); break;
            case Hook::BackgroundField: ProblemBackgroundField(0.0, 0.0, 0.0, 0.0, vec, params); break;
            case Hook::AbsorbingTarget: ProblemAbsorbingTarget(0.0, 0.0, 0.0, 0.0, 0, prim, mag, params); break;
            case Hook::CollisionRate:
                if (ns >= 2) ProblemCollisionRate(0, 1, cell.rho[0], cell.rho[1], vec, vec, 1.0, 1.0, 1.0, params);
                break;
            case Hook::RadiativeCooling:
                ProblemRadiativeCooling(rho_s.data(), T_s.data(), 1.0, ctx.electrons_evolved ? 1.0 : 0.0, params);
                break;
            case Hook::ReactionRate:
                if (ctx.num_reactions > 0) {
                    std::vector<Real> rates(static_cast<size_t>(ctx.num_reactions));
                    ProblemReactionRates(ctx.num_reactions, cell, params, rates.data());
                }
                break;
            case Hook::PhotoelectronOutcome: {
                PhotoQuery q;
                PhotoCellState pc;
                PhotoOutcome out;
                ProblemPhotoelectronOutcome(q, pc, out, params);
                break;
            }
            case Hook::PhotoInflowFlux: ProblemPhotoInflowFlux(0, 0.0, 0.0, 0.0, 1.0, params); break;
            case Hook::ElectronExchangeRate: ProblemElectronExchangeRate(0, cell, params); break;
            default: break;   // SetupReactions / SetupPhotoionization ran during the construction of the engines
        }
    }
    // ---- the chemistry file: its blocks implement the hooks of their physics. A hook of the problem for the same physics would
    // replace the file (or the file the hook) without a message: the defaults record whether they served the file
    const Chem::ChemistryModel* chem = Chem::ChemistryModel::get();
    if (chem != nullptr) {
        if (chem->provides(Hook::ReactionRate) && ctx.num_reactions > 0) {
            // the single-reaction form: its weak default records that it ran; a problem's own version would be ignored
            ProblemReactionRate(0, cell, params);
            if (!defaultHookCalled(Hook::ReactionRate)) {
                amrex::Abort("Tulip: the problem defines ProblemReactionRate, and the chemistry file " + chem->data().path +
                             " has [reaction] blocks: remove the hook or the blocks");
            }
        }
        chem->checkHookConflicts();
    }
    auto fromFile = [&](Hook h) { return chem != nullptr && chem->provides(h); };

    // ---- result
    std::vector<std::string> missing;
    for (const Row& r : rows) {
        if (r.required && defaultHookCalled(r.hook) && !fromFile(r.hook)) {
            const HookInfo& hi = hookInfo(r.hook);
            missing.push_back(std::string("  ") + hi.name + "  (needed by " + r.needed_by + "; without it the default would run: " + hi.default_behaviour +
                              ")\n      implement in physics.cpp or icbc.cpp:  " + hi.signature + ";");
        }
    }
    if (!missing.empty()) {
        std::string msg = "Tulip: " + std::to_string(missing.size()) +
                          " problem hook(s) that an enabled feature needs are not implemented by the problem:\n";
        for (const auto& m : missing) msg += m + "\n";
        msg += "A function with the right name but a different signature is rejected by the compiler (no previous prototype).";
        amrex::Abort(msg);
    }

    amrex::Print() << "Problem hooks (from the problem, or the default of the core):\n";
    for (const Row& r : rows) {
        const HookInfo& hi = hookInfo(r.hook);
        amrex::Print() << "  " << hi.name << std::string(hi.name[0] ? 40 - std::min<size_t>(39, std::string(hi.name).size()) : 1, ' ')
                       << (fromFile(r.hook) ? "chemistry file " + chem->data().path
                                            : (defaultHookCalled(r.hook) ? "default: " + std::string(hi.default_behaviour) : std::string("problem")))
                       << "   [" << r.needed_by << "]\n";
    }
    // hooks that the setup called in any case: their default records it
    for (Hook h : {Hook::DeclareParameters, Hook::SetupSources}) {
        const HookInfo& hi = hookInfo(h);
        amrex::Print() << "  " << hi.name << std::string(40 - std::string(hi.name).size(), ' ')
                       << (defaultHookCalled(h) ? "default: " + std::string(hi.default_behaviour) : std::string("problem")) << "\n";
    }
}

} // namespace Tulip
