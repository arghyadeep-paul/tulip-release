/**
 * @file ChemistryModel.cpp
 * @brief The chemistry file of a run in code units (see ChemistryModel.H).
 */
#include "src/Physics/Chemistry/ChemistryModel.H"
#include "src/Core/ProblemInterface.H"
#include "src/Core/SpeciesRegistry.H"
#include "src/Physics/Radiation/PhotoChemistry.H"
#include "src/Physics/Sources/ElectronCoupling.H"
#include "src/Physics/Sources/ReactionNetwork.H"
#include <AMReX_GpuDevice.H>
#include <AMReX_Print.H>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <sstream>

namespace Tulip {
namespace Chem {

AMREX_DEVICE_GLOBAL_VARIABLE(CollisionTable, g_collision_table);

namespace {
std::unique_ptr<ChemistryModel> g_model;

/// A law of the file as a RateLaw (PARSER expressions compiled for host and device)
RateLaw toRateLaw(const LawText& L, const double* upsilon, std::vector<amrex::Parser>& parsers, const ChemistryData& d) {
    RateLaw r;
    static const std::map<std::string, Law> ids = {
        {"CONST", Law::Const}, {"POWER", Law::Power}, {"KOOIJ", Law::Kooij}, {"HUI_GNEDIN", Law::HuiGnedin},
        {"EXCITATION", Law::Excitation}, {"DIELECTRONIC", Law::Dielectronic}, {"KOOIJ_CEN", Law::KooijCen},
        {"PARSER", Law::Parser}, {"ONSPOT", Law::OnSpot}, {"RR_BADNELL", Law::RrBadnell}, {"DR_BADNELL", Law::DrBadnell},
        {"VORONOV", Law::Voronov}, {"KINGDON_FERLAND", Law::KingdonFerland}};
    r.id = static_cast<int>(ids.at(L.name));
    for (size_t i = 0; i < L.p.size() && i < static_cast<size_t>(kLawMaxParams); ++i) r.p[i] = L.p[i];
    if (L.name == "EXCITATION") for (int i = 0; i < 5; ++i) r.p[4 + i] = upsilon[i];
    if (L.name == "PARSER") {
        amrex::Parser p(L.expr);
        for (const auto& [k, v] : predefinedConstants()) p.setConstant(k, v);
        for (const auto& [k, v] : d.constants) p.setConstant(k, v);
        p.registerVariables({"T"});
        r.ex = p.compile<1>();
        parsers.push_back(p);
    }
    return r;
}

RateLawChain toChain(const LawText& L, const std::vector<LawText>& times, const double* upsilon, double lo, double hi,
                     std::vector<amrex::Parser>& parsers, const ChemistryData& d) {
    RateLawChain c;
    c.law[0] = toRateLaw(L, upsilon, parsers, d);
    const double none[5] = {0, 0, 0, 0, 0};
    for (size_t i = 0; i < times.size(); ++i) c.law[1 + i] = toRateLaw(times[i], none, parsers, d);
    c.n = 1 + static_cast<int>(times.size());
    c.T_min = lo;
    c.T_max = hi;
    return c;
}

std::string lawString(const LawText& L) {
    std::ostringstream o;
    o << L.name;
    for (double v : L.p) o << " " << std::setprecision(6) << v;
    if (!L.expr.empty()) o << " " << L.expr;
    return o.str();
}

const char* tempName(TempMode m) {
    switch (m) {
    case TempMode::Te: return "T_e";
    case TempMode::Pair: return "pair";
    case TempMode::Mix: return "mix";
    case TempMode::Species: return "species";
    default: return "none";
    }
}
} // namespace

void ChemistryModel::load(const std::string& path, const ProblemParams& params, const CodeUnits& units) {
    if (g_model && g_model->data().path == path) return;   // the solver of the spherical shell uses the model of the run
    if (g_model) amrex::Abort("ChemistryModel::load: another chemistry file is already loaded");
    g_model.reset(new ChemistryModel(readChemistryFile(path, params), units));
    s_model = g_model.get();
    // the PARSER executors belong to AMReX: release the model before AMReX finalizes, not at program exit
    amrex::ExecOnFinalize([]() { s_model = nullptr; g_model.reset(); });
}

ChemistryModel::ChemistryModel(ChemistryData data, const CodeUnits& units) : m_data(std::move(data)), m_units(units) {
    m_blocks.reactions = m_data.has("REACTIONS");
    m_blocks.photoionization = m_data.has("PHOTOIONIZATION");
    m_blocks.photoelectrons = m_data.has("PHOTOELECTRONS");
    m_blocks.cooling = m_data.has("COOLING");
    m_blocks.collisions = m_data.has("COLLISIONS");
    m_blocks.electron_collisions = m_data.has("ELECTRON_COLLISIONS");
    m_rate_to_code = m_units.t0() / m_units.n0();   // events cm^-3 s^-1 -> code (CodeUnits::volumetricRate)
    m_cool_to_code = m_units.t0() / m_units.P0();   // erg cm^-3 s^-1 -> code (CodeUnits::coolingRate)
    for (const auto& r : m_data.reactions) {
        m_rxn.push_back(toChain(r.law, r.times, r.upsilon, r.clamp_min, r.clamp_max, m_parsers, m_data));
    }
    for (const auto& c : m_data.cooling) {
        const double none[5] = {0, 0, 0, 0, 0};
        m_cool.push_back(toChain(c.law, c.times, none, c.clamp_min, c.clamp_max, m_parsers, m_data));
    }
    // electron collisions
    for (int s = 0; s < static_cast<int>(m_data.species.size()); ++s) {
        m_ecoll_kind[s] = (m_data.species[s].Z > 0.0 && m_data.electron_collisions.def_ion.name == "COULOMB") ? 1 : 0;
    }
    for (const auto& [s, L] : m_data.electron_collisions.species) {
        if (L.name == "COULOMB") { m_ecoll_kind[s] = 1; continue; }
        const double none[5] = {0, 0, 0, 0, 0};
        m_ecoll[s] = toChain(L, {}, none, 0.0, 0.0, m_parsers, m_data);
        m_ecoll_kind[s] = 2;
    }
    for (const auto& a : m_data.photoelectrons.eta) m_pe_eta_nonzero.push_back(a[0] != 0.0 || a[1] != 0.0 || a[2] != 0.0 || a[3] != 0.0);
    for (const auto& b : m_data.photoelectrons.phi) m_pe_phi_nonzero.push_back(b[0] != 0.0 || b[1] != 0.0 || b[2] != 0.0 || b[3] != 0.0);
    buildCollisionTable();
}

void ChemistryModel::buildCollisionTable() {
    CollisionTable& t = m_coll;
    t = CollisionTable{};
    const int ns = static_cast<int>(m_data.species.size());
    t.num_species = ns;
    t.n0 = m_units.n0();
    t.T0 = m_units.T0();
    t.V0 = m_units.v0();
    t.t0 = m_units.t0();
    const CollisionData& c = m_data.collisions;
    t.T_min = c.tmin;
    for (int s = 0; s < ns; ++s) {
        const SpeciesData& d = m_data.species[s];
        t.sp[s] = CollisionSpecies{d.mass_u * Const::m_u, d.mass_u, d.Z, d.alpha};
        t.m_code[s] = d.mass_u * Const::m_u / m_units.massUnit();
    }
    if (!m_data.has("COLLISIONS")) return;
    t.active = 1;
    auto build = [&](const LawText& L, double scale, double tmax, int line) {
        CollisionLaw out;
        static const std::map<std::string, CollLaw> ids = {
            {"", CollLaw::None}, {"NONE", CollLaw::None}, {"COULOMB", CollLaw::Coulomb}, {"LANGEVIN", CollLaw::Langevin},
            {"RESONANT", CollLaw::Resonant}, {"DIFFUSION", CollLaw::Diffusion}, {"HARD_SPHERE", CollLaw::HardSphere},
            {"PARSER", CollLaw::Parser}};
        out.id = static_cast<int>(ids.at(L.name));
        for (size_t i = 0; i < L.p.size() && i < static_cast<size_t>(kCollMaxParams); ++i) out.p[i] = L.p[i];
        if (L.name == "DIFFUSION") {
            // p = kind, A, s, phi0, S, S', then scale, t_max, pD(t_max) and the logarithmic slope at t_max (central difference in
            // ln T, h = 1e-4): the continuation above t_max
            out.p[6] = scale;
            out.p[7] = tmax;
            if (tmax > 0.0) {
                const double h = 1.0e-4;
                out.p[8] = pDBelow(out.p, tmax);
                out.p[9] = (std::log(pDBelow(out.p, tmax * std::exp(h))) - std::log(pDBelow(out.p, tmax * std::exp(-h)))) / (2.0 * h);
            }
        } else if (scale != 1.0 || tmax != 0.0) {
            amrex::Abort("chemistry file " + m_data.path + ", line " + std::to_string(line) + ": scale and t_max belong to the collision law DIFFUSION");
        }
        if (L.name == "PARSER") {
            amrex::Parser p(L.expr);
            for (const auto& [k, v] : predefinedConstants()) p.setConstant(k, v);
            for (const auto& [k, v] : m_data.constants) p.setConstant(k, v);
            p.registerVariables({"n1", "n2", "T1", "T2"});
            out.ex = p.compile<4>();
            m_parsers.push_back(p);
        }
        return out;
    };
    for (int a = 0; a < ns; ++a) {
        for (int b = 0; b < ns; ++b) {
            if (a == b) continue;
            const bool ia = m_data.species[a].Z > 0.0, ib = m_data.species[b].Z > 0.0;
            const CollisionPairData* pair = nullptr;
            for (const auto& p : c.pairs) if ((p.s1 == a && p.s2 == b) || (p.s1 == b && p.s2 == a)) pair = &p;
            CollisionLaw L;
            if (pair) L = build(pair->law, pair->scale, pair->tmax, pair->line);
            else if (ia && ib) L = build(c.def_ii, c.scale_ii, c.tmax_ii, 0);
            else if (ia != ib) L = build(c.def_in, c.scale_in, c.tmax_in, 0);
            else L = build(c.def_nn, c.scale_nn, c.tmax_nn, 0);
            const bool in_law = (L.id == static_cast<int>(CollLaw::Langevin) || L.id == static_cast<int>(CollLaw::Resonant));
            if (in_law && ia == ib) {
                amrex::Abort("chemistry file " + m_data.path + ": LANGEVIN and RESONANT are laws of an ion-neutral pair (" +
                             m_data.species[a].name + ", " + m_data.species[b].name + ")");
            }
            if (L.id == static_cast<int>(CollLaw::Coulomb) && !(ia && ib)) {
                amrex::Abort("chemistry file " + m_data.path + ": COULOMB is a law of an ion-ion pair (" + m_data.species[a].name + ", " +
                             m_data.species[b].name + ")");
            }
            if (L.id == static_cast<int>(CollLaw::Langevin) && !((ia ? m_data.species[b].alpha : m_data.species[a].alpha) > 0.0)) {
                amrex::Abort("chemistry file " + m_data.path + ": LANGEVIN needs the polarizability of the neutral " +
                             (ia ? m_data.species[b].name : m_data.species[a].name) + " (key polarizability of its [species] block)");
            }
            t.law[a][b] = L;
            t.ion_first[a][b] = ia ? a : b;
        }
    }
#if defined(AMREX_USE_GPU)
    amrex::Gpu::memcpy_from_host_to_device_global_async(g_collision_table, &t, sizeof(CollisionTable));
    amrex::Gpu::streamSynchronize();
#else
    g_collision_table = t;
#endif
}

void ChemistryModel::registerSpecies(PhysicsConfig& config) const {
    for (const auto& s : m_data.species) {
        config.addSpecies(s.name, s.mass_u * Const::m_u / m_units.massUnit(), s.Z, s.gamma, s.thermal, s.trace);
    }
}

void ChemistryModel::checkSwitches(const PhysicsConfig& config, bool electrons_evolved) const {
    m_electron_model = electrons_evolved ? 1 : (config.electron_model == ElectronModel::EqualTemperature ? 2 : 0);
    std::string err;
    auto pair = [&](bool sw, const char* swname, bool blk, const char* blkname) {
        if (sw && !blk) err += std::string("  ") + swname + " is on in ProblemSetupPhysics, but the file has no " + blkname + " block\n";
        if (!sw && blk) err += std::string("  the file has ") + blkname + ", but " + swname + " is off in ProblemSetupPhysics\n";
    };
    // the switches are the engines (EngineRegistry.H), set by name or by the equivalent flag
    const std::vector<std::string> on = config.enabledEngines();
    auto engine = [&](const char* id) { return std::find(on.begin(), on.end(), id) != on.end(); };
    pair(engine("reactions"), "enable_chemical_reactions", has("REACTIONS"), "[reaction]");
    pair(engine("photoionization"), "enable_photoionization", has("PHOTOIONIZATION"), "spectrum + [photoionization]");
    pair(engine("cooling"), "enable_radiative_cooling", has("COOLING"), "[cooling]");
    pair(engine("collisions"), "enable_collisional_coupling", has("COLLISIONS"), "[collisions] / [collision]");
    if (has("ELECTRON_COLLISIONS") && !electrons_evolved) {
        err += "  the file has [electron_collisions] / [electron_collision], but the electrons are not evolved (electron_model = Evolved in ProblemSetupPhysics)\n";
    }
    if (has("SPECIES") && !config.species.empty()) {
        err += "  the file has [species] blocks, and ProblemSetupPhysics registers species too (config.addSpecies): the species come from one place\n";
    }
    if (!has("SPECIES") && (has("REACTIONS") || has("PHOTOIONIZATION") || has("COOLING") || has("COLLISIONS"))) {
        err += "  the file has physics blocks but no [species] block\n";
    }
    if (!err.empty()) {
        amrex::Abort("Tulip: the switches of ProblemSetupPhysics and the blocks of the chemistry file " + m_data.path +
                     " disagree (a process is on only if both say so):\n" + err);
    }
}

bool ChemistryModel::provides(Hook h) const {
    switch (h) {
    case Hook::SetupReactions:
    case Hook::ReactionRate: return has("REACTIONS");
    case Hook::SetupPhotoionization: return has("PHOTOIONIZATION");
    case Hook::PhotoelectronOutcome: return has("PHOTOELECTRONS");
    case Hook::RadiativeCooling: return has("COOLING");
    case Hook::CollisionRate: return has("COLLISIONS");
    case Hook::ElectronExchangeRate: return has("ELECTRON_COLLISIONS");
    default: return false;
    }
}

void ChemistryModel::checkHookConflicts() const {
    std::string err;
    for (Hook h : {Hook::SetupReactions, Hook::ReactionRate, Hook::SetupPhotoionization, Hook::PhotoelectronOutcome, Hook::RadiativeCooling,
                   Hook::CollisionRate, Hook::ElectronExchangeRate}) {
        if (provides(h) && !m_served[static_cast<int>(h)].load(std::memory_order_relaxed)) {
            err += std::string("  ") + hookInfo(h).name + "\n";
        }
    }
    if (!err.empty()) {
        amrex::Abort("Tulip: the problem defines hook(s) for physics that the chemistry file " + m_data.path +
                     " provides; one of the two would silently replace the other. Remove the hook or the block:\n" + err);
    }
}

// ============================================================================================================== reactions
void ChemistryModel::setupReactions(ReactionNetwork& network, const SpeciesRegistry& registry) const {
    served(Hook::SetupReactions);
    const Real eV = m_units.energyEV(1.0);
    for (size_t i = 0; i < m_data.reactions.size(); ++i) {
        const ReactionData& x = m_data.reactions[i];
        Reaction r = parseReaction(x.equation, registry, x.heat_eV * eV, x.has_eenergy ? x.eenergy_eV * eV : 0.0, x.inherit);
        r.name = x.name;
        r.centre_of_mass = x.centre_of_mass;
        r.heat_to = x.heat_to;
        const int got = network.add(r);
        if (got != static_cast<int>(i)) amrex::Abort("ChemistryModel: reaction order");
    }
}

Real ChemistryModel::temperatureK(TempMode mode, int species, const ElectronCellState& cell, Real T_mix) const {
    switch (mode) {
    case TempMode::Te: return ((m_electron_model != 0) ? cell.T_e : T_mix) * m_units.T0();
    case TempMode::Mix: return T_mix * m_units.T0();
    case TempMode::Species: return cell.T[species] * m_units.T0();
    default: return 0.0;
    }
}

void ChemistryModel::ratesCGS(const Real* n, const Real* T_species, Real T_te, Real T_mix, Real* R) const {
    const int nr = static_cast<int>(m_data.reactions.size());
    Real ne = 0.0;
    for (size_t s = 0; s < m_data.species.size(); ++s) ne += m_data.species[s].Z * n[s];
    for (int i = 0; i < nr; ++i) {
        const ReactionData& x = m_data.reactions[i];
        R[i] = 0.0;
        if (x.onspot_parent >= 0) continue;
        Real k;
        if (x.temp == TempMode::None) {
            k = evalChain(m_rxn[i], 1.0);
        } else {
            Real T;
            if (x.temp == TempMode::Pair) {
                const int a = x.reactants[0].first, b = x.reactants[1].first;
                const Real ma = m_data.species[a].mass_u, mb = m_data.species[b].mass_u;
                T = (ma * T_species[b] + mb * T_species[a]) / (ma + mb);
            } else if (x.temp == TempMode::Te) {
                T = T_te;
            } else if (x.temp == TempMode::Mix) {
                T = T_mix;
            } else {
                T = T_species[x.temp_species];
            }
            if (!(T > 0.0)) continue;
            k = evalChain(m_rxn[i], T);
        }
        for (int e = 0; e < x.electrons_in; ++e) k *= ne;
        for (const auto& [s, c] : x.reactants) for (int j = 0; j < c; ++j) k *= n[s];
        R[i] = k;
    }
    // photons absorbed on the spot: the rate of the parent, shared among its absorbers by n sigma
    for (int i = 0; i < nr; ++i) {
        const ReactionData& x = m_data.reactions[i];
        if (x.onspot_parent < 0) continue;
        Real sum = 0.0;
        for (const auto& y : m_data.reactions) if (y.onspot_parent == x.onspot_parent) sum += n[y.reactants[0].first] * y.onspot_sigma;
        R[i] = (sum > 0.0) ? R[x.onspot_parent] * n[x.reactants[0].first] * x.onspot_sigma / sum : Real(0.0);
    }
}

void ChemistryModel::reactionRates(int num_reactions, const ElectronCellState& cell, Real* rates) const {
    served(Hook::ReactionRate);
    const int nr = static_cast<int>(m_data.reactions.size());
    if (num_reactions != nr) amrex::Abort("ChemistryModel::reactionRates: the network has " + std::to_string(num_reactions) + " reactions, the file " + std::to_string(nr));
    const Real n0 = m_units.n0(), T0 = m_units.T0();
    Real n[kMaxSpecies], T[kMaxSpecies];
    Real psum = 0.0, nth = 0.0;
    for (int s = 0; s < cell.num_species; ++s) {
        n[s] = std::max(cell.n[s], Real(0.0)) * n0;
        T[s] = cell.T[s] * T0;
        psum += cell.p[s];
        nth += cell.dof[s] * cell.n[s];
    }
    const Real T_mix = (nth > 0.0) ? psum / nth : Real(0.0);
    const Real T_te = ((m_electron_model != 0) ? cell.T_e : T_mix) * T0;
    Real R[512];
    if (nr > 512) amrex::Abort("ChemistryModel: at most 512 reactions");
    ratesCGS(n, T, T_te, T_mix * T0, R);
    for (int i = 0; i < nr; ++i) {
        const Real r = R[i] * m_rate_to_code;
        rates[i] = (r > 0.0) ? r : Real(0.0);
    }
}

void ChemistryModel::photoRatesCGS(const Real* N, Real* rate, Real* tau) const {
    const int nb = static_cast<int>(m_data.bins.size()), na = static_cast<int>(m_data.absorbers.size());
    for (int a = 0; a < na; ++a) rate[a] = 0.0;
    for (int b = 0; b < nb; ++b) {
        Real t = 0.0;
        for (int a = 0; a < na; ++a) t += m_data.absorbers[a].sigma[b] * N[m_data.absorbers[a].parent];
        if (tau) tau[b] = t;
        const Real phi = m_data.bins[b].flux / (m_data.bins[b].E_eV * Const::eV) * std::exp(-t);   // photons cm^-2 s^-1
        for (int a = 0; a < na; ++a) rate[a] += phi * m_data.absorbers[a].sigma[b];
    }
}

void ChemistryModel::parcelRatesCGS(const Real* n_in, Real T, const Real* photo_rate, Real* dndt) const {
    const int ns = static_cast<int>(m_data.species.size()), nr = static_cast<int>(m_data.reactions.size());
    Real n[kMaxSpecies], Ts[kMaxSpecies];
    for (int s = 0; s < ns; ++s) { n[s] = (n_in[s] > 0.0) ? n_in[s] : 0.0; Ts[s] = T; dndt[s] = 0.0; }
    Real R[512];
    ratesCGS(n, Ts, T, T, R);
    for (int i = 0; i < nr; ++i) {
        for (const auto& [s, c] : m_data.reactions[i].reactants) dndt[s] -= c * R[i];
        for (const auto& [s, c] : m_data.reactions[i].products) dndt[s] += c * R[i];
    }
    for (size_t a = 0; a < m_data.absorbers.size(); ++a) {
        const AbsorberData& ab = m_data.absorbers[a];
        const Real r = photo_rate[a] * n[ab.parent];
        dndt[ab.parent] -= r;
        dndt[ab.child] += r;
    }
}

ChemistryModel::Equilibrium ChemistryModel::photochemicalEquilibrium(const std::vector<Real>& n_start, Real T, const std::vector<Real>& photo_rate) const {
    const int ns = static_cast<int>(m_data.species.size());
    Equilibrium e;
    e.n.assign(ns, 0.0);
    // elements: conserved exactly by renormalising after every step when every species holds one element
    bool single = true;
    std::vector<std::string> el(ns);
    for (int s = 0; s < ns; ++s) {
        single = single && (m_data.species[s].elements.size() == 1 && m_data.species[s].elements.begin()->second == 1);
        el[s] = m_data.species[s].elements.begin()->first;
    }
    std::map<std::string, Real> total;
    Real ntot = 0.0;
    for (int s = 0; s < ns; ++s) { total[el[s]] += n_start[s]; ntot += n_start[s]; }
    const Real floor = 1.0e-30 * ntot;
    std::vector<Real> n(n_start), x(ns), f(ns), r(ns), xp(ns), fp(ns);
    std::vector<Real> J(static_cast<size_t>(ns) * ns);
    auto solve = [&](std::vector<Real>& A, std::vector<Real>& b) {   // Gaussian elimination with partial pivoting
        for (int c = 0; c < ns; ++c) {
            int piv = c;
            for (int q = c + 1; q < ns; ++q) if (std::fabs(A[q * ns + c]) > std::fabs(A[piv * ns + c])) piv = q;
            if (!(std::fabs(A[piv * ns + c]) > 0.0)) return false;
            if (piv != c) { for (int k = 0; k < ns; ++k) std::swap(A[c * ns + k], A[piv * ns + k]); std::swap(b[c], b[piv]); }
            for (int q = c + 1; q < ns; ++q) {
                const Real m = A[q * ns + c] / A[c * ns + c];
                for (int k = c; k < ns; ++k) A[q * ns + k] -= m * A[c * ns + k];
                b[q] -= m * b[c];
            }
        }
        for (int c = ns - 1; c >= 0; --c) {
            Real sum = b[c];
            for (int k = c + 1; k < ns; ++k) sum -= A[c * ns + k] * b[k];
            b[c] = sum / A[c * ns + c];
        }
        return true;
    };
    // backward-Euler steps of growing length (Newton with a difference-quotient Jacobian; x2 after a converged step, /8 after a
    // failed one) until a step of >= 1e13 s no longer changes the state
    Real dt = 1.0e-6;
    for (e.steps = 0; e.steps < 4000; ++e.steps) {
        x = n;
        bool ok = false;
        for (int it = 0; it < 30 && !ok; ++it) {
            parcelRatesCGS(x.data(), T, photo_rate.data(), f.data());
            for (int s = 0; s < ns; ++s) r[s] = -(x[s] - n[s] - dt * f[s]);
            for (int j = 0; j < ns; ++j) {
                xp = x;
                const Real h = 1.0e-7 * ((x[j] > floor) ? x[j] : floor);
                xp[j] += h;
                parcelRatesCGS(xp.data(), T, photo_rate.data(), fp.data());
                for (int i = 0; i < ns; ++i) J[i * ns + j] = ((i == j) ? 1.0 : 0.0) - dt * (fp[i] - f[i]) / h;
            }
            if (!solve(J, r)) break;
            Real dmax = 0.0;
            for (int s = 0; s < ns; ++s) {
                x[s] += r[s];
                if (x[s] < 0.0) x[s] = 0.0;
                dmax = std::max(dmax, std::fabs(r[s]) / (x[s] + floor));
            }
            ok = (dmax < 1.0e-10);
        }
        if (!ok) {
            dt *= 0.125;
            if (dt < 1.0e-12) break;
            continue;
        }
        if (single) {
            std::map<std::string, Real> now;
            for (int s = 0; s < ns; ++s) now[el[s]] += x[s];
            for (int s = 0; s < ns; ++s) if (now[el[s]] > 0.0) x[s] *= total[el[s]] / now[el[s]];
        }
        Real change = 0.0;
        for (int s = 0; s < ns; ++s) { change = std::max(change, std::fabs(x[s] - n[s]) / (x[s] + floor)); n[s] = x[s]; }
        if (dt >= 1.0e13 && change < 1.0e-8) { e.converged = true; break; }
        dt = std::min(2.0 * dt, Real(1.0e14));
    }
    parcelRatesCGS(n.data(), T, photo_rate.data(), f.data());
    e.n = n;
    e.n_e = 0.0;
    for (int s = 0; s < ns; ++s) {
        e.n_e += m_data.species[s].Z * n[s];
        e.max_rel_rate = std::max(e.max_rel_rate, std::fabs(f[s]) / (n[s] + floor));
    }
    return e;
}

// ========================================================================================================= photoionization
void ChemistryModel::setupPhotoionization(PhotoChemistry& chem) const {
    served(Hook::SetupPhotoionization);
    const int nb = static_cast<int>(m_data.bins.size());
    std::vector<Real> E(nb), F(nb);
    for (int b = 0; b < nb; ++b) {
        E[b] = m_units.energyEV(m_data.bins[b].E_eV);
        F[b] = m_units.photonFlux(m_data.bins[b].flux / (m_data.bins[b].E_eV * Const::eV));
    }
    chem.setSpectrum(E, F);
    for (const auto& a : m_data.absorbers) {
        std::vector<Real> s(nb);
        for (int b = 0; b < nb; ++b) s[b] = m_units.crossSection(a.sigma[b]);
        chem.addChannel(m_data.species[a.parent].name, m_data.species[a.child].name, m_units.energyEV(a.threshold_eV), s);
    }
    if (has("PHOTOELECTRONS")) chem.setEnforceEnergyBudget(m_data.photoelectrons.energy_budget);
}

void ChemistryModel::photoelectronOutcome(const PhotoQuery& q, const PhotoCellState& cell, PhotoOutcome& out) const {
    served(Hook::PhotoelectronOutcome);
    const PhotoelectronData& p = m_data.photoelectrons;
    out.eta = 1.0;
    if (!p.table) return;
    // a bin whose coefficients are all zero has exactly eta = 1 (exp 0, inside the clamp) and Phi = 0: no logarithm needed
    const bool eta_bin = !p.eta.empty() && m_pe_eta_nonzero[q.bin];
    const bool phi_bin = !p.phi.empty() && m_pe_phi_nonzero[q.bin];
    if (!eta_bin && !phi_bin) return;
    Real xe = cell.x_e;
    xe = std::clamp(xe, static_cast<Real>(p.xe_min), static_cast<Real>(p.xe_max));
    if (xe >= p.fully_ionized) return;   // eta = 1, no secondary ionizations
    const Real L = std::log10(xe), L2 = L * L, L3 = L2 * L, L4 = L2 * L2;
    if (eta_bin) {
        const auto& a = p.eta[q.bin];
        const Real poly = a[3] * L4 + a[2] * L3 + a[1] * L2 + a[0] * L;
        out.eta = std::clamp(std::exp(poly), static_cast<Real>(p.eta_min), static_cast<Real>(p.eta_max));
    }
    if (phi_bin) {
        const auto& b = p.phi[q.bin];
        const Real phi = b[3] * L4 + b[2] * L3 + b[1] * L2 + b[0] * L;
        out.yield[q.channel] = std::max(static_cast<Real>(0.0), phi);
    }
}

// ================================================================================================================= cooling
Real ChemistryModel::coolingRate(const Real* species_rho, const Real* species_T, Real T_mix, Real T_e) const {
    served(Hook::RadiativeCooling);
    const int ns = static_cast<int>(m_data.species.size());
    const Real n0 = m_units.n0();
    Real n[kMaxSpecies];
    Real ne = 0.0;
    for (int s = 0; s < ns; ++s) {
        const Real m = m_data.species[s].mass_u * Const::m_u / m_units.massUnit();
        n[s] = std::max(species_rho[s], Real(0.0)) / m * n0;
        ne += m_data.species[s].Z * n[s];
    }
    Real C = 0.0;
    for (size_t i = 0; i < m_cool.size(); ++i) {
        const CoolingTermData& c = m_data.cooling[i];
        Real T;
        if (c.temp == TempMode::Mix) T = T_mix * m_units.T0();
        else if (c.temp == TempMode::Species) T = std::max(species_T[c.temp_species], Real(0.0)) * m_units.T0();
        else T = ((m_electron_model != 0) ? T_e : T_mix) * m_units.T0();
        if (!(T > 0.0)) continue;
        Real v = evalChain(m_cool[i], T);
        if (c.kt_factor != 0.0) {
            Real Tk = T;
            if (m_cool[i].T_max > m_cool[i].T_min) Tk = std::clamp(T, m_cool[i].T_min, m_cool[i].T_max);
            v *= c.kt_factor * Const::k_B * Tk;
        }
        for (const auto& f : c.factors) {
            Real sum = 0.0;
            for (const auto& [s, coef] : f) sum += coef * ((s < 0) ? ne : n[s]);
            v *= sum;
        }
        C += v;
    }
    return (C > 0.0) ? C * m_cool_to_code : Real(0.0);
}

// ================================================================================================ electron collisions
Real ChemistryModel::electronExchangeRate(int s, const ElectronCellState& cell) const {
    served(Hook::ElectronExchangeRate);
    if (!(cell.n_e > 0.0) || !(cell.n[s] > 0.0) || !(cell.T_e > 0.0)) return 0.0;
    const Real n_s = cell.n[s] * m_units.n0(), n_e = cell.n_e * m_units.n0();
    const Real T_e = cell.T_e * m_units.T0(), T_s = std::max(cell.T[s], Real(0.0)) * m_units.T0();
    const Real m_s = cell.m[s] * m_units.massUnit();
    Real nu = 0.0;
    if (m_ecoll_kind[s] == 1) {
        if (!(T_s > 0.0)) return 0.0;
        const Real lnL = lnLambdaElectronIon(n_e, T_e, cell.Z[s]);
        nu = nuCoulomb(Const::m_e, 1.0, T_e, m_s, cell.Z[s], n_s, T_s, lnL);
    } else if (m_ecoll_kind[s] == 2) {
        nu = evalChain(m_ecoll[s], T_e) * n_s;
    }
    return 3.0 * cell.n_e * (nu * m_units.t0()) * Const::m_e / (Const::m_e + m_s);
}

// ================================================================================================================ reports
void ChemistryModel::print() const {
    const ChemistryData& d = m_data;
    amrex::Print() << "Chemistry file " << d.path << ": " << d.title << (d.source.empty() ? "" : " (" + d.source + ")") << "\n";
    amrex::Print() << "  species:";
    for (const auto& s : d.species) amrex::Print() << " " << s.name;
    amrex::Print() << "\n";
    std::vector<bool> used(d.species.size(), false);
    for (const auto& r : d.reactions) {
        for (const auto& [s, c] : r.reactants) used[s] = true;
        for (const auto& [s, c] : r.products) used[s] = true;
    }
    for (const auto& a : d.absorbers) used[a.parent] = used[a.child] = true;
    for (size_t s = 0; s < d.species.size(); ++s) {
        if (has("REACTIONS") && !used[s]) amrex::Print() << "  note: species " << d.species[s].name << " is in no reaction and no absorber\n";
    }
    for (const auto& r : d.reactions) {
        amrex::Print() << "  reaction " << std::left << std::setw(36) << r.equation << " " << std::setw(40) << lawString(r.law)
                       << " T: " << tempName(r.temp) << "   [" << r.ref << "]\n";
    }
    if (has("SPECTRUM")) {
        amrex::Print() << "  spectrum: " << d.bins.size() << " bins";
        if (d.distance > 0.0) amrex::Print() << " at " << d.distance << " cm";
        amrex::Print() << "\n";
        for (const auto& b : d.bins) amrex::Print() << "    bin " << b.name << ": " << b.E_eV << " eV, " << b.flux << " erg cm^-2 s^-1\n";
        for (const auto& a : d.absorbers) {
            amrex::Print() << "  absorber " << d.species[a.parent].name << " -> " << d.species[a.child].name << ", threshold " << a.threshold_eV
                           << " eV, " << lawString(a.law) << "   [" << a.ref << "]\n";
        }
    }
    if (has("PHOTOELECTRONS")) {
        amrex::Print() << "  photoelectrons: " << (d.photoelectrons.table ? "table" : "none (the excess energy heats the gas)") << "   ["
                       << d.photoelectrons.ref << "]\n";
    }
    for (const auto& c : d.cooling) amrex::Print() << "  cooling " << c.name << ": " << lawString(c.law) << "   [" << c.ref << "]\n";
    if (has("COLLISIONS")) {
        amrex::Print() << "  collisions: defaults ion-ion " << (d.collisions.def_ii.name.empty() ? "NONE" : d.collisions.def_ii.name)
                       << ", ion-neutral " << (d.collisions.def_in.name.empty() ? "NONE" : d.collisions.def_in.name) << ", neutral-neutral "
                       << (d.collisions.def_nn.name.empty() ? "NONE" : d.collisions.def_nn.name) << "\n";
        for (const auto& p : d.collisions.pairs) {
            amrex::Print() << "    pair " << d.species[p.s1].name << " - " << d.species[p.s2].name << ": " << lawString(p.law) << "   [" << p.ref << "]\n";
        }
    }
    amrex::Print() << "  code units: L0 " << m_units.L0() << " cm, rho0 " << m_units.rho0() << " g cm^-3, v0 " << m_units.v0() << " cm s^-1, mass "
                   << m_units.massUnit() << " g (n0 " << m_units.n0() << " cm^-3, t0 " << m_units.t0() << " s, T0 " << m_units.T0() << " K)\n";
}

void ChemistryModel::writeTable(const std::string& path) const {
    std::ofstream o(path);
    if (!o) amrex::Abort("Tulip: tulip.chemistry_table: cannot write " + path);
    const ChemistryData& d = m_data;
    o << "# TULIP chemistry table of " << d.path << " (CGS; rate coefficients k(T) of the reactions [cm^(3(N-1)) s^-1], cooling coefficients\n"
      << "# [erg cm^3 s^-1 per product of two densities], at the temperature in the first column [K])\n# T";
    for (const auto& r : d.reactions) if (r.onspot_parent < 0 && r.temp != TempMode::None) o << " | " << r.name;
    for (const auto& c : d.cooling) o << " | cool:" << c.name;
    o << "\n" << std::setprecision(10);
    for (int i = 0; i <= 140; ++i) {
        const double T = std::pow(10.0, 1.0 + 0.05 * i);
        o << T;
        for (size_t j = 0; j < d.reactions.size(); ++j) {
            if (d.reactions[j].onspot_parent >= 0 || d.reactions[j].temp == TempMode::None) continue;
            o << " " << evalChain(m_rxn[j], T);
        }
        for (size_t j = 0; j < m_cool.size(); ++j) {
            double v = evalChain(m_cool[j], T);
            if (d.cooling[j].kt_factor != 0.0) {
                // the factor k_B T at the clamped temperature, as in the solver (coolingRate)
                const double Tk = (m_cool[j].T_max > m_cool[j].T_min) ? std::clamp(T, m_cool[j].T_min, m_cool[j].T_max) : T;
                v *= d.cooling[j].kt_factor * Const::k_B * Tk;
            }
            o << " " << v;
        }
        o << "\n";
    }
    if (has("SPECTRUM")) {
        o << "\n# cross sections [cm^2] per bin: E [eV] | flux [erg cm^-2 s^-1]";
        for (const auto& a : d.absorbers) o << " | " << d.species[a.parent].name;
        o << "\n";
        for (size_t b = 0; b < d.bins.size(); ++b) {
            o << d.bins[b].E_eV << " " << d.bins[b].flux;
            for (const auto& a : d.absorbers) o << " " << a.sigma[b];
            o << "\n";
        }
    }
    for (const auto& r : d.reactions) {
        if (r.onspot_parent >= 0) o << "# on the spot: " << r.name << ", sigma " << r.onspot_sigma << " cm^2 at the photon of " << d.reactions[r.onspot_parent].name << "\n";
        if (r.temp == TempMode::None && r.onspot_parent < 0) o << "# constant: " << r.name << " = " << evalChain(m_rxn[&r - &d.reactions[0]], 1.0) << "\n";
    }
}

} // namespace Chem
} // namespace Tulip
