/**
 * @file ChemistryFile.cpp
 * @brief Reader of the TULIP chemistry file, format 2 (see ChemistryFile.H and the user guide).
 *
 * The file is written like a run deck: blocks opened by a header [type] or [type arguments], each holding key = value lines;
 * '#' starts a comment (outside double quotes), a line ending in '\' continues on the next one. The only lines without '=' are
 * the rows of a [table] block. Structure of the reader: the file is split into blocks of entries (key, value, line) and rows; each
 * block type is then interpreted, in the order names before their users (constants, tables, species, spectrum, absorbers,
 * reactions, cooling, collisions).
 */
#include "src/Physics/Chemistry/ChemistryFile.H"
#include "src/Physics/Chemistry/VernerPhfit2.H"
#include "src/Core/ProblemParams.H"
#include "src/Physics/Radiation/PhotoChemistry.H"
#include <AMReX.H>
#include <AMReX_Parser.H>
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <set>
#include <sstream>

namespace Tulip {
namespace Chem {

int ChemistryData::speciesIndex(const std::string& name) const {
    for (size_t i = 0; i < species.size(); ++i) if (species[i].name == name) return static_cast<int>(i);
    return -1;
}

const TableData* ChemistryData::table(const std::string& name) const {
    for (const auto& t : tables) if (t.name == name) return &t;
    return nullptr;
}

namespace {

std::string upper(std::string s) {
    for (auto& c : s) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    return s;
}

std::string lower(std::string s) {
    for (auto& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

std::string trim(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

/// The block types, the internal name of the physics they belong to (ChemistryData::block_line, ChemistryModel) and their keys
struct BlockType {
    const char* internal;                    ///< key of block_line ("" : none)
    int min_args, max_args;                  ///< number of words after the type in the header
    std::set<std::string> keys;              ///< allowed keys (lower case); empty: any (constants)
};

const std::map<std::string, BlockType>& blockTypes() {
    static const std::map<std::string, BlockType> t = {
        {"network", {"NETWORK", 0, 0, {"format", "title", "source"}}},
        {"constants", {"CONSTANTS", 0, 0, {}}},
        {"species", {"SPECIES", 1, 1, {"mass", "charge", "gamma", "element", "level", "polarizability", "thermal", "trace", "ref"}}},
        {"reaction", {"REACTIONS", 0, 1, {"equation", "rate", "times", "clamp_t", "temperature", "heat", "heat_to", "electron_energy",
                                                  "photon_energy", "inherit", "centre_of_mass", "upsilon", "ref"}}},
        {"table", {"", 1, 1, {"columns", "ref"}}},
        {"spectrum", {"SPECTRUM", 0, 0, {"distance", "table", "energy", "flux", "flux_at", "ref"}}},
        {"bin", {"SPECTRUM", 1, 1, {"energy", "luminosity", "flux", "ref"}}},
        {"photoionization", {"PHOTOIONIZATION", 1, 1, {"product", "cross_section", "threshold", "ref"}}},
        {"photoelectrons", {"PHOTOELECTRONS", 0, 0, {"model", "heating", "heating_clamp", "secondary", "xe_range", "fully_ionized",
                                                             "energy_budget", "ref"}}},
        {"cooling", {"COOLING", 1, 1, {"rate", "times", "densities", "times_kt", "clamp_t", "temperature", "ref"}}},
        {"collisions", {"COLLISIONS", 0, 0, {"ion_ion", "ion_neutral", "neutral_neutral", "ion_ion_scale", "ion_neutral_scale",
                                                     "neutral_neutral_scale", "ion_ion_t_max", "ion_neutral_t_max", "neutral_neutral_t_max",
                                                     "t_min", "ref"}}},
        {"collision", {"COLLISIONS", 2, 2, {"rate", "scale", "t_max", "ref"}}},
        {"electron_collisions", {"ELECTRON_COLLISIONS", 0, 0, {"ion", "ref"}}},
        {"electron_collision", {"ELECTRON_COLLISIONS", 1, 1, {"rate", "ref"}}}};
    return t;
}

/// Keys that may be given more than once in a block
const std::set<std::string> kRepeatable = {"times"};

/// Number of parameters of the rate laws (reactions, cooling terms, electron collisions); -1: a name or an expression follows
const std::map<std::string, std::pair<Law, int>> kLawTable = {
    {"CONST", {Law::Const, 1}},       {"POWER", {Law::Power, 3}},          {"KOOIJ", {Law::Kooij, 4}},
    {"HUI_GNEDIN", {Law::HuiGnedin, 6}}, {"EXCITATION", {Law::Excitation, 4}}, {"DIELECTRONIC", {Law::Dielectronic, 5}},
    {"KOOIJ_CEN", {Law::KooijCen, 4}}, {"PARSER", {Law::Parser, -1}},     {"ONSPOT", {Law::OnSpot, -1}},
    {"RR_BADNELL", {Law::RrBadnell, 6}}, {"DR_BADNELL", {Law::DrBadnell, -2}}, {"VORONOV", {Law::Voronov, 5}},
    {"KINGDON_FERLAND", {Law::KingdonFerland, 7}}};
/// The names of the rate laws, for messages
const char* kLawNames = "CONST, POWER, KOOIJ, HUI_GNEDIN, EXCITATION, DIELECTRONIC, KOOIJ_CEN, RR_BADNELL, DR_BADNELL, VORONOV, "
                        "KINGDON_FERLAND, PARSER, ONSPOT";

} // namespace

/// Predefined constants (CGS; src/Core/Units.H)
const std::map<std::string, double>& predefinedConstants() {
    static const std::map<std::string, double> c = {
        {"pi", 3.14159265358979323846},          {"k_B", PhysicalConstants::k_B_cgs},  {"eV", PhysicalConstants::eV_to_erg},
        {"m_u", PhysicalConstants::m_u_cgs},     {"m_p", PhysicalConstants::m_p_cgs},  {"m_e", PhysicalConstants::m_e_cgs},
        {"q_e", PhysicalConstants::q_e_cgs},     {"c", PhysicalConstants::c_cgs},      {"h", PhysicalConstants::h_cgs},
        {"a0", PhysicalConstants::a0_cgs},       {"alpha", PhysicalConstants::alpha_fs}, {"Ry", PhysicalConstants::Ry_eV},
        {"au", PhysicalConstants::au_cm},        {"atm", PhysicalConstants::atm_cgs},  {"R_sun", PhysicalConstants::R_sun_cm},
        {"R_jup", PhysicalConstants::R_jup_cm}};
    return c;
}

namespace {
const std::map<std::string, double>& predefined() { return predefinedConstants(); }

const std::set<std::string> kParserFunctions = {"sqrt", "exp", "log", "log10", "pow", "sin", "cos", "tan", "asin", "acos", "atan",
                                                "atan2", "sinh", "cosh", "tanh", "abs", "fabs", "min", "max", "floor", "ceil", "if",
                                                "and", "or", "erf", "heaviside", "jn", "comp_ellint_1", "comp_ellint_2", "fmod"};

struct Entry {
    std::string key;                         ///< lower case (constants: as written, in `name`)
    std::string name;                        ///< the key as written
    std::string value;
    int line{0};
};

struct Block {
    std::string type;                        ///< lower case
    std::vector<std::string> args;           ///< the words of the header after the type
    int line{0};
    std::vector<Entry> entries;
    std::vector<std::pair<std::string, int>> rows;   ///< [table]: the lines without '='

    bool has(const std::string& k) const {
        for (const auto& e : entries) if (e.key == k) return true;
        return false;
    }
    const Entry* entry(const std::string& k) const {
        for (const auto& e : entries) if (e.key == k) return &e;
        return nullptr;
    }
    std::string get(const std::string& k) const {
        const Entry* e = entry(k);
        return e ? e->value : std::string();
    }
    int lineOf(const std::string& k) const {
        const Entry* e = entry(k);
        return e ? e->line : line;
    }
    std::vector<const Entry*> all(const std::string& k) const {
        std::vector<const Entry*> v;
        for (const auto& e : entries) if (e.key == k) v.push_back(&e);
        return v;
    }
    std::string title() const {
        std::string s = "[" + type;
        for (const auto& a : args) s += " " + a;
        return s + "]";
    }
};

class Reader {
public:
    Reader(const std::string& path, const ProblemParams& params) : m_path(path), m_params(params) {}

    [[noreturn]] void fail(int line, const std::string& msg) const {
        amrex::Abort("chemistry file " + m_path + (line > 0 ? ", line " + std::to_string(line) : std::string()) + ": " + msg);
        std::abort();   // not reached (amrex::Abort does not return)
    }

    // ------------------------------------------------------------------------------------------------------------- lexing
    /// Logical lines: comments removed, continuations joined; (text, number of the first physical line)
    std::vector<std::pair<std::string, int>> logicalLines() {
        std::ifstream in(m_path);
        if (!in) fail(0, "cannot open the file (tulip.chemistry_file is read relative to the directory where the run starts)");
        std::vector<std::pair<std::string, int>> out;
        std::string line, acc;
        int n = 0, start = 0;
        while (std::getline(in, line)) {
            ++n;
            // a '#' starts a comment unless it is inside double quotes
            std::string s;
            bool quote = false;
            for (char ch : line) {
                if (ch == '"') quote = !quote;
                if (!quote && ch == '#') break;
                s += ch;
            }
            s = trim(s);
            if (acc.empty()) start = n;
            if (!s.empty() && s.back() == '\\') {
                acc += s.substr(0, s.size() - 1) + " ";
                continue;
            }
            acc += s;
            if (!trim(acc).empty()) out.emplace_back(trim(acc), start);
            acc.clear();
        }
        if (!trim(acc).empty()) out.emplace_back(trim(acc), start);
        return out;
    }

    /// Items of a value: split at white space and at commas outside parentheses and double quotes
    static std::vector<std::string> items(const std::string& text) {
        std::vector<std::string> w;
        std::string cur;
        int depth = 0;
        bool quote = false;
        auto flush = [&]() { if (!cur.empty()) w.push_back(cur); cur.clear(); };
        for (char ch : text) {
            if (ch == '"') quote = !quote;
            if (!quote) {
                if (ch == '(') ++depth;
                if (ch == ')') --depth;
                if (depth == 0 && (ch == ',' || std::isspace(static_cast<unsigned char>(ch)))) { flush(); continue; }
            }
            cur += ch;
        }
        flush();
        return w;
    }

    /// Is the text before '=' a key (an identifier)?
    static bool isKey(const std::string& k) {
        if (k.empty() || !(std::isalpha(static_cast<unsigned char>(k[0])) || k[0] == '_')) return false;
        for (char ch : k) if (!(std::isalnum(static_cast<unsigned char>(ch)) || ch == '_')) return false;
        return true;
    }

    std::vector<Block> blocks() {
        std::vector<Block> out;
        for (const auto& [text, line] : logicalLines()) {
            if (text.front() == '[') {
                if (text.back() != ']') fail(line, "a block header is [type] or [type name] on a line of its own");
                std::vector<std::string> w = items(text.substr(1, text.size() - 2));
                if (w.empty()) fail(line, "empty block header []");
                Block b;
                b.type = lower(w[0]);
                b.args.assign(w.begin() + 1, w.end());
                b.line = line;
                auto it = blockTypes().find(b.type);
                if (it == blockTypes().end()) {
                    std::string known;
                    for (const auto& [k, v] : blockTypes()) known += (known.empty() ? "" : ", ") + k;
                    fail(line, "unknown block [" + w[0] + "] (blocks: " + known + ")");
                }
                const BlockType& bt = it->second;
                const int na = static_cast<int>(b.args.size());
                if (na < bt.min_args || na > bt.max_args) {
                    if (bt.max_args == 0) fail(line, "[" + b.type + "] takes no name");
                    if (b.type == "collision") fail(line, "[collision s1 s2]: the two species of the pair");
                    fail(line, "[" + b.type + " name]: the block needs " + (bt.max_args == 1 && bt.min_args == 0 ? "at most " : "") + "one name");
                }
                out.push_back(b);
                continue;
            }
            if (out.empty()) fail(line, "'" + text + "' before the first block header ([network], [constants], [species name], ...)");
            Block& cur = out.back();
            const size_t eq = text.find('=');
            const std::string k = eq == std::string::npos ? std::string() : trim(text.substr(0, eq));
            if (eq == std::string::npos || !isKey(k)) {
                if (cur.type != "table") fail(line, "a line of " + cur.title() + " is key = value");
                cur.rows.emplace_back(text, line);
                continue;
            }
            Entry e{lower(k), k, trim(text.substr(eq + 1)), line};
            if (e.value.empty()) fail(line, "the key '" + k + "' has no value");
            const BlockType& bt = blockTypes().at(cur.type);
            if (cur.type == "constants") {
                if (e.key != "ref") e.key = k;   // constant names keep their case
            } else if (!bt.keys.count(e.key)) {
                std::string known;
                for (const auto& kk : bt.keys) known += (known.empty() ? "" : ", ") + kk;
                fail(line, "unknown key '" + k + "' in " + cur.title() + " (keys: " + known + ")");
            }
            if (cur.has(e.key) && !kRepeatable.count(e.key)) fail(line, "the key '" + k + "' is given twice in " + cur.title());
            if (cur.type == "table" && !cur.rows.empty()) fail(line, "in a [table], the keys come before the rows");
            cur.entries.push_back(e);
        }
        return out;
    }

    // ---------------------------------------------------------------------------------------------------------- values
    /// The expression with problem.<key> replaced by the deck values; stops on an unknown name (`vars`: the variables allowed)
    std::string prepare(std::string expr, int line, const std::map<std::string, double>* extra = nullptr,
                        const std::set<std::string>& vars = {}) const {
        expr = trim(expr);
        if (expr.empty()) fail(line, "empty value");
        // problem.<key>: the value of the deck key
        for (size_t pos = expr.find("problem."); pos != std::string::npos; pos = expr.find("problem.", pos)) {
            size_t e = pos + 8;
            while (e < expr.size() && (std::isalnum(static_cast<unsigned char>(expr[e])) || expr[e] == '_')) ++e;
            const std::string key = expr.substr(pos + 8, e - pos - 8);
            if (!m_params.has(key.c_str())) fail(line, "problem." + key + " is not a key of the [problem] section of the deck");
            std::ostringstream v;
            v.precision(17);
            v << "(" << m_params.get(key.c_str()) << ")";
            expr.replace(pos, e - pos, v.str());
            pos += v.str().size();
        }
        // every identifier must be known
        for (size_t i = 0; i < expr.size();) {
            if (std::isalpha(static_cast<unsigned char>(expr[i])) || expr[i] == '_') {
                // skip the exponent of a number (1e-3)
                if ((expr[i] == 'e' || expr[i] == 'E') && i > 0 && (std::isdigit(static_cast<unsigned char>(expr[i - 1])) || expr[i - 1] == '.')) {
                    ++i;
                    continue;
                }
                size_t j = i;
                while (j < expr.size() && (std::isalnum(static_cast<unsigned char>(expr[j])) || expr[j] == '_')) ++j;
                const std::string id = expr.substr(i, j - i);
                if (!kParserFunctions.count(id) && !m_constants.count(id) && !predefined().count(id) && !(extra && extra->count(id)) && !vars.count(id)) {
                    fail(line, "unknown name '" + id + "' in the expression '" + expr + "'");
                }
                i = j;
            } else {
                ++i;
            }
        }
        return expr;
    }

    /// Evaluates an expression of the constants of the file, the predefined constants, `extra` and problem.<key>
    double eval(std::string expr, int line, const std::map<std::string, double>* extra = nullptr) const {
        expr = prepare(expr, line, extra);
        amrex::Parser p(expr);
        for (const auto& [k, v] : predefined()) p.setConstant(k, v);
        for (const auto& [k, v] : m_constants) p.setConstant(k, v);
        if (extra) for (const auto& [k, v] : *extra) p.setConstant(k, v);
        const double v = p.compileHost<0>()();
        if (!std::isfinite(v)) fail(line, "the expression '" + expr + "' is not a finite number");
        return v;
    }

    double evalKey(const Block& b, const std::string& k) const { return eval(b.get(k), b.lineOf(k)); }

    std::vector<double> evalList(const std::string& data, int line) const {
        std::vector<double> v;
        for (const auto& w : items(data)) v.push_back(eval(w, line));
        return v;
    }

    /// The value of a required key
    const std::string& need(const Block& b, const std::string& k, const std::string& hint = std::string()) const {
        const Entry* e = b.entry(k);
        if (!e) fail(b.line, b.title() + " needs " + k + " = " + (hint.empty() ? "..." : hint));
        return e->value;
    }

    std::string ref(const Block& b) const {
        if (!b.has("ref")) fail(b.line, b.title() + " has no reference: add ref = ... (or ref = NUMERICAL: reason, for a numerical choice)");
        return b.get("ref");
    }

    static bool numerical(const std::string& refs) { return upper(refs).find("NUMERICAL") != std::string::npos; }

    bool onOff(const Block& b, const std::string& k) const {
        const std::string v = lower(b.get(k));
        if (v == "on" || v == "yes" || v == "true" || v == "1") return true;
        if (v == "off" || v == "no" || v == "false" || v == "0") return false;
        fail(b.lineOf(k), k + " = on or off");
    }

    void clamp(const Block& b, const std::string& refs, double& lo, double& hi) const {
        if (!b.has("clamp_t")) return;
        const int line = b.lineOf("clamp_t");
        const auto v = evalList(b.get("clamp_t"), line);
        if (v.size() != 2 || !(v[1] > v[0]) || !(v[0] > 0.0)) fail(line, "clamp_T = Tmin Tmax needs 0 < Tmin < Tmax");
        if (!numerical(refs)) fail(line, "clamp_T is a numerical choice: the reference must say so (ref = ...; NUMERICAL: ...)");
        lo = v[0];
        hi = v[1];
    }

    int speciesOf(const std::string& name, int line) const {
        const int i = m_data.speciesIndex(name);
        if (i < 0) {
            std::string known;
            for (const auto& s : m_data.species) known += " " + s.name;
            fail(line, "unknown species '" + name + "' (species of the file:" + known + ")");
        }
        return i;
    }

    /// The temperature of a reaction or a cooling term: te, pair, mix, none, species <name>
    void temperature(const Block& b, TempMode& mode, int& sp, bool cooling) const {
        const int line = b.lineOf("temperature");
        const auto w = items(b.get("temperature"));
        const std::string T = w.empty() ? "" : lower(w[0]);
        if (T == "te" && w.size() == 1) mode = TempMode::Te;
        else if (T == "mix" && w.size() == 1) mode = TempMode::Mix;
        else if (T == "species" && w.size() == 2) { mode = TempMode::Species; sp = speciesOf(w[1], line); }
        else if (!cooling && T == "pair" && w.size() == 1) mode = TempMode::Pair;
        else if (!cooling && T == "none" && w.size() == 1) mode = TempMode::None;
        else fail(line, cooling ? "temperature of a cooling term: te, mix or species <name>" : "temperature = te, pair, mix, species <name> or none");
    }

    /// A law given as a value: NAME p1 p2 ... (rate laws of kLawTable; PARSER and ONSPOT take the rest of the value)
    LawText rateLaw(const std::string& value, int line, const std::string& what) const {
        const std::string v = trim(value);
        const size_t sp = v.find_first_of(" \t");
        LawText L;
        L.name = upper(v.substr(0, sp));
        const std::string rest = sp == std::string::npos ? std::string() : trim(v.substr(sp));
        auto it = kLawTable.find(L.name);
        if (it == kLawTable.end()) fail(line, what + ": unknown rate law '" + v.substr(0, sp) + "' (" + kLawNames + ")");
        const int np = it->second.second;
        if (np == -2) {   // DR_BADNELL: pairs c_i E_i
            const auto w = items(rest);
            if (w.empty() || w.size() % 2 != 0 || w.size() > static_cast<size_t>(kLawMaxParams)) {
                fail(line, what + ": " + L.name + " takes pairs c_i E_i, 1 to " + std::to_string(kDrBadnellMaxTerms) + " of them (" +
                               std::to_string(w.size()) + " numbers given)");
            }
            for (const auto& x : w) L.p.push_back(eval(x, line));
            for (size_t i = 1; i < L.p.size(); i += 2) if (L.p[i] < 0.0) fail(line, what + ": " + L.name + ": the energies E_i must be >= 0");
            return L;
        }
        if (np < 0) {
            if (rest.empty()) fail(line, what + ": " + L.name + " takes one argument");
            L.expr = rest;
            if (L.name == "PARSER") {
                if (L.expr.size() >= 2 && L.expr.front() == '"' && L.expr.back() == '"') L.expr = L.expr.substr(1, L.expr.size() - 2);
                L.expr = prepare(L.expr, line, nullptr, {"T"});
            } else if (items(rest).size() != 1) {
                fail(line, what + ": ONSPOT takes the name of one reaction");
            }
            return L;
        }
        const auto w = items(rest);
        if (w.size() != static_cast<size_t>(np)) {
            fail(line, what + ": " + L.name + " takes " + std::to_string(np) + " parameters, " + std::to_string(w.size()) + " given");
        }
        for (const auto& x : w) L.p.push_back(eval(x, line));
        if (L.name == "RR_BADNELL" && !(L.p[2] > 0.0 && L.p[3] > 0.0)) fail(line, what + ": RR_BADNELL needs T0 > 0 and T1 > 0");
        if (L.name == "VORONOV" && !(L.p[0] > 0.0 && L.p[3] >= 0.0)) fail(line, what + ": VORONOV needs dE > 0 and X >= 0");
        if (L.name == "KINGDON_FERLAND" && !(L.p[4] > 0.0 && L.p[5] > L.p[4])) fail(line, what + ": KINGDON_FERLAND needs 0 < T1 < T2");
        return L;
    }

    // ---------------------------------------------------------------------------------------------------------- blocks
    void network(const Block& b) {
        if (!b.has("format")) fail(b.line, "[network] must state format = 2");
        const std::string f = b.get("format");
        m_data.format = static_cast<int>(eval(f, b.lineOf("format")));
        if (m_data.format != 2) {
            fail(b.lineOf("format"), "this TULIP reads chemistry files of format 2 (the file says " + f + "; format 1, the KEYWORD ... END "
                                     "layout, is no longer read: rewrite the file with [block] headers and key = value lines, user guide, "
                                     "chapter \"The TULIP Chemistry File\")");
        }
        m_data.title = b.get("title");
        m_data.source = b.get("source");
    }

    void constants(const Block& b) {
        const std::string r = ref(b);
        (void)r;
        for (const auto& e : b.entries) {
            if (e.key == "ref") continue;
            const std::string& name = e.name;
            if (!isKey(name)) fail(e.line, "bad constant name '" + name + "'");
            if (m_constants.count(name) || predefined().count(name) || kParserFunctions.count(name)) fail(e.line, "the name '" + name + "' is already defined");
            m_constants[name] = eval(e.value, e.line);
        }
        if (b.entries.size() < 2) fail(b.line, "[constants] defines no constant");
        m_data.constants = m_constants;
    }

    void species(const Block& b) {
        SpeciesData s;
        s.name = b.args[0];
        s.line = b.line;
        if (m_data.speciesIndex(s.name) >= 0) fail(b.line, "species '" + s.name + "' defined twice");
        if (s.name == "e-" || s.name == "e" || s.name == "hv" || s.name == "photon") fail(b.line, "'" + s.name + "' is reserved (electrons and photons are not species)");
        need(b, "mass", "<mass in u>");
        need(b, "charge", "<charge state>");
        need(b, "gamma", "<adiabatic index>");
        const std::string el = need(b, "element", "<element> (e.g. H, or H:2 O:1)");
        s.mass_u = evalKey(b, "mass");
        s.Z = evalKey(b, "charge");
        s.gamma = evalKey(b, "gamma");
        if (!(s.mass_u > 0.0)) fail(b.lineOf("mass"), "the mass must be > 0");
        if (s.Z < 0.0) fail(b.lineOf("charge"), "the charge state must be >= 0 (electrons are not species)");
        if (!(s.gamma > 1.0)) fail(b.lineOf("gamma"), "gamma must be > 1");
        for (const auto& item : items(el)) {
            const size_t c = item.find(':');
            const std::string e = trim(c == std::string::npos ? item : item.substr(0, c));
            const int n = (c == std::string::npos) ? 1 : std::atoi(item.substr(c + 1).c_str());
            if (e.empty() || n < 1) fail(b.lineOf("element"), "bad element composition '" + el + "' (e.g. H, or H:2 O:1)");
            s.elements[e] += n;
        }
        if (b.has("level")) s.level_eV = evalKey(b, "level");
        if (b.has("polarizability")) s.alpha = evalKey(b, "polarizability");
        if (b.has("thermal")) s.thermal = evalKey(b, "thermal");
        if (b.has("trace")) s.trace = trim(need(b, "trace", "<name of the parent fluid>"));
        s.ref = ref(b);
        m_data.species.push_back(s);
        if (static_cast<int>(m_data.species.size()) > kMaxSpecies) {
            fail(b.line, std::to_string(m_data.species.size()) + " species, more than the compile-time limit " + std::to_string(kMaxSpecies) +
                         ": set MAX_SPECIES = " + std::to_string(m_data.species.size()) + " (or more) in the GNUmakefile of the problem and rebuild");
        }
    }

    /// One side of an equation
    void side(const std::string& text, int line, std::vector<std::pair<int, int>>& list, int& electrons) const {
        std::string t = " " + trim(text) + " ";
        std::vector<std::string> terms;
        size_t start = 1;
        for (size_t i = 1; i + 2 < t.size(); ++i) {
            if (t.compare(i, 3, " + ") == 0) { terms.push_back(trim(t.substr(start, i - start))); start = i + 3; i += 2; }
        }
        terms.push_back(trim(t.substr(start)));
        for (std::string term : terms) {
            if (term.empty()) fail(line, "empty term in the equation");
            int coef = 1;
            const size_t sp = term.find(' ');
            if (sp != std::string::npos) {
                const std::string c = term.substr(0, sp);
                if (c.find_first_not_of("0123456789") != std::string::npos) fail(line, "cannot read the term '" + term + "' (a coefficient is an integer followed by a space)");
                coef = std::atoi(c.c_str());
                term = trim(term.substr(sp + 1));
            }
            if (term == "e-" || term == "e") { electrons += coef; continue; }
            if (term == "hv" || term == "photon") continue;
            const int s = speciesOf(term, line);
            auto it = std::find_if(list.begin(), list.end(), [&](const std::pair<int, int>& p) { return p.first == s; });
            if (it != list.end()) it->second += coef; else list.emplace_back(s, coef);
        }
    }

    void reaction(const Block& b) {
        ReactionData x;
        x.line = b.line;
        const std::string eqn = need(b, "equation", "A + B => C + D");
        const int eline = b.lineOf("equation");
        const size_t arrow = eqn.find("=>");
        if (arrow == std::string::npos) fail(eline, "a reaction needs '=>'");
        if (eqn.find("=>", arrow + 2) != std::string::npos) fail(eline, "two '=>' in one reaction");
        if (eqn.find("<=>") != std::string::npos || eqn.find("->") != std::string::npos ||
            eqn.substr(0, arrow).find('=') != std::string::npos || eqn.substr(arrow + 2).find('=') != std::string::npos) {
            fail(eline, "reactions are written with '=>' (irreversible; a reverse process is a reaction of its own)");
        }
        const std::string lhs = trim(eqn.substr(0, arrow)), rhs = trim(eqn.substr(arrow + 2));
        side(lhs, eline, x.reactants, x.electrons_in);
        side(rhs, eline, x.products, x.electrons_out);
        x.equation = lhs + " -> " + rhs;
        if (x.reactants.empty()) fail(eline, "a reaction needs at least one heavy reactant");
        // elements and charge
        std::map<std::string, int> el;
        double charge = -x.electrons_in + x.electrons_out;
        for (const auto& [s, c] : x.reactants) { for (const auto& [e, n] : m_data.species[s].elements) el[e] += c * n; charge += c * m_data.species[s].Z; }
        for (const auto& [s, c] : x.products) { for (const auto& [e, n] : m_data.species[s].elements) el[e] -= c * n; charge -= c * m_data.species[s].Z; }
        for (const auto& [e, n] : el) if (n != 0) fail(eline, "the reaction does not conserve the element " + e);
        if (std::fabs(charge) > 1.0e-12) fail(eline, "the reaction does not conserve the charge (write the electrons e- explicitly)");
        need(b, "rate", "<law> <parameters>");
        x.law = rateLaw(b.get("rate"), b.lineOf("rate"), "reaction");
        x.ref = ref(b);
        x.name = b.args.empty() ? x.equation : b.args[0];
        if (m_reaction_names.count(x.name)) fail(b.line, "two reactions named '" + x.name + "'");
        m_reaction_names[x.name] = static_cast<int>(m_data.reactions.size());
        for (const Entry* t : b.all("times")) x.times.push_back(rateLaw(t->value, t->line, "times"));
        if (x.times.size() > static_cast<size_t>(kLawMaxTimes)) fail(b.line, "at most " + std::to_string(kLawMaxTimes) + " times factors");
        clamp(b, x.ref, x.clamp_min, x.clamp_max);
        if (x.law.name == "EXCITATION") {
            if (!b.has("upsilon")) fail(b.line, "EXCITATION needs upsilon = BIEXP p q r s   or   upsilon = CONST u");
            const int line = b.lineOf("upsilon");
            const auto u = items(b.get("upsilon"));
            const std::string U = u.empty() ? "" : upper(u[0]);
            if (U == "BIEXP" && u.size() == 5) { x.upsilon[0] = 1.0; for (int i = 0; i < 4; ++i) x.upsilon[i + 1] = eval(u[i + 1], line); }
            else if (U == "CONST" && u.size() == 2) { x.upsilon[0] = 0.0; x.upsilon[1] = eval(u[1], line); }
            else fail(line, "upsilon = BIEXP p q r s   or   upsilon = CONST u");
        } else if (b.has("upsilon")) {
            fail(b.lineOf("upsilon"), "upsilon belongs to the EXCITATION law");
        }
        // temperature
        const bool onspot = (x.law.name == "ONSPOT");
        if (b.has("temperature")) {
            temperature(b, x.temp, x.temp_species, false);
        } else if (onspot) {
            x.temp = TempMode::None;
        } else if (x.electrons_in == 0) {
            fail(b.line, "temperature is required for a reaction without an electron among its reactants (te, pair, mix, species <name>, none)");
        }
        if (x.temp == TempMode::Pair) {
            int heavy = 0;
            for (const auto& [s, c] : x.reactants) heavy += c;
            if (heavy != 2 || x.reactants.size() != 2) fail(b.lineOf("temperature"), "temperature = pair needs exactly two heavy reactants of two species");
        }
        if (b.has("heat")) x.heat_eV = evalKey(b, "heat");
        if (b.has("heat_to")) {
            if (!b.has("heat")) fail(b.lineOf("heat_to"), "heat_to belongs to heat");
            for (const auto& w : items(b.get("heat_to"))) x.heat_to.push_back(speciesOf(w, b.lineOf("heat_to")));
        }
        if (b.has("electron_energy")) { x.has_eenergy = true; x.eenergy_eV = evalKey(b, "electron_energy"); }
        if (b.has("photon_energy")) { x.has_photon = true; x.photon_eV = evalKey(b, "photon_energy"); }
        for (const auto& w : items(b.get("inherit"))) {
            const int line = b.lineOf("inherit");
            const size_t eq = w.find('=');
            if (eq == std::string::npos) fail(line, "inherit = A=B ...: reactant A, product B");
            x.inherit.emplace_back(w.substr(0, eq), w.substr(eq + 1));
            speciesOf(x.inherit.back().first, line);
            speciesOf(x.inherit.back().second, line);
        }
        x.centre_of_mass = b.has("centre_of_mass") && onOff(b, "centre_of_mass");
        if (x.reactants.size() >= 2 && x.products.size() >= 2 && x.inherit.empty() && !x.centre_of_mass) {
            fail(b.line, "two or more reactant species meet two or more product species: state how the products share momentum and "
                         "energy, inherit = reactant=product ...   or   centre_of_mass = on");
        }
        m_onspot_parent.push_back(onspot ? x.law.expr : std::string());
        m_data.reactions.push_back(x);
    }

    void onspotParents() {
        for (size_t i = 0; i < m_data.reactions.size(); ++i) {
            if (m_onspot_parent[i].empty()) continue;
            ReactionData& x = m_data.reactions[i];
            auto it = m_reaction_names.find(m_onspot_parent[i]);
            if (it == m_reaction_names.end()) fail(x.line, "ONSPOT: no reaction named '" + m_onspot_parent[i] + "'");
            if (!m_data.reactions[it->second].has_photon) fail(x.line, "ONSPOT: the parent reaction '" + m_onspot_parent[i] + "' has no photon_energy");
            if (m_data.reactions[it->second].law.name == "ONSPOT") fail(x.line, "ONSPOT: the parent must not be ONSPOT itself");
            if (x.reactants.size() != 1) fail(x.line, "ONSPOT: one absorbing species as reactant");
            x.onspot_parent = it->second;
            // the cross section of the absorbing species at the energy of the photon (its [photoionization] block)
            const int s = x.reactants[0].first;
            const AbsorberData* a = nullptr;
            for (const auto& ab : m_data.absorbers) if (ab.parent == s) { a = &ab; break; }
            if (a == nullptr) fail(x.line, "ONSPOT: the absorbing species " + m_data.species[s].name + " has no [photoionization " + m_data.species[s].name + "] block (its cross section)");
            const double E = m_data.reactions[it->second].photon_eV;
            x.onspot_sigma = (E >= a->threshold_eV) ? sigmaOf(*a, E, -1, x.line) : 0.0;
            if (!x.has_eenergy) { x.has_eenergy = true; x.eenergy_eV = E - a->threshold_eV; }
        }
    }

    void tableBlock(const Block& b) {
        TableData t;
        t.name = b.args[0];
        t.line = b.line;
        if (m_data.table(t.name)) fail(b.line, "table '" + t.name + "' defined twice");
        t.ref = ref(b);
        t.columns = items(need(b, "columns", "<name> <name> ..."));
        for (const auto& [text, line] : b.rows) {
            const auto w = items(text);
            if (w.size() != t.columns.size()) fail(line, "the row has " + std::to_string(w.size()) + " values, the table " + std::to_string(t.columns.size()) + " columns");
            std::vector<double> row;
            for (const auto& x : w) row.push_back(eval(x, line));
            t.rows.push_back(row);
        }
        if (t.rows.empty()) fail(b.line, "table " + t.name + " has no rows");
        m_data.tables.push_back(t);
    }

    const TableData& tableOf(const std::string& name, int line) const {
        const TableData* t = m_data.table(name);
        if (!t) fail(line, "no [table " + name + "] (tables are read before the blocks that use them, wherever they stand in the file)");
        return *t;
    }

    /// [spectrum] (distance, or a tabulated spectrum) and the [bin name] blocks
    void spectrum(const std::vector<const Block*>& spec, const std::vector<const Block*>& bins) {
        if (spec.size() > 1) fail(spec[1]->line, "one [spectrum] block per file");
        const Block* s = spec.empty() ? nullptr : spec[0];
        std::string sref;
        if (s) {
            sref = ref(*s);
            if (s->has("distance")) {
                m_data.distance = evalKey(*s, "distance");
                if (!(m_data.distance > 0.0)) fail(s->lineOf("distance"), "distance must be > 0");
            }
        }
        const bool tabulated = s && s->has("table");
        if (s && !tabulated) {
            for (const char* k : {"energy", "flux", "flux_at"}) if (s->has(k)) fail(s->lineOf(k), std::string(k) + " belongs to a tabulated spectrum (table = <name>)");
        }
        if (tabulated) {
            if (!bins.empty()) fail(bins[0]->line, "[bin] blocks and a tabulated [spectrum] (table = ...) are not mixed");
            const TableData& t = tableOf(s->get("table"), s->lineOf("table"));
            need(*s, "energy", "<expression of the columns> [eV]");
            need(*s, "flux", "<expression of the columns> [erg cm^-2 s^-1]");
            double scale = 1.0;
            if (s->has("flux_at")) {
                const double dref = evalKey(*s, "flux_at");
                if (!(m_data.distance > 0.0)) fail(s->lineOf("flux_at"), "flux_at needs distance");
                scale = (dref / m_data.distance) * (dref / m_data.distance);
            }
            for (size_t i = 0; i < t.rows.size(); ++i) {
                std::map<std::string, double> cols;
                for (size_t c = 0; c < t.columns.size(); ++c) cols[t.columns[c]] = t.rows[i][c];
                BinData d;
                d.name = t.name + "[" + std::to_string(i) + "]";
                d.E_eV = eval(s->get("energy"), s->lineOf("energy"), &cols);
                d.flux = eval(s->get("flux"), s->lineOf("flux"), &cols) * scale;
                d.ref = sref;
                d.line = s->lineOf("energy");
                m_data.bins.push_back(d);
            }
            m_bins_table = t.name;
        }
        for (const Block* bp : bins) {
            const Block& b = *bp;
            BinData d;
            d.name = b.args[0];
            d.line = b.line;
            d.E_eV = eval(need(b, "energy", "<photon energy> [eV]"), b.lineOf("energy"));
            if (b.has("luminosity") == b.has("flux")) fail(b.line, b.title() + " needs one of luminosity = L [erg s^-1] or flux = F [erg cm^-2 s^-1]");
            if (b.has("luminosity")) {
                if (!(m_data.distance > 0.0)) fail(b.lineOf("luminosity"), "a luminosity needs distance = ... in [spectrum]");
                d.flux = evalKey(b, "luminosity") / (4.0 * 3.14159265358979323846 * m_data.distance * m_data.distance);
            } else {
                d.flux = evalKey(b, "flux");
            }
            d.ref = ref(b);
            m_data.bins.push_back(d);
        }
        if (m_data.bins.empty()) fail(s ? s->line : 0, "the spectrum has no bins ([bin name] blocks or table = ... in [spectrum])");
        for (const auto& d : m_data.bins) {
            if (!(d.E_eV > 0.0)) fail(d.line, "photon energies must be > 0");
            if (d.flux < 0.0) fail(d.line, "fluxes must be >= 0");
        }
    }

    static double vernerSigma(double E, const std::vector<double>& p) {
        // Verner et al. (1996): sigma0 [(x-1)^2 + yw^2] y^(P/2-5.5) (1 + sqrt(y/ya))^(-P), x = E/E0 - y0, y = sqrt(x^2 + y1^2)
        const double Eth = p[0], E0 = p[1], s0 = p[2], ya = p[3], P = p[4], yw = p[5], y0 = p[6], y1 = p[7];
        if (E < Eth) return 0.0;
        const double x = E / E0 - y0;
        const double y = std::sqrt(x * x + y1 * y1);
        return s0 * 1.0e-18 * ((x - 1.0) * (x - 1.0) + yw * yw) * std::pow(y, 0.5 * P - 5.5) * std::pow(1.0 + std::sqrt(y / ya), -P);
    }

    /// Partial cross section [Mb] of shell `is` of the ion (nz, ne electrons) at E [eV]: D. A. Verner's subroutine phfit2
    /// (version 2, 1996; Verner et al. 1996; Verner & Yakovlev 1995), statement by statement, with its data (VernerPhfit2.H)
    static double vernerShell(int nz, int ne, int is, double E) {
        using namespace VernerPhfit2;
        if (nz < 1 || nz > 30 || ne < 1 || ne > nz) return 0.0;
        int nout = NTOT[ne - 1];
        if (nz == ne && nz > 18) nout = 7;
        if (nz == ne + 1 && (nz == 20 || nz == 21 || nz == 22 || nz == 25 || nz == 26)) nout = 7;
        if (is > nout) return 0.0;
        const Shell* sh = nullptr;
        const Shell* inn = nullptr;
        const int nint = NINN[ne - 1];
        for (const Shell& x : kShells) {
            if (x.nz != nz || x.ne != ne) continue;
            if (x.is == is) sh = &x;
            if (x.is == nint) inn = &x;
        }
        if (sh == nullptr || E < sh->eth) return 0.0;      // no electron on that shell (phfit2: ph1 = 0, so s = 0)
        double einn;
        if (nz == 15 || nz == 17 || nz == 19 || (nz > 20 && nz != 26)) einn = 0.0;
        else if (ne < 3) einn = 1.0e30;
        else einn = inn ? inn->eth : 0.0;
        if (is < nout && is > nint && E < einn) return 0.0;
        if (is <= nint || E >= einn) {
            const double p1 = -sh->p, y = E / sh->e0, q = -0.5 * p1 - L[is - 1] - 5.5;
            const double a = sh->s0 * ((y - 1.0) * (y - 1.0) + sh->yw * sh->yw);
            const double b = std::sqrt(y / sh->ya) + 1.0;
            return a * std::pow(y, q) * std::pow(b, p1);
        }
        const Outer* o = nullptr;
        for (const Outer& x : kOuter) if (x.nz == nz && x.ne == ne) { o = &x; break; }
        if (o == nullptr) return 0.0;
        const double p1 = -o->p, q = -0.5 * p1 - 5.5;
        const double x = E / o->e0 - o->y0, z = std::sqrt(x * x + o->y1 * o->y1);
        const double a = o->s0 * ((x - 1.0) * (x - 1.0) + o->yw * o->yw);
        const double b = 1.0 + std::sqrt(z / o->ya);
        return a * std::pow(z, q) * std::pow(b, p1);
    }

    /// VERNER_TOTAL Z N: the total cross section [cm^2] of the ion with nuclear charge Z and N electrons, the sum of phfit2 over
    /// the shells 1s ... 4s
    static double vernerTotal(double E, const std::vector<double>& p) {
        const int nz = static_cast<int>(p[0]), ne = static_cast<int>(p[1]);
        double s = 0.0;
        for (int is = 1; is <= 7; ++is) s += vernerShell(nz, ne, is, E);
        return s * 1.0e-18;
    }

    /// Cross section [cm^2] of an absorber law at the photon energy E [eV] (TABLE: the value of bin b)
    double sigmaOf(const AbsorberData& a, double E, int b, int line) const {
        const LawText& L = a.law;
        if (L.name == "VERNER") return vernerSigma(E, L.p);
        if (L.name == "VERNER_TOTAL") return vernerTotal(E, L.p);
        if (L.name == "CONST") return L.p[0];
        if (L.name == "BINNED") {
            if (b < 0) fail(line, "a tabulated cross section (TABLE) has values at the bins of the spectrum only");
            const TableData& t = tableOf(m_bins_table, line);
            auto it = std::find(t.columns.begin(), t.columns.end(), L.expr);
            if (it == t.columns.end()) fail(line, "cross_section = TABLE: no column '" + L.expr + "' in table " + t.name);
            return t.rows[b][it - t.columns.begin()];
        }
        // PARSER in E
        amrex::Parser p(L.expr);
        for (const auto& [k, v] : predefined()) p.setConstant(k, v);
        for (const auto& [k, v] : m_constants) p.setConstant(k, v);
        p.registerVariables({"E"});
        return p.compileHost<1>()(E);
    }

    void photoionization(const Block& b) {
        AbsorberData a;
        a.line = b.line;
        a.parent = speciesOf(b.args[0], b.line);
        a.child = speciesOf(need(b, "product", "<species>"), b.lineOf("product"));
        const std::string law = trim(need(b, "cross_section", "VERNER ... | VERNER_TOTAL Z N | CONST s | TABLE <column> | PARSER <expression in E>"));
        const int line = b.lineOf("cross_section");
        const size_t sp = law.find_first_of(" \t");
        const std::string K = upper(law.substr(0, sp)), rest = sp == std::string::npos ? std::string() : trim(law.substr(sp));
        const auto w = items(rest);
        if (K == "VERNER") {
            if (w.size() != 8) fail(line, "VERNER takes 8 parameters: Eth E0 sigma0[Mb] ya P yw y0 y1");
            a.law.name = "VERNER";
            for (const auto& x : w) a.law.p.push_back(eval(x, line));
        } else if (K == "VERNER_TOTAL") {
            if (w.size() != 2) fail(line, "VERNER_TOTAL takes 2 parameters: Z N (nuclear charge and number of electrons of the absorber)");
            a.law.name = "VERNER_TOTAL";
            for (const auto& x : w) a.law.p.push_back(eval(x, line));
            const double z = a.law.p[0], n = a.law.p[1];
            if (z != std::floor(z) || n != std::floor(n) || z < 1 || z > 30 || n < 1 || n > z) {
                fail(line, "VERNER_TOTAL Z N: integers with 1 <= N <= Z <= 30 (the ions of Verner's fits, H to Zn)");
            }
        } else if (K == "CONST") {
            if (w.size() != 1) fail(line, "CONST takes 1 parameter: sigma [cm^2]");
            a.law.name = "CONST";
            a.law.p.push_back(eval(w[0], line));
        } else if (K == "TABLE") {
            if (w.size() != 1) fail(line, "TABLE takes the name of a column of the table of the spectrum");
            if (m_bins_table.empty()) fail(line, "cross_section = TABLE needs a tabulated spectrum (table = ... in [spectrum])");
            a.law.name = "BINNED";
            a.law.expr = w[0];
        } else if (K == "PARSER") {
            if (rest.empty()) fail(line, "PARSER takes an expression in E [eV]");
            a.law.name = "PARSER";
            std::string e = rest;
            if (e.size() >= 2 && e.front() == '"' && e.back() == '"') e = e.substr(1, e.size() - 2);
            a.law.expr = prepare(e, line, nullptr, {"E"});
        } else {
            fail(line, "unknown cross-section law '" + law.substr(0, sp) + "' (VERNER, VERNER_TOTAL, TABLE, CONST, PARSER)");
        }
        a.threshold_eV = eval(need(b, "threshold", "<energy> [eV]"), b.lineOf("threshold"));
        a.ref = ref(b);
        for (size_t bb = 0; bb < m_data.bins.size(); ++bb) {
            const double E = m_data.bins[bb].E_eV;
            a.sigma.push_back(E >= a.threshold_eV ? sigmaOf(a, E, static_cast<int>(bb), b.line) : 0.0);
        }
        m_data.absorbers.push_back(a);
        if (static_cast<int>(m_data.absorbers.size()) > kMaxPhotoChannels) {
            fail(b.line, std::to_string(m_data.absorbers.size()) + " absorption channels, more than the compile-time limit " + std::to_string(kMaxPhotoChannels) +
                         ": set MAX_PHOTO_CHANNELS = " + std::to_string(m_data.absorbers.size()) + " (or more) in the GNUmakefile of the problem and rebuild");
        }
    }

    std::vector<std::array<double, 4>> polyTable(const std::string& name, const char* prefix, int line) const {
        const TableData& t = tableOf(name, line);
        int col[4];
        for (int n = 0; n < 4; ++n) {
            const std::string c = std::string(prefix) + std::to_string(n + 1);
            auto it = std::find(t.columns.begin(), t.columns.end(), c);
            if (it == t.columns.end()) fail(line, "table " + name + " needs the columns " + prefix + "1 .. " + prefix + "4");
            col[n] = static_cast<int>(it - t.columns.begin());
        }
        if (t.rows.size() != m_data.bins.size()) fail(line, "table " + name + " has " + std::to_string(t.rows.size()) + " rows, the spectrum " + std::to_string(m_data.bins.size()) + " bins (one row per bin)");
        std::vector<std::array<double, 4>> v;
        for (const auto& row : t.rows) v.push_back({row[col[0]], row[col[1]], row[col[2]], row[col[3]]});
        return v;
    }

    void photoelectrons(const Block& b) {
        PhotoelectronData& p = m_data.photoelectrons;
        p.ref = ref(b);
        const std::string model = lower(need(b, "model", "none | table"));
        if (model != "none" && model != "table") fail(b.lineOf("model"), "model = none or model = table");
        p.table = (model == "table");
        if (b.has("xe_range")) {
            const auto v = evalList(b.get("xe_range"), b.lineOf("xe_range"));
            if (v.size() != 2 || !(v[0] > 0.0) || !(v[1] > v[0])) fail(b.lineOf("xe_range"), "xe_range = min max with 0 < min < max");
            p.xe_min = v[0]; p.xe_max = v[1];
        }
        if (b.has("fully_ionized")) p.fully_ionized = evalKey(b, "fully_ionized");
        if (b.has("energy_budget")) p.energy_budget = onOff(b, "energy_budget");
        if (b.has("heating")) {
            const auto w = items(b.get("heating"));
            if (w.size() != 2 || upper(w[0]) != "EXP_POLY_LOG10") fail(b.lineOf("heating"), "heating = EXP_POLY_LOG10 <table>");
            p.eta = polyTable(w[1], "a", b.lineOf("heating"));
        }
        if (b.has("heating_clamp")) {
            if (!b.has("heating")) fail(b.lineOf("heating_clamp"), "heating_clamp belongs to heating");
            const auto v = evalList(b.get("heating_clamp"), b.lineOf("heating_clamp"));
            if (v.size() != 2 || !(v[1] > v[0])) fail(b.lineOf("heating_clamp"), "heating_clamp = min max of the heating efficiency");
            p.eta_min = v[0]; p.eta_max = v[1];
        }
        if (b.has("secondary")) {
            const auto w = items(b.get("secondary"));
            if (w.size() != 2 || upper(w[0]) != "POLY_LOG10") fail(b.lineOf("secondary"), "secondary = POLY_LOG10 <table>");
            p.phi = polyTable(w[1], "b", b.lineOf("secondary"));
        }
        if (p.table && p.eta.empty() && p.phi.empty()) fail(b.line, "model = table needs heating and/or secondary");
        if (p.table && !b.has("xe_range")) fail(b.line, "model = table needs xe_range = min max (the fits use log10 x_e, so min > 0)");
    }

    std::vector<std::pair<int, double>> linearCombination(const std::string& text, int line) const {
        std::vector<std::pair<int, double>> f;
        std::string t = " " + trim(text) + " ";
        std::vector<std::string> terms;
        size_t start = 1;
        for (size_t i = 1; i + 2 < t.size(); ++i) {
            if (t.compare(i, 3, " + ") == 0) { terms.push_back(trim(t.substr(start, i - start))); start = i + 3; i += 2; }
        }
        terms.push_back(trim(t.substr(start)));
        for (const auto& term : terms) {
            double c = 1.0;
            std::string name = term;
            const size_t star = term.rfind('*');
            if (star != std::string::npos) { c = eval(term.substr(0, star), line); name = trim(term.substr(star + 1)); }
            f.emplace_back((name == "e-" || name == "e") ? -1 : speciesOf(name, line), c);
        }
        return f;
    }

    /// densities = f1 * f2 * ...: each factor a species (or e-) or a parenthesized sum (H+ + 2*He)
    std::vector<std::vector<std::pair<int, double>>> densities(const std::string& text, int line) const {
        std::vector<std::vector<std::pair<int, double>>> out;
        std::string cur;
        int depth = 0;
        auto flush = [&]() {
            std::string f = trim(cur);
            cur.clear();
            if (f.empty()) fail(line, "densities = a product of factors, e.g. e- * H   or   e- * (H+ + 4*He++)");
            if (f.front() == '(') {
                if (f.back() != ')') fail(line, "unbalanced parentheses in densities");
                f = f.substr(1, f.size() - 2);
            } else if (f.find_first_of(" \t") != std::string::npos) {
                fail(line, "in densities, a sum is put in parentheses: e- * (H+ + He+)");
            }
            out.push_back(linearCombination(f, line));
        };
        for (char ch : text) {
            if (ch == '(') ++depth;
            if (ch == ')') --depth;
            if (ch == '*' && depth == 0) { flush(); continue; }
            cur += ch;
        }
        flush();
        return out;
    }

    void cooling(const Block& b) {
        CoolingTermData c;
        c.line = b.line;
        c.name = b.args[0];
        for (const auto& o : m_data.cooling) if (o.name == c.name) fail(b.line, "two cooling terms named '" + c.name + "'");
        need(b, "rate", "<law> <parameters>");
        c.law = rateLaw(b.get("rate"), b.lineOf("rate"), "cooling term " + c.name);
        if (c.law.name == "ONSPOT" || c.law.name == "EXCITATION") fail(b.lineOf("rate"), c.law.name + " is not a law of a cooling term");
        for (const Entry* t : b.all("times")) c.times.push_back(rateLaw(t->value, t->line, "times"));
        if (c.times.size() > static_cast<size_t>(kLawMaxTimes)) fail(b.line, "at most " + std::to_string(kLawMaxTimes) + " times factors");
        c.ref = ref(b);
        clamp(b, c.ref, c.clamp_min, c.clamp_max);
        c.factors = densities(need(b, "densities", "e- * <species> (the number densities that multiply the rate)"), b.lineOf("densities"));
        if (b.has("times_kt")) c.kt_factor = evalKey(b, "times_kt");
        if (b.has("temperature")) temperature(b, c.temp, c.temp_species, true);
        m_data.cooling.push_back(c);
    }

    LawText collisionLaw(const std::string& value, int line) const {
        const std::string v = trim(value);
        const size_t sp = v.find_first_of(" \t");
        LawText L;
        L.name = upper(v.substr(0, sp));
        const std::string rest = sp == std::string::npos ? std::string() : trim(v.substr(sp));
        const auto w = items(rest);
        const size_t np = w.size();
        auto params = [&](size_t n) {
            if (np != n) fail(line, L.name + " takes " + std::to_string(n) + " parameters");
            for (const auto& x : w) L.p.push_back(eval(x, line));
        };
        if (L.name == "COULOMB" || L.name == "NONE") params(0);
        else if (L.name == "LANGEVIN") { if (np == 0) L.p.push_back(2.21); else params(1); }
        else if (L.name == "RESONANT") params(2);
        else if (L.name == "HARD_SPHERE") params(1);
        else if (L.name == "DIFFUSION") {
            const std::string K = np < 1 ? std::string() : upper(w[0]);
            if (K == "PD_POWER" && np == 3) { L.p = {0.0, eval(w[1], line), eval(w[2], line), 0.0, 0.0, 0.0}; }
            else if (K == "PD_MM" && np == 6) { L.p = {1.0}; for (size_t i = 1; i < w.size(); ++i) L.p.push_back(eval(w[i], line)); }
            else fail(line, "DIFFUSION PD_POWER A s   or   DIFFUSION PD_MM A s phi0 S S'");
        } else if (L.name == "PARSER") {
            if (rest.empty()) fail(line, "PARSER takes an expression in n1, n2, T1, T2");
            std::string e = rest;
            if (e.size() >= 2 && e.front() == '"' && e.back() == '"') e = e.substr(1, e.size() - 2);
            L.expr = prepare(e, line, nullptr, {"n1", "n2", "T1", "T2"});
        } else {
            fail(line, "unknown collision law '" + v.substr(0, sp) + "' (COULOMB, LANGEVIN, RESONANT, DIFFUSION, HARD_SPHERE, NONE, PARSER)");
        }
        return L;
    }

    void collisionDefaults(const Block& b) {
        CollisionData& c = m_data.collisions;
        const std::string refs = ref(b);
        auto def = [&](const char* k, LawText& L, double& scale, double& tmax) {
            const std::string K(k);
            if (b.has(K)) L = collisionLaw(b.get(K), b.lineOf(K));
            if (b.has(K + "_scale")) { if (!b.has(K)) fail(b.lineOf(K + "_scale"), K + "_scale belongs to " + K); scale = evalKey(b, K + "_scale"); }
            if (b.has(K + "_t_max")) { if (!b.has(K)) fail(b.lineOf(K + "_t_max"), K + "_t_max belongs to " + K); tmax = evalKey(b, K + "_t_max"); }
        };
        def("ion_ion", c.def_ii, c.scale_ii, c.tmax_ii);
        def("ion_neutral", c.def_in, c.scale_in, c.tmax_in);
        def("neutral_neutral", c.def_nn, c.scale_nn, c.tmax_nn);
        if (b.has("t_min")) {
            if (!numerical(refs)) fail(b.lineOf("t_min"), "t_min is a numerical choice: the reference must say so (ref = ...; NUMERICAL: ...)");
            c.tmin = evalKey(b, "t_min");
        }
    }

    void collisionPair(const Block& b) {
        CollisionData& c = m_data.collisions;
        CollisionPairData p;
        p.line = b.line;
        p.s1 = speciesOf(b.args[0], b.line);
        p.s2 = speciesOf(b.args[1], b.line);
        if (p.s1 == p.s2) fail(b.line, "a pair of two different species");
        for (const auto& q : c.pairs) {
            if ((q.s1 == p.s1 && q.s2 == p.s2) || (q.s1 == p.s2 && q.s2 == p.s1)) fail(b.line, "the pair is given twice");
        }
        p.law = collisionLaw(need(b, "rate", "<law> <parameters>"), b.lineOf("rate"));
        p.scale = b.has("scale") ? evalKey(b, "scale") : 1.0;
        p.tmax = b.has("t_max") ? evalKey(b, "t_max") : 0.0;
        p.ref = ref(b);
        c.pairs.push_back(p);
    }

    void electronCollisionDefaults(const Block& b) {
        ElectronCollisionData& e = m_data.electron_collisions;
        e.refs.push_back(ref(b));
        if (b.has("ion")) {
            if (upper(b.get("ion")) != "COULOMB") fail(b.lineOf("ion"), "ion = COULOMB");
            e.def_ion.name = "COULOMB";
        }
    }

    void electronCollision(const Block& b) {
        ElectronCollisionData& e = m_data.electron_collisions;
        e.refs.push_back(ref(b));
        const int s = speciesOf(b.args[0], b.line);
        const std::string v = trim(need(b, "rate", "<law> <parameters>"));
        LawText L;
        if (upper(v) == "COULOMB") {
            L.name = "COULOMB";
        } else {
            L = rateLaw(v, b.lineOf("rate"), "electron collision");
            if (L.name == "ONSPOT" || L.name == "EXCITATION") fail(b.lineOf("rate"), L.name + " is not a law of an electron collision");
        }
        e.species.emplace_back(s, L);
    }

  public:
    ChemistryData read() {
        m_data.path = m_path;
        std::vector<Block> bl = blocks();
        std::map<std::string, std::vector<const Block*>> by;
        for (const auto& b : bl) {
            by[b.type].push_back(&b);
            const std::string internal = blockTypes().at(b.type).internal;
            if (!internal.empty() && !m_data.block_line.count(internal)) m_data.block_line[internal] = b.line;
        }
        for (const char* single : {"network", "spectrum", "photoelectrons", "collisions", "electron_collisions"}) {
            if (by[single].size() > 1) fail(by[single][1]->line, std::string("[") + single + "] appears twice");
        }
        if (by["network"].empty()) fail(0, "the file has no [network] block (format = 2)");
        auto run = [&](const std::string& k, void (Reader::*f)(const Block&)) {
            for (const Block* b : by[k]) (this->*f)(*b);
        };
        // order of interpretation: names before their users
        run("network", &Reader::network);
        run("constants", &Reader::constants);
        run("table", &Reader::tableBlock);
        run("species", &Reader::species);
        const bool needs_species = m_data.has("REACTIONS") || m_data.has("PHOTOIONIZATION") || m_data.has("COOLING") ||
                                   m_data.has("COLLISIONS") || m_data.has("ELECTRON_COLLISIONS");
        if (needs_species && !m_data.has("SPECIES")) fail(0, "the file has physics blocks but no [species name] block");
        if (m_data.has("SPECTRUM")) spectrum(by["spectrum"], by["bin"]);
        run("photoionization", &Reader::photoionization);
        if (m_data.has("PHOTOIONIZATION") != m_data.has("SPECTRUM")) fail(0, "the spectrum ([spectrum], [bin name]) and [photoionization name] go together");
        run("photoelectrons", &Reader::photoelectrons);
        if (m_data.has("PHOTOELECTRONS") && !m_data.has("SPECTRUM")) fail(m_data.block_line["PHOTOELECTRONS"], "[photoelectrons] needs a spectrum and [photoionization] blocks");
        run("reaction", &Reader::reaction);
        onspotParents();
        run("cooling", &Reader::cooling);
        run("collisions", &Reader::collisionDefaults);
        run("collision", &Reader::collisionPair);
        run("electron_collisions", &Reader::electronCollisionDefaults);
        run("electron_collision", &Reader::electronCollision);
        return m_data;
    }

  private:
    std::string m_path;
    const ProblemParams& m_params;
    std::map<std::string, double> m_constants;
    std::map<std::string, int> m_reaction_names;
    std::vector<std::string> m_onspot_parent;
    std::string m_bins_table;
    ChemistryData m_data;
};

} // namespace

ChemistryData readChemistryFile(const std::string& path, const ProblemParams& params) {
    Reader r(path, params);
    return r.read();
}

} // namespace Chem
} // namespace Tulip
