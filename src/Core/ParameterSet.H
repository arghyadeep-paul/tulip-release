#ifndef TULIP_PARAMETER_SET_H
#define TULIP_PARAMETER_SET_H

#pragma once

/**
 * @file ParameterSet.H
 * @brief Declaration of the deck parameters of a problem (and the table of the core parameters).
 *
 * A problem declares the keys of its `[problem]` section in the hook ProblemDeclareParameters (physics.cpp):
 *
 *     void ProblemDeclareParameters(ParameterSet& p) {
 *         p.declare("rho_0", 1.0, "background density");
 *         p.declare("T_wind", 50.0, "wind temperature").min(0.0);
 *         p.declareInt("n_bins", 2, "number of spectral bins").min(1);
 *         p.declareString("profile", "parker", "wind profile", {"parker", "isothermal"});
 *         p.declare("planet_mass", "planet mass").required();      // no default: the deck must give it
 *         p.declareOptional("p_planet", "pressure in the planet; derived if absent");   // no default; the hook tests params.has()
 *     }
 *
 * What the declaration does at start-up (ParamParser::loadProblemParams):
 *   - a `problem.<key>` of the deck that is not declared is an ERROR (the list of declared keys is printed);
 *   - a declared numeric key that the deck does not give takes its declared default: it is stored in ProblemParams, so
 *     params.get("rho_0") always finds it. The default of a call site, params.get("rho_0", 1.0), is then never used: the
 *     declaration is the only place of the default;
 *   - an OPTIONAL key (declareOptional) is not injected: params.has(key) tells whether the deck gave it;
 *   - a declared string key that the deck does not give is added to the ParmParse table with its default;
 *   - values are checked against min / above / max / the list of choices; `required` keys must be present.
 * A problem without any declaration may have no `problem.` keys in its deck: a deck that gives some stops the run.
 *
 * Keys are case-insensitive (stored in lower case). The same class holds the table of the core keys
 * (registerCoreParameters, CoreParameters.cpp), which drives `tulip --help-params` and the check of the values of the deck
 * (ParamParser::checkCoreValues).
 */

#include "src/Core/Types.H"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <iomanip>
#include <ostream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace Tulip {

class ParameterSet {
public:
    enum class Kind { Real, Int, Bool, String };

    struct Entry {
        std::string key;                    ///< lower case; core keys carry their ParmParse namespace ("tulip.cfl")
        Kind kind{Kind::Real};
        double def_value{0.0};              ///< default of a numeric key
        std::string def_text;               ///< default as displayed (and, for strings, as stored)
        std::string doc;
        std::string group;                  ///< heading of the help output
        bool required{false};
        bool optional{false};               ///< may be absent and has no default (not injected: the problem tests params.has)
        bool has_min{false}, has_max{false};
        bool min_excluded{false};           ///< the value must be larger than min_value (above), not equal to it
        double min_value{0.0}, max_value{0.0};
        std::vector<std::string> choices;   ///< allowed (lower-case) values of a string key; empty: any
    };

    /// Real parameter with a default
    ParameterSet& declare(const std::string& key, Real def, const std::string& doc) {
        return add(key, Kind::Real, def, formatNumber(def), doc);
    }
    /// Real parameter without default: the deck must give it
    ParameterSet& declare(const std::string& key, const std::string& doc) {
        add(key, Kind::Real, 0.0, "", doc);
        return required();
    }
    /// Real parameter that the deck may omit and that has no default (the problem tests params.has(key))
    ParameterSet& declareOptional(const std::string& key, const std::string& doc) {
        add(key, Kind::Real, 0.0, "", doc);
        last().optional = true;
        return *this;
    }
    ParameterSet& declareInt(const std::string& key, int def, const std::string& doc) {
        return add(key, Kind::Int, def, std::to_string(def), doc);
    }
    /// 0 / 1 (or true / false) in the deck
    ParameterSet& declareBool(const std::string& key, bool def, const std::string& doc) {
        return add(key, Kind::Bool, def ? 1.0 : 0.0, def ? "1" : "0", doc);
    }
    /// Text parameter; `choices` (case-insensitive) restricts the values if not empty. Read it through amrex::ParmParse("problem").
    ParameterSet& declareString(const std::string& key, const std::string& def, const std::string& doc,
                                std::vector<std::string> choices = {}) {
        add(key, Kind::String, 0.0, def, doc);
        for (auto& c : choices) c = lower(c);
        m_entries.back().choices = std::move(choices);
        return *this;
    }

    // Modifiers of the parameter declared last
    ParameterSet& min(double v) { last().has_min = true; last().min_value = v; last().min_excluded = false; return *this; }
    /// The value must be larger than v
    ParameterSet& above(double v) { min(v); last().min_excluded = true; return *this; }
    ParameterSet& max(double v) { last().has_max = true; last().max_value = v; return *this; }
    ParameterSet& required() { last().required = true; return *this; }
    /// Heading under which the following declarations are listed by --help-params
    ParameterSet& group(const std::string& g) { m_group = g; return *this; }

    const std::vector<Entry>& entries() const { return m_entries; }
    bool empty() const { return m_entries.empty(); }
    const Entry* find(const std::string& key) const {
        const std::string k = lower(key);
        for (const auto& e : m_entries) if (e.key == k) return &e;
        return nullptr;
    }

    /// What is wrong with the value d of a numeric parameter; empty: nothing
    static std::string valueError(const Entry& e, double d) {
        if (e.kind == Kind::Int && d != std::floor(d)) return "must be an integer";
        if (e.kind == Kind::Bool && d != 0.0 && d != 1.0) return "must be 0 or 1";
        if (e.has_min && !(e.min_excluded ? d > e.min_value : d >= e.min_value)) {
            return std::string("must be ") + (e.min_excluded ? "> " : ">= ") + formatNumber(e.min_value);
        }
        if (e.has_max && !(d <= e.max_value)) return "must be <= " + formatNumber(e.max_value);
        return std::string();
    }

    /// Table for --help-params
    void print(std::ostream& os, const std::string& key_prefix = "") const {
        std::string current = "\x01";
        for (const auto& e : m_entries) {
            if (e.group != current) { current = e.group; if (!current.empty()) os << "\n-- " << current << " --\n"; }
            os << "  " << key_prefix << e.key << "  (" << kindName(e) << ", "
               << (e.required ? std::string("required")
                              : (e.optional ? std::string("optional, no default")
                                            : ("default " + (e.def_text.empty() ? std::string("\"\"") : e.def_text)))) << ")";
            if (e.has_min || e.has_max) {
                os << "  range " << (e.has_min ? (e.min_excluded ? "> " : "") + formatNumber(e.min_value) : std::string("-inf")) << " .. "
                   << (e.has_max ? formatNumber(e.max_value) : std::string("inf"));
            }
            if (!e.choices.empty()) {
                os << "  one of:";
                for (const auto& c : e.choices) os << " " << c;
            }
            os << "\n      " << e.doc << "\n";
        }
    }

    static std::string lower(std::string s) {
        std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return std::tolower(c); });
        return s;
    }
    static std::string formatNumber(double v) {
        std::ostringstream o;
        o << std::setprecision(10) << v;
        return o.str();
    }
    static const char* kindName(const Entry& e) {
        switch (e.kind) {
            case Kind::Real: return "real";
            case Kind::Int: return "integer";
            case Kind::Bool: return "0/1";
            default: return "text";
        }
    }

private:
    ParameterSet& add(const std::string& key, Kind kind, double def, const std::string& def_text, const std::string& doc) {
        Entry e;
        e.key = lower(key);
        e.kind = kind;
        e.def_value = def;
        e.def_text = def_text;
        e.doc = doc;
        e.group = m_group;
        m_entries.push_back(std::move(e));
        return *this;
    }
    Entry& last() { return m_entries.back(); }

    std::vector<Entry> m_entries;
    std::string m_group;
};

/// Fills `p` with the keys that the core reads (all ParmParse namespaces of the deck); CoreParameters.cpp
void registerCoreParameters(ParameterSet& p);

} // namespace Tulip

#endif // TULIP_PARAMETER_SET_H
