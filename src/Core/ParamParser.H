#ifndef TULIP_PARAM_PARSER_H
#define TULIP_PARAM_PARSER_H

/**
 * @file ParamParser.H
 * @brief Parses tulip.params configuration decks into AMReX ParmParse and ProblemParams.
 */

#include "src/Core/ProblemParams.H"
#include "src/Core/ParameterSet.H"
#include <cmath>
#include <AMReX_ParmParse.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>
#include <unistd.h>
#include <map>
#include <set>
#include <string>
#include <fstream>
#include <sstream>
#include <iostream>
#include <algorithm>
#include <cctype>
#include <filesystem>
#include <vector>
#include <system_error>

namespace Tulip {

class ParamParser {
public:
    /**
     * @brief Prepares an AMReX-compatible inputs file from tulip.params if necessary.
     * @param input_path Path provided on command line (e.g. "tulip.params" or "inputs")
     * @return Path to the file AMReX should initialize from.
     */
    static std::string prepareInputs(const std::string& input_path) {
        // Check if file is a tulip.params configuration deck
        if (!isParamsFile(input_path)) {
            // If already a standard AMReX inputs file, return unchanged path
            return input_path; // Already an AMReX input file
        }

        // Open user parameter deck for reading
        std::ifstream infile(input_path);
        if (!infile.is_open()) {
            std::cerr << "[Tulip::ParamParser] Warning: Could not open " << input_path << std::endl;
            return input_path;
        }

        // Target path for converted AMReX ParmParse format. The name is unique per process
        // (host name + pid) so that concurrently launched MPI ranks never write the same file.
        char host[256] = "host";
        if (gethostname(host, sizeof(host) - 1) != 0) { host[0] = 'h'; host[1] = '\0'; }
        host[sizeof(host) - 1] = '\0';
        std::string out_path = std::string(".tulip_inputs.") + host + "." + std::to_string(static_cast<long>(getpid()));
        std::ofstream outfile(out_path);
        if (!outfile.is_open()) {
            std::cerr << "[Tulip::ParamParser] Warning: Could not create " << out_path << std::endl;
            return input_path;
        }

        std::string current_section = "";
        std::string line;
        int line_number = 0;

        outfile << "# Auto-generated from " << input_path << "\n\n";

        // Read line by line from parameter deck
        while (std::getline(infile, line)) {
            ++line_number;
            // Strip comments starting with '#' or ';'
            auto comment_pos = line.find_first_of("#;");
            if (comment_pos != std::string::npos) {
                line = line.substr(0, comment_pos);
            }

            // Trim leading and trailing whitespace
            trim(line);
            if (line.empty()) continue;

            // Detect INI-style section header: [section]
            if (line.front() == '[' && line.back() == ']') {
                current_section = line.substr(1, line.size() - 2);
                trim(current_section);
                // Convert section header to lowercase
                std::transform(current_section.begin(), current_section.end(), current_section.begin(),
                               [](unsigned char c) { return std::tolower(c); });
                continue;
            }

            // Parse key-value pair separated by '='
            auto eq_pos = line.find('=');
            if (eq_pos == std::string::npos) {
                // Key Value (space separated fallback)
                eq_pos = line.find_first_of(" \t");
            }
            // A line that is neither a section header nor a key with a value: a single word, a header without its bracket
            if (eq_pos == std::string::npos || eq_pos == 0 || line.front() == '[') {
                unreadableLines().push_back(input_path + ", line " + std::to_string(line_number) + ": " + line);
                continue;
            }

            // Extract key and value tokens
            std::string key = line.substr(0, eq_pos);
            std::string val = line.substr(eq_pos + 1);
            trim(key);
            trim(val);

            // Normalize key string to lowercase
            std::string lower_key = key;
            std::transform(lower_key.begin(), lower_key.end(), lower_key.begin(),
                           [](unsigned char c) { return std::tolower(c); });

            // Route key-value pairs to appropriate AMReX ParmParse namespaces
            if (current_section == "geometry") {
                // Geometry options mapped to geometry. namespace
                outfile << "geometry." << lower_key << " = " << val << "\n";
            } else if (current_section == "mesh" || current_section == "amr") {
                // AMR and grid options mapped to amr. namespace
                outfile << "amr." << lower_key << " = " << val << "\n";
            } else if (current_section == "time" || current_section == "numerics" || current_section == "mhd") {
                // Solver parameters mapped to tulip. namespace
                outfile << "tulip." << lower_key << " = " << val << "\n";
            } else if (current_section == "boundary") {
                // Physical boundary conditions mapped with tulip.bc_ prefix
                if (lower_key == "xlo" || lower_key == "x1_beg") outfile << "tulip.bc_xlo = " << val << "\n";
                else if (lower_key == "xhi" || lower_key == "x1_end") outfile << "tulip.bc_xhi = " << val << "\n";
                else if (lower_key == "ylo" || lower_key == "x2_beg") outfile << "tulip.bc_ylo = " << val << "\n";
                else if (lower_key == "yhi" || lower_key == "x2_end") outfile << "tulip.bc_yhi = " << val << "\n";
                else if (lower_key == "zlo" || lower_key == "x3_beg") outfile << "tulip.bc_zlo = " << val << "\n";
                else if (lower_key == "zhi" || lower_key == "x3_end") outfile << "tulip.bc_zhi = " << val << "\n";
                else outfile << "tulip.bc_" << lower_key << " = " << val << "\n";
            } else if (current_section == "obstacle") {
                // Obstacle parameters mapped to tulip.obstacle_ namespace
                if (lower_key == "type") outfile << "tulip.internal_bc_type = " << val << "\n";
                else outfile << "tulip.obstacle_" << lower_key << " = " << val << "\n";
            } else if (current_section == "io" || current_section == "output") {
                // Plotfile and diagnostic IO settings
                outfile << "tulip." << lower_key << " = " << val << "\n";
            } else if (current_section == "chemistry") {
                // The chemistry file: [chemistry] file = name.chem is tulip.chemistry_file
                outfile << (lower_key == "file" ? std::string("tulip.chemistry_file") : "tulip.chemistry_" + lower_key) << " = " << val << "\n";
            } else if (current_section == "problem") {
                // Problem-specific parameter namespace
                outfile << "problem." << lower_key << " = " << val << "\n";
            } else if (current_section.empty() && (lower_key == "stop_time" || lower_key == "max_step" || lower_key == "restart")) {
                // The run keys without a section: as in [time], so that a tulip.<key> of the command line overrides them like any other key
                outfile << "tulip." << lower_key << " = " << val << "\n";
            } else {
                // Generic fallback namespace assignment
                outfile << (current_section.empty() ? "" : (current_section + ".")) << lower_key << " = " << val << "\n";
            }
        }

        return out_path;
    }

    /// Lines of the deck that prepareInputs() could not read, each with the name of the deck and its number
    static std::vector<std::string>& unreadableLines() {
        static std::vector<std::string> lines;
        return lines;
    }

    /**
     * @brief Stops the run if the deck had lines that prepareInputs() could not read (a word without a value, a section header without
     * its closing bracket): what they were meant to set would be missing without a message. Call after amrex::Initialize.
     */
    static void stopOnUnreadableLines() {
        if (unreadableLines().empty()) return;
        std::string msg = "Tulip: the deck has line(s) that are neither 'key = value' nor a [section] header:";
        for (const auto& l : unreadableLines()) msg += "\n  " + l;
        amrex::Abort(msg);
    }

    /**
     * @brief Checks the values that the deck and the command line give to the keys of the core against the table of
     * CoreParameters.cpp (range, integer, 0 or 1). The values of text keys are checked where they are read, by code that knows every
     * accepted spelling. Call when the run has read its keys: the check marks the keys as used (AmrMultifluidSolver::checkInputs).
     */
    static void checkCoreValues() {
        ParameterSet core;
        registerCoreParameters(core);
        std::vector<std::string> errors;
        const amrex::ParmParse pp;
        for (const auto& e : core.entries()) {
            if (e.kind == ParameterSet::Kind::String) continue;
            std::vector<std::string> names = {e.key};
            if (e.key == "tulip.stop_time" || e.key == "tulip.max_step") names.push_back(e.key.substr(6));   // also read without prefix (main.cpp)
            for (const std::string& name : names) {
                std::vector<std::string> words;   // one per direction for some keys
                if (!pp.contains(name.c_str()) || !pp.queryarr(name.c_str(), words)) continue;
                if (e.kind == ParameterSet::Kind::Bool && words.size() == 1 && isBoolWord(words[0])) continue;
                std::vector<double> values;       // read as the solver reads them, expressions included
                pp.queryarr(name.c_str(), values);
                for (std::size_t i = 0; i < values.size(); ++i) {
                    const std::string error = ParameterSet::valueError(e, values[i]);
                    if (!error.empty()) errors.push_back(name + " = " + (i < words.size() ? words[i] : std::to_string(values[i])) + ": " + error);
                }
            }
        }
        if (errors.empty()) return;
        std::string msg = "Tulip: invalid value(s) in the deck (`tulip --help-params` lists the keys with their ranges):";
        for (const auto& s : errors) msg += "\n  " + s;
        amrex::Abort(msg);
    }

    /**
     * @brief Removes the temporary AMReX inputs file written by prepareInputs().
     * Call after amrex::Initialize (AMReX reads the file during initialization).
     */
    static void removePreparedInputs(const std::string& prepared_path, const std::string& original_path) {
        if (prepared_path.empty() || prepared_path == original_path) return;
        std::error_code ec;
        std::filesystem::remove(prepared_path, ec);
    }

    /**
     * @brief Fills a ProblemParams table from every numeric `problem.<key>` entry in the AMReX
     * ParmParse table (the single source of truth: `[problem]` keys of a .params deck are written
     * as `problem.<lower-case key>`; AMReX inputs files and `problem.key=value` command-line
     * overrides are read the same way).
     *
     * - Non-numeric values (e.g. strings) are skipped; they remain readable through ParmParse.
     * - Aborts if two different keys collide on the 32-bit hash used for device-side lookup,
     *   or if two keys differ only by letter case.
     * - With a declaration (ParameterSet, hook ProblemDeclareParameters): a `problem.` key that is not declared aborts, a
     *   declared numeric key that the deck lacks takes its declared default, values are checked against the declared
     *   kind, range and choices, and required keys must be present (see ParameterSet.H). A deck with `problem.` keys and
     *   a problem without declaration aborts.
     * - Prints the complete table on the I/O rank so every run log records the exact values
     *   that the physics engines and problem hooks used.
     */
    static void loadProblemParams(ProblemParams& params, const ParameterSet& declared = ParameterSet()) {
        const std::set<std::string> names = amrex::ParmParse::getEntries("problem");
        amrex::ParmParse pp("problem");
        const std::string prefix = "problem.";
        const bool checked = !declared.empty();

        // A deck that gives problem parameters needs a problem that declares them: an undeclared key could be a typo
        if (!checked && !names.empty()) {
            std::string list;
            for (const auto& full : names) list += " " + full;
            amrex::Abort("Tulip: the deck has problem parameters (" + list.substr(1) + ") but the problem declares none. Declare the "
                         "keys of the [problem] section in ProblemDeclareParameters (physics.cpp): p.declare(\"key\", default, \"description\");");
        }

        // Problem 1: a key that the problem did not declare
        if (checked) {
            std::vector<std::string> unknown;
            for (const auto& full : names) {
                const std::string key = full.substr(prefix.size());
                if (declared.find(key) == nullptr) unknown.push_back(key);
            }
            if (!unknown.empty()) {
                std::ostringstream msg;
                msg << "Tulip: " << unknown.size() << " unknown problem parameter(s) in the deck (not declared in "
                    << "ProblemDeclareParameters of this problem):";
                for (const auto& k : unknown) msg << " problem." << k;
                msg << "\n  Declared parameters of this problem:";
                for (const auto& e : declared.entries()) msg << " " << e.key;
                amrex::Abort(msg.str());
            }
        }

        std::map<uint32_t, std::string> hash_owner;
        std::vector<std::pair<std::string, double>> numeric;
        std::set<std::string> from_default;
        std::vector<std::pair<std::string, std::string>> non_numeric;
        std::vector<std::string> errors;

        auto addNumeric = [&](const std::string& key, double d) {
            const uint32_t h = fnv1a(key.c_str());
            auto it = hash_owner.find(h);
            if (it != hash_owner.end()) {
                amrex::Abort("ProblemParams: keys 'problem." + it->second + "' and 'problem." + key +
                             "' collide (identical case-insensitive hash or differ only by case)");
            }
            hash_owner[h] = key;
            params.set(key.c_str(), static_cast<Real>(d));
            numeric.emplace_back(key, d);
        };

        // Keys are case-insensitive: the deck parser lower-cases [problem] keys, but command-line overrides (problem.fA=0.4) and AMReX
        // inputs keep their spelling. ParmParse is queried with the spelling it holds; the key is stored and compared in lower case.
        std::set<std::string> given;   // lower-case keys present in ParmParse
        for (const auto& full : names) given.insert(ParameterSet::lower(full.substr(prefix.size())));

        for (const auto& full : names) {
            const std::string spelled = full.substr(prefix.size());
            const std::string key = ParameterSet::lower(spelled);
            std::string val;
            if (!pp.query(spelled.c_str(), val)) continue;
            const ParameterSet::Entry* decl = checked ? declared.find(key) : nullptr;

            double d = 0.0;
            bool is_numeric = true;
            try {
                std::size_t pos = 0;
                d = std::stod(val, &pos);
                if (pos != val.size()) is_numeric = false;
            } catch (...) {
                is_numeric = false;
            }
            if (decl && decl->kind == ParameterSet::Kind::Bool && !is_numeric && isBoolWord(val)) {
                const std::string v = ParameterSet::lower(val);
                d = (v == "true" || v == "yes" || v == "on" || v == "t") ? 1.0 : 0.0;
                is_numeric = true;
            }
            if (decl) {
                const std::string where = "problem." + key + " = " + val + ": ";
                if (decl->kind == ParameterSet::Kind::String) {
                    if (!decl->choices.empty() &&
                        std::find(decl->choices.begin(), decl->choices.end(), ParameterSet::lower(val)) == decl->choices.end()) {
                        std::string list;
                        for (const auto& c : decl->choices) list += " " + c;
                        errors.push_back(where + "must be one of:" + list);
                    }
                } else if (!is_numeric) {
                    errors.push_back(where + "must be a number (" + ParameterSet::kindName(*decl) + ")");
                } else {
                    const std::string error = ParameterSet::valueError(*decl, d);
                    if (!error.empty()) errors.push_back(where + error);
                }
            }
            if (!is_numeric) {
                non_numeric.emplace_back(key, val);
                continue;
            }
            addNumeric(key, d);
        }

        // Declared keys that the deck does not give: the declared default, or an error for a required key
        for (const auto& e : declared.entries()) {
            if (given.count(e.key) != 0) continue;
            if (e.required) {
                errors.push_back("problem." + e.key + " is required but not in the deck (" + e.doc + ")");
            } else if (e.optional) {
                continue;
            } else if (e.kind == ParameterSet::Kind::String) {
                if (!e.def_text.empty()) {
                    amrex::ParmParse(prefix.substr(0, prefix.size() - 1)).add(e.key.c_str(), e.def_text);
                    non_numeric.emplace_back(e.key, e.def_text + "  (default)");
                }
            } else {
                addNumeric(e.key, e.def_value);
                from_default.insert(e.key);
            }
        }
        if (!errors.empty()) {
            std::string msg = "Tulip: invalid problem parameter(s):";
            for (const auto& s : errors) msg += "\n  " + s;
            amrex::Abort(msg);
        }

        if (amrex::ParallelDescriptor::IOProcessor()) {
            amrex::Print() << "Problem parameters (" << numeric.size() << " numeric entries from problem.*"
                           << (checked ? ", checked against ProblemDeclareParameters" : "") << "):\n";
            for (const auto& kv : numeric) {
                amrex::Print() << "  " << kv.first << " = " << kv.second << (from_default.count(kv.first) ? "  (default)" : "") << "\n";
            }
            for (const auto& kv : non_numeric) {
                amrex::Print() << "  " << kv.first << " = " << kv.second << "  (non-numeric; ParmParse only)\n";
            }
        }
    }

private:
    /// Words that a 0/1 key also accepts
    static bool isBoolWord(const std::string& word) {
        const std::string v = ParameterSet::lower(word);
        for (const char* w : {"true", "false", "t", "f", "yes", "no", "on", "off"}) if (v == w) return true;
        return false;
    }

    static bool isParamsFile(const std::string& path) {
        if (path.find(".params") != std::string::npos || path.find(".ini") != std::string::npos) {
            return true;
        }
        // Inspect first few lines for section header [section]
        std::ifstream f(path);
        if (!f.is_open()) return false;
        std::string line;
        int lines_checked = 0;
        while (std::getline(f, line) && lines_checked < 20) {
            trim(line);
            if (!line.empty() && line.front() == '[' && line.back() == ']') return true;
            lines_checked++;
        }
        return false;
    }

    static void trim(std::string& s) {
        auto start = std::find_if_not(s.begin(), s.end(), [](unsigned char c) { return std::isspace(c); });
        auto end = std::find_if_not(s.rbegin(), s.rend(), [](unsigned char c) { return std::isspace(c); }).base();
        s = (start < end) ? std::string(start, end) : std::string();
    }
};

} // namespace Tulip

#endif // TULIP_PARAM_PARSER_H
