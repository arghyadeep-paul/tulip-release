/**
 * @file test_parameters.cpp
 * @brief ParameterSet and the problem-parameter loading (ParamParser::loadProblemParams) with a declaration.
 *
 *  1. Declared numeric keys the deck omits take the declared default and are found by ProblemParams::get.
 *  2. Deck values override the defaults (reals, integers, 0/1 and true/false for Bool).
 *  3. A declared text key that the deck omits is added to the ParmParse table with its default.
 *  4. Keys are case-insensitive; the table of the core parameters is complete for the keys the tests rely on.
 *  5. Ranges: min and max include the limit, above excludes it; values of core keys within their ranges pass checkCoreValues.
 *  6. The deck reader (ParamParser::prepareInputs): sections, run keys without a section, and the lines that it cannot read.
 * Rejections (unknown key, value out of range, non-integer, value not among the choices, missing required key, a deck with problem
 * keys for a problem without declaration, a core key out of its range, a deck line that is neither a key with a value nor a section
 * header) end in amrex::Abort and are exercised with `test_parameters --reject <case>` by tests/run_unit_tests.sh.
 *
 * Build and run: tests/run_unit_tests.sh
 */

#include <AMReX.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>

#include "src/Core/ParamParser.H"
#include "src/Core/ParameterSet.H"
#include "src/Core/ProblemParams.H"

#include <unistd.h>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>

using namespace Tulip;

static int g_failed = 0;
#define CHECK(cond, msg) do { if (!(cond)) { std::cerr << "  [FAIL] " << msg << " (line " << __LINE__ << ")\n"; ++g_failed; } } while (0)

// Reads `text` as a deck and returns the AMReX inputs that the run would get (the lines that cannot be read: unreadableLines())
static std::string readDeck(const std::string& text) {
    const auto deck = std::filesystem::temp_directory_path() / ("test_parameters_" + std::to_string(getpid()) + ".params");
    std::ofstream(deck) << text;
    const std::string prepared = ParamParser::prepareInputs(deck.string());
    std::stringstream out;
    out << std::ifstream(prepared).rdbuf();
    ParamParser::removePreparedInputs(prepared, deck.string());
    std::filesystem::remove(deck);
    return out.str();
}

// Rejection cases: each ends in amrex::Abort (non-zero exit); tests/run_unit_tests.sh runs them and checks the message.
static void rejectionCase(const std::string& which) {
    if (which.rfind("core_", 0) == 0) {   // keys of the solver against the table of CoreParameters.cpp
        if (which == "core_range") amrex::ParmParse("tulip").add("boundary_slopes", 2);
        if (which == "core_above") amrex::ParmParse("tulip").add("cfl", 0.0);
        if (which == "core_integer") amrex::ParmParse("amr").add("max_level", 1.5);
        ParamParser::checkCoreValues();
        return;
    }
    if (which == "line") {                // a word without a value
        readDeck("[mesh]\nn_cell = 32 32\nsubcycling\n");
        ParamParser::stopOnUnreadableLines();
        return;
    }
    ParameterSet decl;
    decl.declare("a", 1.0, "a").min(0.0);
    decl.declareInt("n", 2, "n");
    decl.declareString("mode", "x", "mode", {"x", "y"});
    decl.declare("must", "no default").required();
    amrex::ParmParse pp("problem");
    pp.add("must", 1.0);
    if (which == "unknown") pp.add("aa", 1.0);
    if (which == "range") pp.add("a", -1.0);
    if (which == "integer") pp.add("n", 1.5);
    if (which == "choice") pp.add("mode", std::string("z"));
    if (which == "required") pp.remove("must");
    ProblemParams params;
    if (which == "undeclared") {   // keys in the deck, a problem without declaration
        ParamParser::loadProblemParams(params, ParameterSet());
        return;
    }
    ParamParser::loadProblemParams(params, decl);
}

int main(int argc, char* argv[]) {
    amrex::Initialize(argc, argv);
    if (argc > 2 && std::string(argv[1]) == "--reject") {
        rejectionCase(argv[2]);
        std::cout << "NOT REJECTED\n";
        amrex::Finalize();
        return 0;
    }
    {
        ParameterSet decl;
        decl.group("test");
        decl.declare("Rho_0", 1.5, "density").min(0.0);
        decl.declare("T_wind", 50.0, "temperature");
        decl.declareInt("n_bins", 2, "bins").min(1).max(8);
        decl.declareBool("use_wind", false, "wind on");
        decl.declareBool("use_disc", true, "disc on");
        decl.declareString("profile", "parker", "profile", {"parker", "isothermal"});
        decl.declare("fA", 1.0, "mixed-case declared key");
        CHECK(decl.entries().size() == 7, "seven declarations");
        CHECK(decl.find("RHO_0") != nullptr && decl.find("rho_0")->def_value == 1.5, "keys are case-insensitive, default kept");
        CHECK(decl.find("n_bins")->has_min && decl.find("n_bins")->has_max && decl.find("n_bins")->max_value == 8.0, "min / max");
        CHECK(decl.find("profile")->choices.size() == 2, "choices");
        CHECK(decl.find("nothing") == nullptr, "unknown key not found");

        // the deck: one real, one integer, a true/false Bool, and nothing else
        amrex::ParmParse pp("problem");
        pp.add("t_wind", 75.25);
        pp.add("n_bins", 4);
        pp.add("use_wind", std::string("true"));
        pp.add("fA", 0.4);      // as a command-line override keeps its spelling (the deck parser lower-cases [problem] keys)

        ProblemParams params;
        ParamParser::loadProblemParams(params, decl);

        CHECK(params.get("rho_0", -1.0) == 1.5, "omitted key takes the declared default");
        CHECK(params.get("T_WIND", -1.0) == 75.25, "deck value overrides the default (case-insensitive lookup)");
        CHECK(params.get("n_bins", -1.0) == 4.0, "integer from the deck");
        CHECK(params.get("use_wind", -1.0) == 1.0, "Bool from 'true'");
        CHECK(params.get("use_disc", -1.0) == 1.0, "Bool default");
        std::string profile;
        CHECK(amrex::ParmParse("problem").query("profile", profile) && profile == "parker", "text default added to ParmParse");
        CHECK(params.get("fa", -1.0) == 0.4, "mixed-case key given with its spelling overrides the default (no collision with it)");
        CHECK(params.count == 6, "six numeric keys stored (the text key is not)");

        // the core table: duplicates would make --help-params ambiguous
        ParameterSet core;
        registerCoreParameters(core);
        bool unique = true;
        for (size_t i = 0; i < core.entries().size(); ++i)
            for (size_t j = i + 1; j < core.entries().size(); ++j)
                if (core.entries()[i].key == core.entries()[j].key) unique = false;
        CHECK(unique, "core parameter keys are unique");
        CHECK(core.find("tulip.cfl") != nullptr && core.find("amr.n_cell")->required, "core table has tulip.cfl and a required amr.n_cell");

        // ranges: min and max include the limit, above excludes it
        ParameterSet range;
        range.declare("x", 1.0, "x").above(0.0).max(2.0);
        range.declareInt("n", 1, "n").min(0);
        auto accepted = [&](const char* key, double v) { return ParameterSet::valueError(*range.find(key), v).empty(); };
        CHECK(!accepted("x", 0.0) && accepted("x", 1.0e-300), "above excludes the limit");
        CHECK(accepted("x", 2.0) && !accepted("x", 2.1), "max includes the limit");
        CHECK(accepted("n", 0.0) && !accepted("n", -1.0), "min includes the limit");
        CHECK(!accepted("n", 0.5), "a fraction is no integer");
        CHECK(!accepted("x", std::nan("")), "NaN is in no range");

        // core keys within their ranges: an expression, one value per direction, a word for 0 / 1 (an error would stop the test here)
        amrex::ParmParse("tulip").add("cfl", std::string("1/4"));
        amrex::ParmParse("tulip").add("subcycling", std::string("true"));
        amrex::ParmParse("amr").addarr("blocking_factor", std::vector<int>{8, 16});
        ParamParser::checkCoreValues();

        // the deck reader
        const std::string inputs = readDeck("stop_time = 2.0\n[mesh]\nn_cell = 32 32   # comment\nmax_level 1\nperiodic\n[time\n[problem]\nRho_0 = 3\n");
        auto has = [&](const std::string& line) { return inputs.find("\n" + line + "\n") != std::string::npos; };
        CHECK(has("tulip.stop_time = 2.0"), "a run key without a section is written as in [time]");
        CHECK(has("amr.n_cell = 32 32"), "key = value of a section, comment removed");
        CHECK(has("amr.max_level = 1"), "key value without an equals sign");
        CHECK(has("problem.rho_0 = 3"), "[problem] key in lower case");
        const auto& bad = ParamParser::unreadableLines();
        CHECK(bad.size() == 2 && bad[0].find("line 5: periodic") != std::string::npos && bad[1].find("line 6: [time") != std::string::npos,
              "a word without a value and a header without its bracket are reported with their line numbers");
    }
    amrex::Finalize();
    if (g_failed == 0) std::cout << "test_parameters: all checks passed\n";
    return g_failed == 0 ? 0 : 1;
}
