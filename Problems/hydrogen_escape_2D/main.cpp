/**
 * @file main.cpp
 * @brief Application entry point for Tulip generic multi-fluid MHD solver.
 * 
 * Initializes AMReX environment, parses command-line parameters (`stop_time`, `max_step`),
 * instantiates `AmrMultifluidSolver`, executes initial mesh build and time integration loop,
 * and finalizes AMReX execution environment cleanly.
 */

#include <AMReX.H>
#include <AMReX_ParmParse.H>
// The headers of TULIP in angle brackets: they are searched along the include path, where the problem directory comes before
// the TULIP root, as for every other source file. With quotes this file, which lies in the root, would find the core header
// next to itself even where the problem overrides it (Problems/<p>/src/...), and build the solver object with the layout of
// the core class while the solver's code uses the problem's: a crash when the solver is destroyed at the end of the run.
#include <src/Numerics/AmrMultifluidSolver.H>
#include <src/Core/ParamParser.H>
#include <src/Core/ParameterSet.H>
#include <src/Numerics/GridLayout.H>
#include <src/Core/ProblemInterface.H>
#include <cctype>
#include <climits>
#include <fstream>
#include <filesystem>
#include <cstdlib>
#include <iostream>
#include <string>

/// Text of --help, also printed after a wrong option
static const char* const usage =
    "Usage: tulip [deck] [options] [key=value ...]\n"
    "  deck             parameter file; without it, tulip.params of the current directory\n"
    "  key=value        takes precedence over the deck, e.g. tulip.cfl=0.3 amr.max_level=1 problem.<key>=2 stop_time=0.1\n"
    "Options:\n"
    "  --check          read the deck, build the physics and stop: no grid is created and no step is taken\n"
    "  --grid-layout N  print the grids at t = 0 and their distribution over N ranks, and stop\n"
    "  --help-params    list every key of the deck and stop\n"
    "  --help, -h       print this text and stop\n";

/// Message of a wrong command line; returns the exit code of the run
static int usageError(const std::string& what) {
    std::cerr << "Tulip: " << what << "\n" << usage;
    return 2;
}

/// Writes the effective configuration to tulip_used.inputs (AMReX inputs format, usable as a deck): every ParmParse entry as
/// the run read it (deck, command line, defaults that the problem declared), then the core defaults that the deck did not set.
static void writeUsedInputs() {
    if (!amrex::ParallelDescriptor::IOProcessor()) return;
    std::ofstream out("tulip_used.inputs");
    if (!out) return;
    out << "# Effective configuration of this run (written by TULIP at start-up).\n"
           "# First the entries as read, then the core defaults that were not set.\n";
    amrex::ParmParse::prettyPrintTable(out);
    Tulip::ParameterSet core;
    Tulip::registerCoreParameters(core);
    out << "\n# Core keys not set by the deck, at their default:\n";
    for (const auto& e : core.entries()) {
        const auto dot = e.key.find('.');
        const std::string ns = (dot == std::string::npos) ? std::string() : e.key.substr(0, dot);
        const std::string name = (dot == std::string::npos) ? e.key : e.key.substr(dot + 1);
        amrex::ParmParse pp(ns);
        if (!pp.contains(name) && !e.required) out << "# " << e.key << " = " << e.def_text << "\n";
    }
}

/**
 * @brief Main function driving execution of Tulip simulation.
 * @param argc Argument count
 * @param argv Argument vector
 * @return 0 on successful execution
 */
int main(int argc, char* argv[]) {
    // Options of TULIP itself (not AMReX): removed from the argument list before AMReX sees it
    //   --help, -h      the text above
    //   --help-params   list every key of the deck (core table and the keys the problem declares) and exit
    //   --check         read the deck, build the physics and stop: unknown keys, bad values and missing hooks are reported
    //                   without creating a grid or stepping
    //   --grid-layout N the grids that the deck creates at t = 0 and their load balance on N ranks, without allocating the state
    // Any other argument that looks like an option stops the run: AMReX would take it as a further value of the key before it, and
    // a misspelt --check would start the simulation. What follows a "--" is not read, here as in AMReX.
    bool opt_help_params = false, opt_check = false;
    int opt_layout = 0;
    {
        int n = 1;
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i], before = argv[i - 1];
            const bool is_value = (i > 1 && !before.empty() && before.back() == '=');   // "key = -x" in separate words
            if (a == "--") {
                while (i < argc) argv[n++] = argv[i++];
                break;
            }
            if (a == "--help" || a == "-h") { std::cout << usage; return 0; }
            else if (a == "--help-params") opt_help_params = true;
            else if (a == "--check") opt_check = true;
            else if (a == "--grid-layout") {
                const std::string ranks = (i + 1 < argc) ? argv[++i] : "";
                char* end = nullptr;
                const long value = std::strtol(ranks.c_str(), &end, 10);
                if (ranks.empty() || *end != '\0' || value < 1 || value > INT_MAX) {
                    return usageError("--grid-layout needs the number of ranks, a positive integer" + (ranks.empty() ? std::string() : ", not '" + ranks + "'"));
                }
                opt_layout = static_cast<int>(value);
            }
            else if (!is_value && a.size() > 1 && a[0] == '-' && (a[1] == '-' || std::isalpha(static_cast<unsigned char>(a[1])))) {
                return usageError("unknown option " + a);
            }
            else argv[n++] = argv[i];
        }
        argc = n;
        argv[argc] = nullptr;
    }
    if (opt_help_params) {
        Tulip::ParameterSet core, prob;
        Tulip::registerCoreParameters(core);
        Tulip::ProblemDeclareParameters(prob);
        std::cout << "Keys of the core (deck sections map to the namespaces shown; see src/Core/CoreParameters.cpp):\n";
        core.print(std::cout);
        std::cout << "\n\nKeys of the problem ([problem] section of the deck, problem.<key> as ParmParse key):\n";
        if (prob.empty()) std::cout << "  (this problem declares none: ProblemDeclareParameters is not implemented)\n";
        else prob.print(std::cout, "problem.");
        return 0;
    }

    std::string original_input = "";
    std::string prepared_input = "";

    if (argc > 1) {
        original_input = argv[1];
        prepared_input = Tulip::ParamParser::prepareInputs(original_input);
        argv[1] = const_cast<char*>(prepared_input.c_str());
    } else if (std::filesystem::exists("tulip.params")) {
        original_input = "tulip.params";
        prepared_input = Tulip::ParamParser::prepareInputs(original_input);
    }

    int effective_argc = argc;
    char** effective_argv = argv;
    char* synthetic_argv[3] = { argv[0], const_cast<char*>(prepared_input.c_str()), nullptr };
    if (argc == 1 && !prepared_input.empty()) {
        effective_argc = 2;
        effective_argv = synthetic_argv;
    }

    // 1. Initialize AMReX MPI/GPU runtime environment (reads the prepared inputs file).
    // GPU builds: the stiff (CVODE) integration, the non-stiff sources and the radiation diagnostics run cell loops on the
    // host, so the state must be host-accessible: the AMReX arena is put in managed (unified) memory. These parts then run
    // at host speed; the flux, update and transport kernels run on the device.
    auto parm_parse_defaults = []() {
#if defined(AMREX_USE_GPU)
        amrex::ParmParse pp("amrex");
        bool managed = true;
        if (pp.query("the_arena_is_managed", managed) && !managed) {
            std::cerr << "Tulip: amrex.the_arena_is_managed = 0 is not supported in GPU builds (host loops of the stiff and "
                         "non-stiff sources read the state)\n";
            std::exit(1);
        }
        pp.add("the_arena_is_managed", 1);
#endif
    };
#ifdef AMREX_USE_MPI
    amrex::Initialize(effective_argc, effective_argv, true, MPI_COMM_WORLD, parm_parse_defaults);
#else
    amrex::Initialize(effective_argc, effective_argv, true, 0, parm_parse_defaults);   // serial build: AMReX's MPI_Comm is an int
#endif
    Tulip::ParamParser::removePreparedInputs(prepared_input, original_input);
    Tulip::ParamParser::stopOnUnreadableLines();

    {
        Tulip::Real stop_time = 0.5;
        int max_step = 100;

        // 2. Stop time and step limit: tulip.stop_time / tulip.max_step (the [time] section of the deck, or the same keys without a
        //    section); the root names stop_time / max_step (command line, AMReX inputs files) take precedence, so
        //    `./tulip deck.params stop_time=2` overrides the deck
        amrex::ParmParse pp_tulip("tulip");
        pp_tulip.query("stop_time", stop_time);
        pp_tulip.query("max_step", max_step);
        amrex::ParmParse pp;
        pp.query("stop_time", stop_time);
        pp.query("max_step", max_step);

        amrex::Print() << "========================================================\n"
                       << "      Tulip: Generic Multifluid MHD AMReX Solver        \n"
                       << "========================================================\n"
                       << " Configuration File: " << (original_input.empty() ? "[none]" : original_input) << "\n"
                       << " Maximum Step: " << max_step << "\n"
                       << " Target Time:  " << stop_time << "\n"
                       << "========================================================\n";

        // 3. Instantiate AmrMultifluidSolver object (reads the deck, builds species and sources, rejects unknown keys)
        Tulip::AmrMultifluidSolver solver;
        writeUsedInputs();
        if (opt_layout > 0) {
            Tulip::gridLayoutReport(opt_layout);
        } else if (opt_check) {
            amrex::Print() << "TULIP --check: the deck was read, the physics was built and no unknown key was found. "
                              "No grid was created and no step was taken.\n";
        } else {
            // 4. Initialize AMR grid hierarchy and initial problem states
            solver.initSimulation();

            // 5. Evolve simulation time integration loop
            solver.evolve(stop_time, max_step);

            amrex::Print() << "Tulip simulation completed successfully.\n";
        }
    }

    // 6. Finalize AMReX environment
    amrex::Finalize();
    return 0;
}

