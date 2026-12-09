/**
 * @file test_engine_registry.cpp
 * @brief EngineRegistry.H: an engine registers itself, a problem enables it by name, the order of the engines is fixed.
 *
 *  1. A registered engine is found by its id and builds a SourceTerm from the context.
 *  2. PhysicsConfig::enabledEngines: the built-in aliases (flags) come first in a fixed order, then the engines enabled by name in the
 *     order of enableEngine; duplicates are removed.
 *  3. The declared hooks are kept.
 * A duplicate id stops the program (`test_engine_registry --reject duplicate`, run by tests/run_unit_tests.sh).
 */

#include <AMReX.H>

#include "src/Physics/Sources/EngineRegistry.H"

#include <iostream>

using namespace Tulip;

static int g_failed = 0;
#define CHECK(cond, msg) do { if (!(cond)) { std::cerr << "  [FAIL] " << msg << " (line " << __LINE__ << ")\n"; ++g_failed; } } while (0)

namespace {
class ToyEngine : public SourceTerm {
public:
    explicit ToyEngine(Real k) : m_k(k) {}
    bool isStiff() const override { return true; }
    std::string name() const override { return "ToyEngine"; }
    Real k() const { return m_k; }
private:
    Real m_k;
};
}

TULIP_REGISTER_ENGINE(toy_a, "a test engine", (Hook::CollisionRate), (Hook::PhotoInflowFlux, Hook::EnergyRouting),
                      [](EngineContext& ctx) -> std::shared_ptr<SourceTerm> { return std::make_shared<ToyEngine>(ctx.params.get("k", 3.0)); })
TULIP_REGISTER_ENGINE(toy_b, "another test engine", (), (),
                      [](EngineContext&) -> std::shared_ptr<SourceTerm> { return std::make_shared<ToyEngine>(1.0); })

int main(int argc, char* argv[]) {
    amrex::Initialize(argc, argv);
    if (argc > 2 && std::string(argv[1]) == "--reject") {
        EngineRegistry::instance().add(EngineInfo{"toy_a", "duplicate", {}, {}, nullptr});
        std::cout << "NOT REJECTED\n";
        amrex::Finalize();
        return 0;
    }
    {
        const EngineRegistry& reg = EngineRegistry::instance();
        const EngineInfo* a = reg.find("toy_a");
        CHECK(a != nullptr && reg.find("toy_b") != nullptr && reg.find("nothing") == nullptr, "registered engines are found by id");
        CHECK(a->required_hooks.size() == 1 && a->required_hooks[0] == Hook::CollisionRate, "required hooks are kept");
        CHECK(a->optional_hooks.size() == 2 && a->optional_hooks[1] == Hook::EnergyRouting, "optional hooks are kept");
        CHECK(reg.find("toy_b")->required_hooks.empty(), "an engine can need no hook");

        PhysicsConfig cfg;
        SpeciesRegistry species;
        ProblemParams params;
        params.set("k", 7.5);
        EngineContext ctx{cfg, species, params};
        std::shared_ptr<SourceTerm> built = a->make(ctx);
        auto* toy = dynamic_cast<ToyEngine*>(built.get());
        CHECK(toy != nullptr && toy->k() == 7.5 && built->isStiff(), "the factory builds the engine from the context (parameters)");

        // the order: built-in aliases first in a fixed order, then by name in the order of enableEngine
        cfg.enableEngine("toy_b");
        cfg.has_body_force = true;
        cfg.enable_radiative_cooling = true;
        cfg.enableEngine("toy_a");
        cfg.enableEngine("toy_b");   // duplicate
        cfg.enableEngine("cooling");   // already on through its flag
        const std::vector<std::string> on = cfg.enabledEngines();
        CHECK(on.size() == 4 && on[0] == "cooling" && on[1] == "body_force" && on[2] == "toy_b" && on[3] == "toy_a",
              "order: cooling, body_force (flags), then toy_b, toy_a (by name); duplicates removed");
        PhysicsConfig empty;
        CHECK(empty.enabledEngines().empty(), "nothing is on by default");
    }
    amrex::Finalize();
    if (g_failed == 0) std::cout << "test_engine_registry: all checks passed\n";
    return g_failed == 0 ? 0 : 1;
}
