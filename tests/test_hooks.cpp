/**
 * @file test_hooks.cpp
 * @brief Detection of the weak default hooks (HookRegistry.H).
 *
 *  1. A hook that the test does not define runs its weak default, which records itself.
 *  2. A hook that the test defines (strong definition) does not record anything.
 *  3. Every hook has a name, a signature and a description of its default.
 */

#include <AMReX.H>

#include "src/Core/ProblemInterface.H"
#include "src/Core/HookRegistry.H"

#include <cstring>
#include <iostream>

using namespace Tulip;

static int g_failed = 0;
#define CHECK(cond, msg) do { if (!(cond)) { std::cerr << "  [FAIL] " << msg << " (line " << __LINE__ << ")\n"; ++g_failed; } } while (0)

namespace Tulip {
// the problem of this test implements the cooling hook only
Real ProblemRadiativeCooling(const Real*, const Real*, Real, Real, const ProblemParams&) { return 7.0; }
}

int main(int argc, char* argv[]) {
    amrex::Initialize(argc, argv);
    {
        ProblemParams params;
        const Vector3 u{0.0, 0.0, 0.0};
        ElectronCellState cell;
        Real rho[2] = {1.0, 1.0}, T[2] = {1.0, 1.0};

        CHECK(!defaultHookCalled(Hook::CollisionRate) && !defaultHookCalled(Hook::RadiativeCooling) &&
              !defaultHookCalled(Hook::ReactionRate), "no default has run yet");

        const Real nu = ProblemCollisionRate(0, 1, 1.0, 1.0, u, u, 1.0, 1.0, 1.0, params);
        CHECK(nu == 0.0 && defaultHookCalled(Hook::CollisionRate), "the default collision hook ran and recorded itself");

        const Real lambda = ProblemRadiativeCooling(rho, T, 1.0, 0.0, params);
        CHECK(lambda == 7.0 && !defaultHookCalled(Hook::RadiativeCooling), "the strong cooling hook ran and recorded nothing");

        ProblemReactionRate(0, cell, params);
        CHECK(defaultHookCalled(Hook::ReactionRate), "the default reaction-rate hook recorded itself");

        // the default of the batched hook forwards to the per-reaction hook
        Real batch[3] = {-1.0, -1.0, -1.0};
        ProblemReactionRates(3, cell, params, batch);
        CHECK(batch[0] == 0.0 && batch[1] == 0.0 && batch[2] == 0.0, "the default batched hook gives the per-reaction values");

        SpeciesPrimitiveState prim;
        MagneticState mag;
        ProblemInitCell(0.0, 0.0, 0.0, 0, prim, mag, params);
        CHECK(defaultHookCalled(Hook::InitCell) && prim.rho == 1.0, "the default initial-condition hook recorded itself");

        for (int h = 0; h < static_cast<int>(Hook::Count); ++h) {
            const HookInfo& hi = hookInfo(static_cast<Hook>(h));
            CHECK(hi.name && std::strncmp(hi.name, "Problem", 7) == 0 && hi.signature && std::strlen(hi.signature) > 20 &&
                  hi.default_behaviour && std::strlen(hi.default_behaviour) > 3, "hook table entry " << h << " is complete");
        }
    }
    amrex::Finalize();
    if (g_failed == 0) std::cout << "test_hooks: all checks passed\n";
    return g_failed == 0 ? 0 : 1;
}
