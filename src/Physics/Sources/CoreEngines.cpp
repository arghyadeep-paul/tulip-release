/**
 * @file CoreEngines.cpp
 * @brief Registration of the built-in engines (EngineRegistry.H). A problem switches them on in ProblemSetupPhysics, by name
 *        (config.enableEngine("collisions")) or with the equivalent flag (config.enable_collisional_coupling = true).
 */

#include "src/Physics/Sources/EngineRegistry.H"
#include "src/Physics/Sources/MultiFluidCollisionEngine.H"
#include "src/Physics/Sources/MultiFluidReactionEngine.H"
#include "src/Physics/Sources/OpticallyThinCoolingEngine.H"
#include "src/Physics/Sources/PhotoionizationEngine.H"
#include "src/Physics/Sources/ProblemBodyForceSource.H"
#include "src/Physics/Radiation/PhotoChemistry.H"

namespace Tulip {

TULIP_REGISTER_ENGINE(collisions,
                      "momentum drag and thermal relaxation between the species (rate: ProblemCollisionRate)",
                      (Hook::CollisionRate), (),
                      [](EngineContext& ctx) -> std::shared_ptr<SourceTerm> {
                          return std::make_shared<MultiFluidCollisionEngine>(ctx.params);
                      })

TULIP_REGISTER_ENGINE(photoionization,
                      "multi-frequency photoionization and photo-heating, ray transport on the AMR grid (setup: ProblemSetupPhotoionization)",
                      (Hook::SetupPhotoionization), (Hook::PhotoelectronOutcome, Hook::PhotoInflowFlux),
                      [](EngineContext& ctx) -> std::shared_ptr<SourceTerm> {
                          auto chem = std::make_shared<PhotoChemistry>();
                          ProblemSetupPhotoionization(*chem, ctx.params);
                          chem->finalize(ctx.registry);
                          return std::make_shared<PhotoionizationEngine>(chem, ctx.params);
                      })

TULIP_REGISTER_ENGINE(cooling,
                      "optically thin radiative cooling loss (ProblemRadiativeCooling)",
                      (Hook::RadiativeCooling), (),
                      [](EngineContext& ctx) -> std::shared_ptr<SourceTerm> {
                          return std::make_shared<OpticallyThinCoolingEngine>(ctx.params);
                      })

TULIP_REGISTER_ENGINE(reactions,
                      "reaction network of the problem (ProblemSetupReactions, ProblemReactionRate or ProblemReactionRates)",
                      (Hook::SetupReactions, Hook::ReactionRate), (),
                      [](EngineContext& ctx) -> std::shared_ptr<SourceTerm> {
                          auto network = std::make_shared<ReactionNetwork>();
                          ProblemSetupReactions(*network, ctx.registry, ctx.params);
                          network->validate(ctx.registry);
                          ctx.num_reactions = network->size();
                          return std::make_shared<MultiFluidReactionEngine>(network, ctx.params);
                      })

TULIP_REGISTER_ENGINE(body_force,
                      "gravity and other body forces, momentum and work (ProblemBodyForce)",
                      (Hook::BodyForce), (),
                      [](EngineContext& ctx) -> std::shared_ptr<SourceTerm> {
                          return std::make_shared<ProblemBodyForceSource>(ctx.params);
                      })

} // namespace Tulip
