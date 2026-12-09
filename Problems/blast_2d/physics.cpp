#include "src/Core/ProblemInterface.H"

namespace Tulip {

void ProblemSetupPhysics(PhysicsConfig& config) {
    config.addSpecies("plasma", 1.0, 1.0, 5.0 / 3.0);
}

} // namespace Tulip
