#include "src/Core/ProblemInterface.H"

namespace Tulip {

void ProblemSetupPhysics(PhysicsConfig& config) {
    // Brio-Wu problem uses gamma = 2.0
    config.addSpecies("plasma", 1.0, 1.0, 2.0);
}

} // namespace Tulip
