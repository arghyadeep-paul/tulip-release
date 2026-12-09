#ifndef TULIP_PROBLEM_BODY_FORCE_SOURCE_H
#define TULIP_PROBLEM_BODY_FORCE_SOURCE_H

/**
 * @file ProblemBodyForceSource.H
 * @brief Evaluates user-defined ProblemBodyForce hook for explicit momentum/energy source deposition.
 */

#include "src/Physics/Sources/SourceTerm.H"
#include "src/Core/ProblemInterface.H"

namespace Tulip {

class ProblemBodyForceSource : public SourceTerm {
public:
    explicit ProblemBodyForceSource(const ProblemParams& params) : m_params(params) {}

    bool isStiff() const override { return false; }
    std::string name() const override { return "ProblemBodyForce"; }

    void computeSpatial(const SpeciesRegistry& registry,
                        const Real* species_rho,
                        const Vector3* species_vel,
                        const Real* species_pressure,
                        const MagneticState& mag_state,
                        MultifluidSource& source,
                        Real x, Real y, Real z,
                        Real time, Real dt) const override {
        amrex::ignore_unused(species_pressure, mag_state, dt);
        int num_sp = registry.numSpecies();
        for (int s = 0; s < num_sp; ++s) {
            Vector3 g{0.0, 0.0, 0.0};
            // Evaluate user problem-specific body acceleration vector g(x, y, z, t, s)
            ProblemBodyForce(x, y, z, time, s, g, m_params);
            if (g.x != 0.0 || g.y != 0.0 || g.z != 0.0) {
                Real rho_s = species_rho[s];
                // Deposit momentum force density S_p = rho_s * g
                source.species[s].momentum.x += rho_s * g.x;
                source.species[s].momentum.y += rho_s * g.y;
                source.species[s].momentum.z += rho_s * g.z;
                // Deposit mechanical work rate density S_E = rho_s * (u_s . g)
                source.species[s].energy     += rho_s * (species_vel[s].x * g.x +
                                                         species_vel[s].y * g.y +
                                                         species_vel[s].z * g.z);
            }
        }
    }

private:
    ProblemParams m_params;
};

} // namespace Tulip

#endif // TULIP_PROBLEM_BODY_FORCE_SOURCE_H
