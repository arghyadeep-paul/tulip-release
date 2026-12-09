#ifndef TULIP_GRAVITY_SOURCE_H
#define TULIP_GRAVITY_SOURCE_H

/**
 * @file GravitySource.H
 * @brief Uniform gravitational acceleration (deck key tulip.gravity = gx gy gz).
 *
 * Momentum source \f$ \mathbf{S}_{\rho \mathbf{u}, s} = \rho_s \mathbf{g} \f$ and work
 * \f$ S_{E, s} = \rho_s \mathbf{u}_s \cdot \mathbf{g} \f$ for every species. Position- or species-dependent accelerations
 * (point masses, rotating frames) are given by the problem hook ProblemBodyForce.
 */

#include "src/Physics/Sources/SourceTerm.H"

namespace Tulip {

class GravitySource : public SourceTerm {
public:
    /// @param g Gravitational acceleration vector (g_x, g_y, g_z), code units
    explicit GravitySource(Vector3 g) : m_g(g) {}

    bool isStiff() const override { return false; }
    std::string name() const override { return "GravitySource"; }

    /// Momentum force rho_s g and work rate rho_s (u_s . g) for all species
    void compute(const SpeciesRegistry& registry, const Real* species_rho, const Vector3* species_vel,
                 const Real* species_pressure, const MagneticState& mag_state, MultifluidSource& source,
                 Real time, Real dt) const override {
        amrex::ignore_unused(species_pressure, mag_state, time, dt);
        const int num_sp = registry.numSpecies();
        for (int s = 0; s < num_sp; ++s) {
            source.species[s].momentum.x = species_rho[s] * m_g.x;
            source.species[s].momentum.y = species_rho[s] * m_g.y;
            source.species[s].momentum.z = species_rho[s] * m_g.z;
            source.species[s].energy = species_rho[s] * (species_vel[s].x * m_g.x + species_vel[s].y * m_g.y +
                                                         species_vel[s].z * m_g.z);
        }
    }

private:
    Vector3 m_g{0.0, 0.0, 0.0}; ///< uniform acceleration
};

} // namespace Tulip

#endif // TULIP_GRAVITY_SOURCE_H
