#ifndef TULIP_CORIOLIS_SOURCE_H
#define TULIP_CORIOLIS_SOURCE_H

/**
 * @file CoriolisSource.H
 * @brief Coriolis force of a rotating frame, -2 rho_s Omega x u_s on every species (explicit, non-stiff).
 *
 * A frame that rotates with the constant angular velocity Omega adds two inertial forces per unit mass: the centrifugal force
 * -Omega x (Omega x r), which depends on the position only, and the Coriolis force -2 Omega x u, which depends on the velocity. The
 * centrifugal force belongs in the potential of the frame (ProblemBodyForce, together with gravity and the tidal force: the Roche
 * potential); the Coriolis force cannot go there, because ProblemBodyForce depends on position and time only. This source adds it:
 *
 *     S_m,s = -2 rho_s Omega x u_s = 2 rho_s u_s x Omega,      S_E,s = u_s . S_m,s = 0
 *
 * (no work: the force is perpendicular to the velocity of its own species). A problem registers it in ProblemSetupSources,
 *
 *     sm.addSource(std::make_shared<Tulip::CoriolisSource>(Vector3{0.0, 0.0, Omega}));
 *
 * with Omega in code units (1 / t0). An optional switch-on time t_on and ramp duration t_ramp multiply Omega by a smoothstep weight
 * (0 before t_on, 1 after t_on + t_ramp), for a frame that is started from rest; the default is the full force from the start.
 *
 * With tulip.pressure_split the force is a species force (isSpeciesForce): the fluid step gives the mass-weighted sum to every
 * species, the stiff half steps the remainder. The remainder is zero for species that move together; it is the Coriolis force of
 * the relative velocity otherwise.
 */

#include "src/Physics/Sources/SourceTerm.H"

#include <limits>
#include <string>

namespace Tulip {

class CoriolisSource : public SourceTerm {
public:
    /**
     * @param omega  angular velocity of the frame [code units, 1 / t0].
     * @param t_on   time at which the force is switched on [code units] (default: always on).
     * @param t_ramp duration of the smoothstep ramp after t_on [code units] (0: a step at t_on).
     */
    explicit CoriolisSource(const Vector3& omega, Real t_on = std::numeric_limits<Real>::lowest(), Real t_ramp = 0.0)
        : m_omega(omega), m_t_on(t_on), m_t_ramp(t_ramp) {}

    bool isStiff() const override { return false; }
    std::string name() const override { return "Coriolis"; }

    /// Smoothstep weight of the switch-on at time t: 0 before t_on, 1 after t_on + t_ramp
    Real weight(Real t) const {
        if (t < m_t_on) return 0.0;
        if (!(m_t_ramp > 0.0) || t >= m_t_on + m_t_ramp) return 1.0;
        const Real xi = (t - m_t_on) / m_t_ramp;
        return xi * xi * (3.0 - 2.0 * xi);
    }

    void compute(const SpeciesRegistry& registry, const Real* species_rho, const Vector3* species_vel,
                 const Real* species_pressure, const MagneticState& mag_state, MultifluidSource& source, Real time,
                 Real dt) const override {
        amrex::ignore_unused(species_pressure, mag_state, dt);
        const Real f = weight(time);
        if (f == 0.0) return;
        const Real ox = 2.0 * f * m_omega.x, oy = 2.0 * f * m_omega.y, oz = 2.0 * f * m_omega.z;
        for (int s = 0; s < registry.numSpecies(); ++s) {
            const Vector3& u = species_vel[s];
            const Real r = species_rho[s];
            // 2 rho u x Omega
            source.species[s].momentum.x += r * (u.y * oz - u.z * oy);
            source.species[s].momentum.y += r * (u.z * ox - u.x * oz);
            source.species[s].momentum.z += r * (u.x * oy - u.y * ox);
        }
    }

private:
    Vector3 m_omega;
    Real m_t_on;
    Real m_t_ramp;
};

} // namespace Tulip

#endif // TULIP_CORIOLIS_SOURCE_H
