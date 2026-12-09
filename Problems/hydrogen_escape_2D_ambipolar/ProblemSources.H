#ifndef TULIP_PROBLEM_SOURCES_H
#define TULIP_PROBLEM_SOURCES_H

/**
 * @file ProblemSources.H
 * @brief Source term of the problem: the forces of the rotating frame of the orbit (planet gravity, star gravity, centrifugal,
 *        Coriolis). The microphysics (reactions, photoionization, cooling, collisions) comes from hydrogen_ambipolar.chem.
 */

#include "src/Core/MultifluidState.H"
#include "src/Physics/Sources/SourceTerm.H"
#include <algorithm>
#include <cmath>

namespace Tulip {

/**
 * @class OrbitalForcesSource
 * @brief Gravitational, centrifugal, and Coriolis forces in the planet's
 * corotating frame.
 */
class OrbitalForcesSource : public SourceTerm {
public:
  OrbitalForcesSource(Real M_star_over_M_p, Real R_orbit, Real Omega,
                      Real r_soft = 0.05)
      : m_M_ratio(M_star_over_M_p), m_R_orbit(R_orbit), m_Omega(Omega),
        m_r_soft(r_soft) {}

  bool isStiff() const override { return false; }
  std::string name() const override { return "OrbitalForcesSource"; }

  AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
  computeSpatial(const SpeciesRegistry &registry, const Real *species_rho,
                 const Vector3 *species_vel, const Real *species_pressure,
                 const MagneticState &mag_state, MultifluidSource &source,
                 Real x, Real y, Real z, Real time, Real dt) const override {
    amrex::ignore_unused(species_pressure, mag_state, time, dt);
    int num_sp = registry.numSpecies();

    // 1. Planetary gravity: planet at (0, 0, 0) with G*Mp = 1.0 in code units
    Real r2_p = x * x + y * y + z * z + m_r_soft * m_r_soft;
    Real r3_p = r2_p * std::sqrt(r2_p);
    Vector3 g_p{-x / r3_p, -y / r3_p, -z / r3_p};

    // 2. Stellar gravity: star located at (-R_orbit, 0, 0)
    Real dx_s = x + m_R_orbit;
    Real dy_s = y;
    Real dz_s = z;
    Real r2_s = dx_s * dx_s + dy_s * dy_s + dz_s * dz_s + 1.0e-12;
    Real r3_s = r2_s * std::sqrt(r2_s);
    Real G_Mstar = m_M_ratio;
    Vector3 g_s{-G_Mstar * dx_s / r3_s, -G_Mstar * dy_s / r3_s,
                -G_Mstar * dz_s / r3_s};

    // 3. Centrifugal force about the star (Gillet et al. 2025, Sect. 2.1: R is the position relative to the star and
    // Omega = sqrt(G M_star / a^3)); with this Omega the star's gravity and the centrifugal force cancel at the planet
    Vector3 F_cent{m_Omega * m_Omega * (x + m_R_orbit), m_Omega * m_Omega * y, 0.0};

    // Total frame acceleration (independent of fluid velocity)
    Vector3 a_frame{g_p.x + g_s.x + F_cent.x, g_p.y + g_s.y + F_cent.y,
                    g_p.z + g_s.z + F_cent.z};

    for (int s = 0; s < num_sp; ++s) {
      Real rho_s = species_rho[s];
      Vector3 u_s = species_vel[s];

      // 4. Coriolis force: F_cor = -2 * (Omega x u) = (+2*Omega*u_y,
      // -2*Omega*u_x, 0)
      Vector3 F_cor{2.0 * m_Omega * u_s.y, -2.0 * m_Omega * u_s.x, 0.0};

      Vector3 a_tot{a_frame.x + F_cor.x, a_frame.y + F_cor.y,
                    a_frame.z + F_cor.z};

      source.species[s].mass = 0.0;
      source.species[s].momentum.x = rho_s * a_tot.x;
      source.species[s].momentum.y = rho_s * a_tot.y;
      source.species[s].momentum.z = rho_s * a_tot.z;

      // Coriolis force does identically zero work (u . F_cor = 0)
      source.species[s].energy =
          rho_s * (u_s.x * a_frame.x + u_s.y * a_frame.y + u_s.z * a_frame.z);
    }
  }

private:
  // Orbital parameters (code units, from HydrogenSetup.H)
  Real m_M_ratio;   // G M_star (G M_p = 1)
  Real m_R_orbit;   // a / R_p
  Real m_Omega;     // sqrt(G M_star / a^3)
  Real m_r_soft;    // softening radius of the planet's point mass (inside the planet only)
};

} // namespace Tulip

#endif // TULIP_PROBLEM_SOURCES_H
