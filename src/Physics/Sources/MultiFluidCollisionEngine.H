#ifndef TULIP_MULTI_FLUID_COLLISION_ENGINE_H
#define TULIP_MULTI_FLUID_COLLISION_ENGINE_H

/**
 * @file MultiFluidCollisionEngine.H
 * @brief General-purpose, unit-agnostic, N-species collisional momentum drag and thermal relaxation engine.
 *
 * Implements universal pairwise inter-species collisions between all pairs (s, s') with:
 * 1. Exact Newton's 3rd Law momentum conservation: sum_s R_ss' = 0
 * 2. Positivity of frictional heating: Q_fric = R_ss' . (u_s' - u_s) >= 0
 * 3. Exact machine-precision total energy conservation: sum_s dot(E)_s = 0
 * 4. Stiff integration via SUNDIALS CVODE without hydrodynamic CFL reduction.
 *
 * References:
 *   Burgers (1969), Flow Equations for Composite Gases, Academic Press; Schunk (1977), Rev. Geophys. Space Phys. 15, 429;
 *     Schunk & Nagy (2009), Ionospheres, 2nd ed., Cambridge, Ch. 4: momentum and energy exchange of drifting
 *     Maxwellians.
 *   Draine (1986), MNRAS 220, 133: the effective collision speed v_rel = [|du|^2 + (8/pi)(T_1/m_1 + T_2/m_2)]^(1/2).
 */

#include "src/Physics/Sources/SourceTerm.H"
#include "src/Core/ProblemInterface.H"
#include "src/Core/ProblemParams.H"
#include <algorithm>
#include <array>
#include <cmath>

namespace Tulip {

/**
 * @class MultiFluidCollisionEngine
 * @brief Universal multi-species collision engine integrated via SUNDIALS CVODE.
 */
class MultiFluidCollisionEngine : public SourceTerm {
public:
    explicit MultiFluidCollisionEngine(ProblemParams params = ProblemParams())
        : m_params(std::move(params)) {}

    bool isStiff() const override { return true; }
    std::string name() const override { return "MultiFluidCollisionEngine"; }

    /**
     * @brief Checks if at least one pair of species is present (positive density) and can collide.
     */
    bool isActive(const SpeciesRegistry& registry, const Real* y) const override {
        int num_sp = registry.numSpecies();
        if (num_sp < 2) return false;
        StateVectorView state(y, num_sp);
        int active_species_count = 0;
        for (int s = 0; s < num_sp; ++s) {
            if (state.getSpeciesConserved(s).rho > 0.0) {
                active_species_count++;
                if (active_species_count >= 2) return true;
            }
        }
        return false;
    }

    /**
     * @brief Evaluates pairwise momentum drag, frictional heating, and thermal relaxation into dydt.
     */
    void computeRHS(
        const SpeciesRegistry& registry,
        const Real* y,
        Real* dydt,
        Real time) const override
    {
        amrex::ignore_unused(time);
        int num_sp = registry.numSpecies();
        if (num_sp < 2) return;

        StateVectorView state(y, num_sp);

        // Cache per-species primitive states
        struct SpeciesInfo {
            Real rho;
            Vector3 u;
            Real p;
            Real T;
            Real m;
            Real gamma;
        };
        // fixed-size cache (no heap allocation per right-hand-side evaluation)
        AMREX_ASSERT(num_sp <= kMaxSpecies);
        std::array<SpeciesInfo, kMaxSpecies> sp_info;

        for (int s = 0; s < num_sp; ++s) {
            const auto& sp = registry.getSpecies(s);
            SpeciesPrimitiveState prim = state.getSpeciesPrimitive(s, registry);
            Real T = state.getSpeciesTemperature(s, registry);
            Real mass = sp.mass;
            Real gamma = sp.eos ? sp.eos->gamma() : (5.0 / 3.0);
            Vector3 u{prim.vx, prim.vy, prim.vz};

            sp_info[s] = {prim.rho, u, prim.pressure, T, mass, gamma};
        }

        // Pairwise summation over all unique pairs 0 <= s1 < s2 < num_sp
        for (int s1 = 0; s1 < num_sp; ++s1) {
            const auto& sp1 = sp_info[s1];
            // A vacuum species does not collide
            if (!(sp1.rho > 0.0)) continue;

            for (int s2 = s1 + 1; s2 < num_sp; ++s2) {
                const auto& sp2 = sp_info[s2];
                if (!(sp2.rho > 0.0)) continue;

                // Relative bulk velocity vector: Delta u = u_2 - u_1
                Vector3 du{sp2.u.x - sp1.u.x, sp2.u.y - sp1.u.y, sp2.u.z - sp1.u.z};
                Real du2 = du.x * du.x + du.y * du.y + du.z * du.z;

                // Mean relative thermal speed: v_th^2 = (8 / pi) * (k_B T1 / m1 + k_B T2 / m2), T the temperature of the fluid
                // (not p / rho: the fluid of equal_e_i_temp also holds the pressure of its electrons)
                Real v_th2 = (8.0 / M_PI) * (sp1.T / sp1.m + sp2.T / sp2.m);
                // Total effective collision speed accounting for both bulk drift and thermal motions
                Real v_rel = std::sqrt(du2 + v_th2);

                // Query the problem-specific hook for collision frequency nu_12 [s^-1]
                Real nu = ProblemCollisionRate(s1, s2, sp1.rho, sp2.rho,
                                               sp1.u, sp2.u, sp1.T, sp2.T,
                                               v_rel, m_params);
                if (nu <= 0.0) continue;

                // Reduced mass density: mu_rho = (rho1 * rho2) / (rho1 + rho2)
                Real mu_rho = (sp1.rho * sp2.rho) / (sp1.rho + sp2.rho);

                // Symmetric momentum drag force vector: R_12 = nu * mu_rho * (u2 - u1)
                Vector3 R_12{nu * mu_rho * du.x, nu * mu_rho * du.y, nu * mu_rho * du.z};

                // Frictional kinetic dissipation into thermal heat: Q_fric = R_12 . (u2 - u1) >= 0
                Real Q_fric = R_12.x * du.x + R_12.y * du.y + R_12.z * du.z;

                // Frictional heating partition by atomic mass ratio: f1 + f2 == 1.0
                Real f1 = sp2.m / (sp1.m + sp2.m);
                Real f2 = sp1.m / (sp1.m + sp2.m);

                // Inter-species thermal relaxation (energy equation of Burgers 1969; Schunk & Nagy 2009, Eq. 4.86):
                // Q_relax = 3 rho_1 nu_12 / (m1 + m2) * k_B (T2 - T1), with rho_1 nu_12 = nu * mu_rho (k_B = 1)
                Real Q_relax = 3.0 * nu * mu_rho / (sp1.m + sp2.m) * (sp2.T - sp1.T);

                // Mechanical drag work performed on species 1 and species 2:
                // W1 = u1 . R_12
                // W2 = - u2 . R_12
                Real W1 = sp1.u.x * R_12.x + sp1.u.y * R_12.y + sp1.u.z * R_12.z;
                Real W2 = -(sp2.u.x * R_12.x + sp2.u.y * R_12.y + sp2.u.z * R_12.z);

                // Net energy rates of change:
                // dot(E1) = W1 + Q_relax + f1 * Q_fric
                // dot(E2) = W2 - Q_relax + f2 * Q_fric
                // Note: dot(E1) + dot(E2) = W1 + W2 + (f1 + f2) * Q_fric = - (u2 - u1) . R_12 + Q_fric = 0 (exact machine precision)
                Real dot_E1 = W1 + Q_relax + f1 * Q_fric;
                Real dot_E2 = W2 - Q_relax + f2 * Q_fric;

                // Assemble into dydt vector:
                // Species 1 receives +R_12 momentum drag and dot_E1 total energy rate
                addRate(dydt, EquationTarget{TargetType::SpeciesMomentumX, s1}, num_sp,  R_12.x);
                addRate(dydt, EquationTarget{TargetType::SpeciesMomentumY, s1}, num_sp,  R_12.y);
                addRate(dydt, EquationTarget{TargetType::SpeciesMomentumZ, s1}, num_sp,  R_12.z);
                addRate(dydt, EquationTarget{TargetType::SpeciesEnergy,    s1}, num_sp,  dot_E1);

                // Species 2 receives equal and opposite -R_12 momentum drag and dot_E2 total energy rate
                addRate(dydt, EquationTarget{TargetType::SpeciesMomentumX, s2}, num_sp, -R_12.x);
                addRate(dydt, EquationTarget{TargetType::SpeciesMomentumY, s2}, num_sp, -R_12.y);
                addRate(dydt, EquationTarget{TargetType::SpeciesMomentumZ, s2}, num_sp, -R_12.z);
                addRate(dydt, EquationTarget{TargetType::SpeciesEnergy,    s2}, num_sp,  dot_E2);
            }
        }
    }

private:
    ProblemParams m_params;
};

} // namespace Tulip

#endif // TULIP_MULTI_FLUID_COLLISION_ENGINE_H
