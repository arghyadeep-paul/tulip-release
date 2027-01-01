#ifndef TULIP_ABSORBING_LAYER_SOURCE_H
#define TULIP_ABSORBING_LAYER_SOURCE_H

/**
 * @file AbsorbingLayerSource.H
 * @brief Absorbing (sponge) layer along a boundary of the domain: damps the solution towards a target state U_ref.
 *
 *   dU/dt = -nu(d) (U - U_ref),   nu(d) = nu_max (1 - d/L)^p   for a distance d < L from the boundary
 *
 * 1. Smooth ramp: with p = 2 (default) nu and its slope are zero at the inner edge d = L of the layer.
 * 2. Exact solution, in a step of its own. The layer is not one of the explicit sources of the Runge-Kutta stages: the solver applies it over
 *    dt/2 before and over dt/2 after the fluid step (AmrMultifluidSolver::applyAbsorbingLayer, Strang splitting),
 *      U -> U_ref + (U - U_ref) exp(-nu dt_sub),   dt_sub = dt/2,
 *    so that the deviation from the target decays by exp(-nu dt) in a step. This class gives the rates
 *      S = -R (U - U_ref),   R = (1 - exp(-nu dt_sub)) / dt_sub,
 *    for which U + dt_sub S is that solution. The factor lies in (0, 1] for every nu >= 0 and dt_sub > 0: no overshoot, no limit on
 *    the time step. (As a source of the two Runge-Kutta stages the same rate would multiply the deviation by (1 + exp(-2 nu dt)) / 2,
 *    never by less than 1/2.)
 * 3. A state equal to the target is not changed (S = 0), so an inflow equal to the target crosses the layer undisturbed.
 * 4. Field: the evolved field B1 and psi relax at the same rate R toward the magnetic state that ProblemAbsorbingTarget returns
 *    for the first species it absorbs (a problem fills the same `mag` for every species), if a charged species exists. The
 *    relaxation is a linear combination of two fields with a position-dependent weight, so it is not divergence-free inside the
 *    layer; the GLM cleaning removes the error as anywhere else.
 * 5. Electrons (electron_model = evolved): the electron entropy density relaxes to its reference value
 *    S_e,ref = p_e,ref n_e,ref^(1 - gamma_e), with n_e,ref = sum_s (Z_s/m_s) rho_s,ref from the target states of the charged
 *    species and p_e,ref = n_e,ref T_e,ref, T_e,ref = ProblemInitElectronTemperature(x, y, z, T_ion,ref) (the electron
 *    temperature of the initial condition), at the same rate R. If a charged species is not absorbed (its target hook returns
 *    false) the electrons are not relaxed either, since their reference would be undefined.
 *
 * References:
 *   Israeli & Orszag (1981), J. Comput. Phys. 41, 115: absorbing (sponge) layers.
 *   Colonius (2004), Annu. Rev. Fluid Mech. 36, 315: review of artificial boundary conditions for compressible flow.
 */

#include "src/Physics/Sources/SourceTerm.H"
#include "src/Core/ProblemInterface.H"
#include "src/Core/MultifluidState.H"
#include "src/Core/Floors.H"
#include "src/Physics/Closures/ElectronPressure.H"
#include <cmath>
#include <algorithm>
#include <string>

namespace Tulip {

/**
 * @struct AbsorbingConfig
 * @brief Runtime options for boundary absorbing layer.
 */
struct AbsorbingConfig {
    bool enabled{false};                   ///< Toggle absorbing sponge layer
    Real thickness{3.0};                   ///< Layer thickness L in code length units (default for all dimensions)
    Real thickness_dim[3]{0.0, 0.0, 0.0};  ///< Optional per-dimension thickness override (if > 0)
    Real damping_rate{5.0};                ///< Maximum damping rate nu_max (1/t0)
    int ramp_order{2};                     ///< Ramp exponent p (default: 2 for quadratic C^1)
    bool is_absorbing[3][2]{{false, false}, {false, false}, {false, false}}; ///< Active faces [dim][0=lo, 1=hi]
};

/**
 * @class AbsorbingLayerSource
 * @brief Rates of the absorbing layer; applied by AmrMultifluidSolver::applyAbsorbingLayer, not by the SourceManager.
 */
class AbsorbingLayerSource : public SourceTerm {
public:
    AbsorbingLayerSource(const AbsorbingConfig& config, const ProblemParams& params)
        : m_config(config), m_params(params) {}

    bool isStiff() const override { return false; }
    bool isSpeciesForce() const override { return false; }   // a relaxation toward the target state, not split
    std::string name() const override { return "AbsorbingLayer"; }

    /// Prepares domain geometry bounds before step evaluation
    void prepareStep(const MultifluidState& state,
                     int lev,
                     const amrex::Geometry& geom,
                     Real time,
                     Real dt) override {
        amrex::ignore_unused(state, lev, time, dt);
        const auto lo = geom.ProbLoArray();
        const auto hi = geom.ProbHiArray();
        for (int d = 0; d < AMREX_SPACEDIM; ++d) {
            m_prob_lo[d] = lo[d];
            m_prob_hi[d] = hi[d];
        }
    }

    /// Damping rate nu(x, y, z): zero outside the layers; where several layers overlap, the strongest one counts
    Real dampingRate(Real x, Real y, Real z) const {
        Real coords[3] = {x, y, z};
        Real max_xi = static_cast<Real>(0.0);

        for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
            Real L = (m_config.thickness_dim[idim] > static_cast<Real>(0.0))
                         ? m_config.thickness_dim[idim]
                         : m_config.thickness;
            if (L <= static_cast<Real>(0.0)) continue;

            // Low boundary (side = 0)
            if (m_config.is_absorbing[idim][0]) {
                Real d_lo = coords[idim] - m_prob_lo[idim];
                if (d_lo <= static_cast<Real>(0.0)) {
                    max_xi = static_cast<Real>(1.0);
                } else if (d_lo < L) {
                    Real xi = static_cast<Real>(1.0) - d_lo / L;
                    if (xi > max_xi) max_xi = xi;
                }
            }
            // High boundary (side = 1)
            if (m_config.is_absorbing[idim][1]) {
                Real d_hi = m_prob_hi[idim] - coords[idim];
                if (d_hi <= static_cast<Real>(0.0)) {
                    max_xi = static_cast<Real>(1.0);
                } else if (d_hi < L) {
                    Real xi = static_cast<Real>(1.0) - d_hi / L;
                    if (xi > max_xi) max_xi = xi;
                }
            }
        }
        if (max_xi <= static_cast<Real>(0.0)) return static_cast<Real>(0.0);

        // Smooth polynomial ramp nu(d) = nu_max * xi^p, xi = 1 - d/L
        Real nu = m_config.damping_rate;
        if (m_config.ramp_order == 1) {
            nu *= max_xi;
        } else if (m_config.ramp_order == 2) {
            nu *= (max_xi * max_xi); // C^1 smooth onset at the inner edge of the layer (nu=0, nu'=0)
        } else {
            nu *= std::pow(max_xi, static_cast<Real>(m_config.ramp_order));
        }
        return nu;
    }

    /**
     * @brief Relaxation rates S_s = -R * (U_s - U_{s, ref}) at (x, y, z) over a step dt: U + dt * S is the exact solution of
     *        dU/dt = -nu (U - U_ref).
     */
    void computeSpatial(const SpeciesRegistry& registry,
                        const Real* species_rho,
                        const Vector3* species_vel,
                        const Real* species_pressure,
                        const MagneticState& mag_state,
                        MultifluidSource& source,
                        Real x, Real y, Real z,
                        Real time, Real dt) const override {
        const Real nu = dampingRate(x, y, z);
        if (!(nu > static_cast<Real>(0.0))) return;   // outside the layers

        // R = (1 - exp(-nu * dt)) / dt, accurate for any nu * dt (expm1)
        const Real R = (dt > static_cast<Real>(0.0)) ? -std::expm1(-nu * dt) / dt : nu;

        int num_sp = registry.numSpecies();

        // Reference of the electrons: accumulated from the target states of the charged species
        Real n_e_ref = 0.0, n_ion_ref = 0.0, p_ion_ref = 0.0;
        bool electrons_defined = registry.electronsEvolved();
        bool field_done = (registry.numChargedSpecies() == 0);   // without a charged species the field is not evolved

        for (int s = 0; s < num_sp; ++s) {
            const auto& sp = registry.getSpecies(s);

            // 1. Query problem target hook for reference background state U_{s, ref}
            SpeciesPrimitiveState prim_ref;
            MagneticState mag_ref;
            bool active = ProblemAbsorbingTarget(x, y, z, time, s, prim_ref, mag_ref, m_params);
            if (!active || prim_ref.rho <= static_cast<Real>(0.0)) {
                if (sp.is_charged) electrons_defined = false; // no reference for the electrons
                continue; // Skip inactive or non-absorbing species
            }
            if (!field_done) {
                source.field_rate.Bx += -R * (mag_state.Bx - mag_ref.Bx);
                source.field_rate.By += -R * (mag_state.By - mag_ref.By);
                source.field_rate.Bz += -R * (mag_state.Bz - mag_ref.Bz);
                source.field_rate.psi += -R * (mag_state.psi - mag_ref.psi);
                field_done = true;
            }
            if (sp.is_charged) {
                n_e_ref += sp.q_over_m * prim_ref.rho;
                n_ion_ref += prim_ref.rho / sp.mass;
                p_ion_ref += prim_ref.pressure;
            }

            SpeciesPrimitiveState prim_curr;
            prim_curr.rho      = species_rho[s];
            prim_curr.vx       = species_vel[s].x;
            prim_curr.vy       = species_vel[s].y;
            prim_curr.vz       = species_vel[s].z;
            prim_curr.pressure = species_pressure[s];

            // Compute reference fluid internal + kinetic energy (excluding magnetic)
            Real gamma = sp.eos->gamma();
            Real e_int_ref = prim_ref.pressure / (gamma - 1.0);
            Real e_kin_ref = 0.5 * prim_ref.rho * (prim_ref.vx * prim_ref.vx + prim_ref.vy * prim_ref.vy + prim_ref.vz * prim_ref.vz);
            Real e_fluid_ref = e_int_ref + e_kin_ref;

            // Compute current fluid internal + kinetic energy (excluding magnetic)
            Real e_int_curr = (prim_curr.rho > 0.0) ? (prim_curr.pressure / (gamma - 1.0)) : Real(0.0);
            Real e_kin_curr = 0.5 * prim_curr.rho * (prim_curr.vx * prim_curr.vx + prim_curr.vy * prim_curr.vy + prim_curr.vz * prim_curr.vz);
            Real e_fluid_curr = e_int_curr + e_kin_curr;

            // 3. Accumulate fluid relaxation source: S_s = -R * (U_{fluid, curr} - U_{fluid, ref})
            // If the local state equals the reference state (e.g. unperturbed inflow), S_s == 0 identically.
            source.species[s].mass        += -R * (prim_curr.rho - prim_ref.rho);
            source.species[s].momentum.x += -R * (prim_curr.rho * prim_curr.vx - prim_ref.rho * prim_ref.vx);
            source.species[s].momentum.y += -R * (prim_curr.rho * prim_curr.vy - prim_ref.rho * prim_ref.vy);
            source.species[s].momentum.z += -R * (prim_curr.rho * prim_curr.vz - prim_ref.rho * prim_ref.vz);
            source.species[s].energy      += -R * (e_fluid_curr - e_fluid_ref);
        }

        // Electron entropy: relaxation to the reference S_e,ref = n_e,ref T_e,ref n_e,ref^(1 - gamma_e)
        if (electrons_defined && n_e_ref > static_cast<Real>(0.0)) {
            const Real gamma_e = registry.gammaElectron();
            const Real T_ion_ref = (n_ion_ref > static_cast<Real>(0.0)) ? p_ion_ref / n_ion_ref : Real(0.0);
            const Real T_e_ref = ProblemInitElectronTemperature(x, y, z, T_ion_ref, m_params);
            const Real S_ref = electronEntropyFromPressure(n_e_ref * T_e_ref, n_e_ref, gamma_e);
            source.electron_entropy_rate += -R * (source.electron_entropy - S_ref);
        }
    }

private:
    AbsorbingConfig m_config;
    ProblemParams m_params;
    Real m_prob_lo[3]{0.0, 0.0, 0.0};
    Real m_prob_hi[3]{0.0, 0.0, 0.0};
};

} // namespace Tulip

#endif // TULIP_ABSORBING_LAYER_SOURCE_H
