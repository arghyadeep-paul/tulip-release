#ifndef TULIP_EQUATION_TARGET_H
#define TULIP_EQUATION_TARGET_H

/**
 * @file EquationTarget.H
 * @brief Target equation mapping and cell state array indexing utilities.
 * 
 * Defines target equation identifiers and state packing/unpacking helpers for mapping cell-local
 * ODE state vectors y in R^{N_eq} (where N_eq = 5 * N_species + 4) to physical species conserved quantities
 * and magnetic field components. Enables any physical source term to target any fluid or magnetic equation.
 */

#include "src/Core/Types.H"
#include "src/Core/SpeciesRegistry.H"
#include "src/Core/ActiveConfig.H"
#include "src/Core/Floors.H"
#include "src/Physics/EOS/EquationOfState.H"
#include <vector>
#include <stdexcept>
#include <algorithm>

namespace Tulip {

/**
 * @enum TargetType
 * @brief Categorizes which system equation a source term targets.
 */
enum class TargetType {
    SpeciesMass,       ///< Species mass density equation \f$ \rho_s \f$
    SpeciesMomentumX,  ///< Species X-momentum density equation \f$ \rho_s u_{x,s} \f$
    SpeciesMomentumY,  ///< Species Y-momentum density equation \f$ \rho_s u_{y,s} \f$
    SpeciesMomentumZ,  ///< Species Z-momentum density equation \f$ \rho_s u_{z,s} \f$
    SpeciesEnergy,     ///< Species energy density equation \f$ E_s \f$
    MagneticBx,        ///< Magnetic field X component \f$ B_x \f$
    MagneticBy,        ///< Magnetic field Y component \f$ B_y \f$
    MagneticBz,        ///< Magnetic field Z component \f$ B_z \f$
    MagneticPsi,       ///< Dedner GLM scalar \f$ \psi \f$
    ElectronEnergy     ///< Electron thermal energy density equation \f$ e_e \f$
};

/**
 * @struct EquationTarget
 * @brief Identifies a specific scalar equation in the multi-fluid MHD system.
 */
struct EquationTarget {
    TargetType type{TargetType::SpeciesMass};
    int species_index{0}; ///< Applicable when type is Species*

    /// Returns zero-based offset index in the flat ODE state array y
    int getFlatIndex(int num_species) const {
        if (type == TargetType::MagneticBx) return num_species * NUM_ODE_VARS + BX_INDEX;
        if (type == TargetType::MagneticBy) return num_species * NUM_ODE_VARS + BY_INDEX;
        if (type == TargetType::MagneticBz) return num_species * NUM_ODE_VARS + BZ_INDEX;
        if (type == TargetType::MagneticPsi) return num_species * NUM_ODE_VARS + PSI_INDEX;
        if (type == TargetType::ElectronEnergy) return num_species * NUM_ODE_VARS + NUM_MAG_VARS;

        int base = species_index * NUM_ODE_VARS;
        switch (type) {
            case TargetType::SpeciesMass:      return base + D_INDEX;
            case TargetType::SpeciesMomentumX: return base + MX_INDEX;
            case TargetType::SpeciesMomentumY: return base + MY_INDEX;
            case TargetType::SpeciesMomentumZ: return base + MZ_INDEX;
            case TargetType::SpeciesEnergy:    return base + ENG_INDEX;
            default: return 0;
        }
    }
};

/**
 * @brief Helper class to unpack physical quantities from a cell's flat ODE state vector y.
 */
/**
 * @brief Primitive states of one stiff right-hand-side evaluation, shared by all its sources (host only).
 *
 * Every stiff source receives the same state vector y and derives the same quantities from it. While a cache is
 * active for y (see StiffEvaluationCache in src/Physics/Sources/ElectronCoupling.H, opened by evaluateStiffRates for the
 * duration of one evaluation), StateVectorView::getSpeciesPrimitive of a view of y computes the primitive state of a
 * species at its first request and returns that same value to every later request. The values are those of the
 * uncached computation, bit for bit; only the number of computations changes. The cache is keyed by the address of y
 * and is valid only inside the scope that opened it: CVODE evaluates every right-hand side in the same buffer.
 */
struct PrimitiveCache {
    const Real* y{nullptr};                     ///< state vector of the active evaluation (null: no cache active)
    int num_species{0};                         ///< number of species of that state vector
    bool have[kMaxSpecies]{};                   ///< primitive state of species s already computed
    SpeciesPrimitiveState prim[kMaxSpecies];    ///< primitive state of species s (valid where have[s])
};

/// The primitive cache of the calling thread (StiffEvaluationCache activates and deactivates it)
inline PrimitiveCache& threadPrimitiveCache() {
    static thread_local PrimitiveCache cache;
    return cache;
}

class StateVectorView {
public:
    StateVectorView(const Real* y, int num_species)
        : m_y(y), m_num_species(num_species) {}

    /// Address of the viewed state vector
    const Real* data() const { return m_y; }

    /// Number of species of the viewed state vector
    int numSpecies() const { return m_num_species; }

    /// Retrieves conserved state for species s
    SpeciesConservedState getSpeciesConserved(int s) const {
        // Base offset for species s in flat array (5 variables per species)
        int base = s * NUM_ODE_VARS;
        SpeciesConservedState state;
        // Unpack mass density rho
        state.rho    = m_y[base + D_INDEX];
        // Unpack x-momentum density rho * vx
        state.mx     = m_y[base + MX_INDEX];
        // Unpack y-momentum density rho * vy
        state.my     = m_y[base + MY_INDEX];
        // Unpack z-momentum density rho * vz
        state.mz     = m_y[base + MZ_INDEX];
        // Unpack total energy density E
        state.energy = m_y[base + ENG_INDEX];
        return state;
    }

    /**
     * @brief Computes the charge fraction f_s = Z_s n_s / n_e in [0, 1]:
     *   f_s = (q_s / m_s * rho_s) / q_tot  for charged species,  0.0 for neutrals (sum over charged species = 1).
     */
    Real getChargeFraction(int s, const SpeciesRegistry& registry) const {
        // Bounds check
        if (s < 0 || s >= m_num_species) return 0.0;
        const auto& sp = registry.getSpecies(s);
        // Neutral species carry no charge
        if (!sp.is_charged || sp.q_over_m <= 0.0) return 0.0;

        // A single charged species carries all the charge
        int num_charged = registry.numChargedSpecies();
        if (num_charged <= 1) return 1.0;

        // Compute total plasma charge density q_tot = sum_j (q_j / m_j) * rho_j
        Real q_tot = 0.0;
        for (int j = 0; j < m_num_species; ++j) {
            const auto& sj = registry.getSpecies(j);
            if (sj.is_charged && sj.q_over_m > 0.0) {
                int b_j = j * NUM_ODE_VARS;
                const Real rho_j = m_y[b_j + D_INDEX];
                if (rho_j > 0.0) q_tot += sj.q_over_m * rho_j;
            }
        }
        const Real rho_s = m_y[s * NUM_ODE_VARS + D_INDEX];
        // Without any charge density there is no plasma: the fraction is zero
        return (q_tot > 0.0 && rho_s > 0.0) ? ((sp.q_over_m * rho_s) / q_tot) : static_cast<Real>(0.0);
    }

    /**
     * @brief Universal primitive state extraction for species s (hydrodynamic species energy: E = e + rho u^2 / 2).
     */
    SpeciesPrimitiveState getSpeciesPrimitive(int s, const SpeciesRegistry& registry) const {
        // Inside a stiff evaluation of this state vector: computed once per species and evaluation (PrimitiveCache)
        if (s >= 0 && s < m_num_species) {
            PrimitiveCache& cache = threadPrimitiveCache();
            if (cache.y == m_y && cache.num_species == m_num_species) {
                if (!cache.have[s]) {
                    cache.prim[s] = computeSpeciesPrimitive(s, registry);
                    cache.have[s] = true;
                }
                return cache.prim[s];
            }
        }
        return computeSpeciesPrimitive(s, registry);
    }

    /// Primitive state of species s computed from the state vector (getSpeciesPrimitive without the cache)
    SpeciesPrimitiveState computeSpeciesPrimitive(int s, const SpeciesRegistry& registry) const {
        // Retrieve conserved state
        SpeciesConservedState cons = getSpeciesConserved(s);
        SpeciesPrimitiveState prim;
        prim.rho = (cons.rho > 0.0) ? cons.rho : static_cast<Real>(0.0);
        // Return zero state if species is evacuated
        if (prim.rho <= 0.0) {
            prim.vx = 0.0; prim.vy = 0.0; prim.vz = 0.0;
            prim.pressure = 0.0;
            return prim;
        }

        const auto& sp = registry.getSpecies(s);

        const Real inv_rho = 1.0 / prim.rho;

        // Velocities u = m / rho
        prim.vx = cons.mx * inv_rho;
        prim.vy = cons.my * inv_rho;
        prim.vz = cons.mz * inv_rho;

        // Fluid kinetic energy density E_kin = 0.5 * rho * u^2
        Real e_kin = 0.5 * prim.rho * (prim.vx * prim.vx + prim.vy * prim.vy + prim.vz * prim.vz);

        // Isolate thermal internal energy density
        Real e_int = cons.energy - e_kin;
        // Pressure via the species EOS; a non-positive value is repaired (Floors.H)
        prim.pressure = repairPressure(sp.eos->pressure(prim.rho, e_int));
        return prim;
    }

    /// Evaluates temperature T_s = (p_s / rho_s) * m_s for species s
    Real getSpeciesTemperature(int s, const SpeciesRegistry& registry) const {
        auto prim = getSpeciesPrimitive(s, registry);
        // The temperature of a vacuum is undefined: 0 is returned and every caller skips vacuum species
        if (!(prim.rho > 0.0)) return 0.0;
        const auto& sp = registry.getSpecies(s);
        // Temperature T_s = p_s / (thermal_particles n_s) = p_s m_s / (thermal_particles rho_s) (k_B = 1 in code units)
        return (prim.pressure * sp.mass) / (sp.thermal_particles * prim.rho);
    }

    /// Evaluates mixture temperature T_mix = sum(p_s) / sum(n_s)
    Real getMixtureTemperature(const SpeciesRegistry& registry) const {
        Real p_tot = 0.0;
        Real n_tot = 0.0;
        // Sum total thermal pressure and number density over all fluid species
        for (int s = 0; s < m_num_species; ++s) {
            auto prim = getSpeciesPrimitive(s, registry);
            p_tot += prim.pressure;
            n_tot += registry.getSpecies(s).thermal_particles * prim.rho / registry.getSpecies(s).mass;
        }
        // Mean temperature T_mix = P_tot / n_tot (0 for a vacuum)
        return (n_tot > 0.0) ? (p_tot / n_tot) : static_cast<Real>(0.0);
    }

    /// Evaluates electron number density n_e under quasi-neutrality sum_s Z_s n_s
    Real getElectronDensity(const SpeciesRegistry& registry) const {
        Real n_e = 0.0;
        // Sum charge states Z_s * n_s for all positively charged ion species
        for (int s = 0; s < m_num_species; ++s) {
            const auto& sp = registry.getSpecies(s);
            if (sp.is_charged && sp.charge_state > 0.0) {
                const Real rho = m_y[s * NUM_ODE_VARS + D_INDEX];
                if (rho > 0.0) n_e += (rho / sp.mass) * sp.charge_state;
            }
        }
        return n_e;
    }

    /// Retrieves magnetic field state (Bx, By, Bz, psi)
    MagneticState getMagneticState() const {
        // Base offset for magnetic field variables after all fluid species variables
        int base = m_num_species * NUM_ODE_VARS;
        MagneticState mag;
        // Unpack Bx, By, Bz and divergence cleaning scalar psi
        mag.Bx  = m_y[base + BX_INDEX];
        mag.By  = m_y[base + BY_INDEX];
        mag.Bz  = m_y[base + BZ_INDEX];
        mag.psi = m_y[base + PSI_INDEX];
        return mag;
    }

    /**
     * @brief Electron thermal energy density e_e = p_e / (gamma_e - 1) of the cell.
     *
     * Inside the stiff integration the electron variable is carried as the thermal energy density e_e (not as the
     * advected entropy density S_e of the hydrodynamic step), so that every energy exchange between the electrons
     * and the species is a plain rate of this component. SundialsOdeSolver converts S_e <-> e_e at the entry and at
     * the exit of the integration of a cell (see the user guide, chapter "The Physical Model", section "Electrons"). Only valid if the electron
     * model is `evolved`.
     */
    Real getElectronEnergy() const {
        // Index offset for the electron variable after the magnetic variables
        int idx = m_num_species * NUM_ODE_VARS + NUM_MAG_VARS;
        return m_y[idx];
    }

    /// Electron pressure p_e = (gamma_e - 1) e_e
    Real getElectronPressure(const SpeciesRegistry& registry) const {
        return (registry.gammaElectron() - 1.0) * getElectronEnergy();
    }

    /// Electron temperature T_e = p_e / n_e (k_B = 1); 0 where there are no electrons
    Real getElectronTemperature(const SpeciesRegistry& registry) const {
        const Real n_e = getElectronDensity(registry);
        return (n_e > 0.0) ? getElectronPressure(registry) / n_e : static_cast<Real>(0.0);
    }

private:
    const Real* m_y;
    int m_num_species;
};

} // namespace Tulip

#endif // TULIP_EQUATION_TARGET_H
