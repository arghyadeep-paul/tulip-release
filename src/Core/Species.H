#ifndef TULIP_SPECIES_H
#define TULIP_SPECIES_H

/**
 * @file Species.H
 * @brief Species physical property definition and thermodynamic EOS binding.
 * 
 * Defines the `Species` data structure representing an individual ion or neutral species fluid
 * in the multi-fluid MHD simulation. Each species maintains its own mass, charge state,
 * charge status flag, and associated Equation of State (EOS) object.
 */

#include "src/Core/Types.H"
#include "src/Physics/EOS/EquationOfState.H"
#include "src/Physics/EOS/IdealGasEOS.H"
#include <string>
#include <memory>

namespace Tulip {

/**
 * @struct Species
 * @brief Represents a physical fluid species in the multi-fluid simulation framework.
 */
struct Species {
    // Zero-based contiguous identifier populated by SpeciesRegistry for array indexing
    int id{0};                ///< Unique zero-based index assigned by SpeciesRegistry
    // String name used for lookups in parameter files and output plotfiles
    std::string name{"H+"};   ///< Human-readable species identifier (e.g., "H+", "He++", "H_neutral")
    // Normalized species mass relative to proton mass or reference unit (m_s / m_ref)
    Real mass{1.0};           ///< Normalized mass \f$ m_s \f$ (e.g. \f$ m_p = 1.0 \f$ for proton)
    // Charge state in elementary charge units Z_s (+1 for H+, +2 for He++, 0 for neutrals)
    Real charge_state{1.0};   ///< Charge state \f$ Z_s \f$ (+1.0 for H+, +2.0 for He++, 0.0 for neutrals)
    // Specific charge ratio Z_s / m_s used for Lorentz acceleration and magnetic energy partitioning
    Real q_over_m{1.0};       ///< Specific charge ratio \f$ Z_s / m_s \f$
    // Flag indicating whether fluid feels Lorentz forces and carries magnetic energy partition
    bool is_charged{true};    ///< True if ion/charged fluid; false if neutral atom/molecule
    /// Thermal particles per heavy particle that share the temperature of the fluid: 1 for every species, except for the charged
    /// species of electron_model = equal_e_i_temp, which carry their Z_s electrons in the same fluid: 1 + Z_s. The pressure of
    /// the fluid is p_s = thermal_particles n_s T and its temperature T_s = p_s m_s / (thermal_particles rho_s).
    Real thermal_particles{1.0};
    /// Trace species (user guide, chapter "Trace Species and Dual Energy"): index of the parent full fluid whose mass includes this species, or -1 (a full
    /// fluid, the default). A trace has only its own mass density: it moves with the velocity of its parent and shares its
    /// temperature; the density, momentum and energy of the parent include it. Set from SpeciesSpec::trace_parent at registration.
    int trace_parent{-1};
    // Shared handle to thermodynamic equation of state for pressure and sound speed closure
    std::shared_ptr<EquationOfState> eos{std::make_shared<IdealGasEOS>()}; ///< Thermodynamic EOS handle

    /// Default constructor defaulting to a standard hydrogen ion H+
    Species() = default;

    /**
     * @brief Custom constructor for initializing a physical species.
     * @param id_ Initial temporary ID
     * @param name_ String label for species
     * @param mass_ Normalized species mass m_s
     * @param charge_state_ Charge state Z_s
     * @param is_charged_ Boolean flag marking charged (true) vs neutral (false)
     * @param eos_ Pointer to EquationOfState model
     */
    Species(int id_, std::string name_, Real mass_, Real charge_state_, bool is_charged_, std::shared_ptr<EquationOfState> eos_)
        : id(id_), name(std::move(name_)), mass(mass_), charge_state(charge_state_),
          // Compute specific charge q/m only for charged species with positive mass to prevent division by zero
          q_over_m((mass_ > 0.0 && is_charged_) ? (charge_state_ / mass_) : 0.0),
          is_charged(is_charged_), eos(std::move(eos_)) {}
};

/**
 * @brief Thermal particles per heavy particle of a fluid (Species::thermal_particles): 1 + Z for a charged fluid of the electron
 *        model equal_e_i_temp (the ions carry their Z electrons at the same temperature), 1 otherwise. The one definition of the
 *        rule: SpeciesRegistry::setEqualElectronTemperature uses it, and a problem that builds an initial pressure from a
 *        temperature before the registry exists (p_s = thermal n_s T) calls it with its own electron model.
 * @param equal_electron_temperature electron_model = equal_e_i_temp (ElectronModel::EqualTemperature).
 * @param charged                    the fluid is charged.
 * @param Z                          charge state Z_s.
 */
AMREX_GPU_HOST_DEVICE inline Real thermalParticles(bool equal_electron_temperature, bool charged, Real Z) {
    return (equal_electron_temperature && charged) ? Real(1.0) + Z : Real(1.0);
}

} // namespace Tulip

#endif // TULIP_SPECIES_H
