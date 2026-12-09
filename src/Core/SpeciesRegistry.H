#ifndef TULIP_SPECIES_REGISTRY_H
#define TULIP_SPECIES_REGISTRY_H

/**
 * @file SpeciesRegistry.H
 * @brief Central registry container for registering, querying, and managing species in Tulip.
 * 
 * The `SpeciesRegistry` class maintains an ordered list of `Species` objects. It assigns
 * unique contiguous integer IDs (0 to N-1) to each species, facilitating MultiFab array indexing
 * and iteration across charged and neutral fluid components.
 */

#include "src/Core/Species.H"
#include <vector>
#include <string>
#include <stdexcept>

namespace Tulip {

/**
 * @class SpeciesRegistry
 * @brief Centralized registry storing and indexing all fluid species in the simulation.
 */
class SpeciesRegistry {
public:
    SpeciesRegistry() = default;

    /**
     * @brief Registers a new species into the system and assigns it a unique continuous ID.
     * @param species The species object to register.
     * @return Assigned species index (0, 1, 2, ...).
     */
    int addSpecies(const Species& species) {
        // Create local copy to mutate and assign internal registration index
        Species sp = species;
        // Assign contiguous zero-based index corresponding to current array size
        sp.id = static_cast<int>(m_species.size());
        // Append to storage vector
        m_species.push_back(sp);
        // Return assigned unique index
        return sp.id;
    }

    /// Returns the total number of registered species.
    int numSpecies() const {
        // Return number of elements in internal species array
        return static_cast<int>(m_species.size());
    }

    /**
     * @brief Retrieves a constant reference to a registered species by index.
     * @param index Zero-based species index (0 <= index < numSpecies()).
     * @return Const reference to Species.
     * @throws std::out_of_range If index is out of valid bounds.
     */
    const Species& getSpecies(int index) const {
        // Range check to protect against out-of-bounds array access
        if (index < 0 || index >= static_cast<int>(m_species.size())) {
            throw std::out_of_range("Species index out of range in SpeciesRegistry");
        }
        // Return const reference to indexed species struct
        return m_species[index];
    }

    /**
     * @brief Searches for a species by its name string label.
     * @param name Name string (e.g. "H+", "He++").
     * @return Zero-based index if found, or -1 if not registered.
     */
    int findSpeciesIndex(const std::string& name) const {
        // Linear scan over registered species checking string equality
        for (size_t i = 0; i < m_species.size(); ++i) {
            if (m_species[i].name == name) {
                // Return matching index
                return static_cast<int>(i);
            }
        }
        // Return sentinel value -1 when species name is not found
        return -1;
    }

    /// Returns total count of charged ion species (is_charged == true).
    int numChargedSpecies() const {
        // Count entries with is_charged set to true
        int count = 0;
        for (const auto& sp : m_species) {
            if (sp.is_charged) count++;
        }
        return count;
    }

    /**
     * @brief Declares the electron model of the simulation (see the user guide, chapter "The Physical Model", section "Electrons").
     * @param evolved True if the electron pressure is evolved (config.electron_model = ElectronModel::Evolved); false for `none`.
     * @param gamma_e Adiabatic index of the electron fluid (used only if evolved).
     * Electrons are not a species of the registry: they are the massless, quasi-neutral closure fluid with
     * number density n_e = sum_s Z_s n_s. The registry stores the two scalars that every source term needs.
     */
    void setElectronModel(bool evolved, Real gamma_e) {
        m_electrons_evolved = evolved;
        m_gamma_e = gamma_e;
    }

    /// True if the electron pressure is evolved (electron_model = evolved)
    bool electronsEvolved() const { return m_electrons_evolved; }

    /**
     * @brief Selects electron_model = equal_e_i_temp: every charged species carries its Z_s electrons at its own temperature.
     * The pressure stored in the species state is then the pressure of the ions and their electrons, (1 + Z_s) n_s T, and
     * Species::thermal_particles of every charged species is set to 1 + Z_s (neutrals: 1). Must be called after the species
     * are registered.
     */
    void setEqualElectronTemperature(bool on) {
        m_equal_e_i_temp = on;
        if (on) for (auto& sp : m_species) sp.thermal_particles = thermalParticles(true, sp.is_charged, sp.charge_state);
    }

    /// True if electron_model = equal_e_i_temp
    bool electronsEqualTemperature() const { return m_equal_e_i_temp; }

    /// Electron adiabatic index gamma_e
    Real gammaElectron() const { return m_gamma_e; }

private:
    std::vector<Species> m_species; ///< Internal contiguous storage of registered species
    bool m_electrons_evolved{false}; ///< electron pressure evolved (electron_model = evolved)
    bool m_equal_e_i_temp{false};    ///< electron_model = equal_e_i_temp
    Real m_gamma_e{5.0 / 3.0};       ///< electron adiabatic index
};

} // namespace Tulip

#endif // TULIP_SPECIES_REGISTRY_H
