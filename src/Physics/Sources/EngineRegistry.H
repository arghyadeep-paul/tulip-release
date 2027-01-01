#ifndef TULIP_ENGINE_REGISTRY_H
#define TULIP_ENGINE_REGISTRY_H

#pragma once

/**
 * @file EngineRegistry.H
 * @brief Registry of the source-term engines: an engine registers itself, a problem switches it on by name.
 *
 * An ENGINE is a SourceTerm that the solver builds from the PhysicsConfig of the problem (collisions, photoionization, cooling,
 * reactions, body force, ...). Adding one needs no edit of any other core file:
 *
 *   1. write the class (a SourceTerm), in a .cpp of src/Physics/Sources/ (core) or in a file of the problem directory (problem-local);
 *   2. register it at the end of that .cpp:
 *
 *        TULIP_REGISTER_ENGINE(my_engine, "what it does",
 *                              (Hook::CollisionRate),            // hooks the engine cannot work without (may be empty: ())
 *                              (),                                // hooks the problem may implement, otherwise a default applies
 *                              [](const Tulip::EngineContext& ctx) { return std::make_shared<MyEngine>(ctx.params); });
 *
 *   3. switch it on in ProblemSetupPhysics (physics.cpp):  config.enableEngine("my_engine");
 *
 * The solver builds the engines in this order: the problem's own sources (ProblemSetupSources), then the engines in the order of
 * PhysicsConfig::enabledEngines() (the built-in ones first, in a fixed order, then the others in the order of enableEngine), then the
 * electron exchange (evolved electrons) and the remainder of the force split (AmbipolarSplitSource), which follow from the electron
 * model and the options. At start-up the hooks that an engine declares as required must have been implemented by the problem
 * (HookCheck.H): otherwise the run stops with the signature to write.
 *
 * Built-in engines (CoreEngines.cpp) and the legacy switches of PhysicsConfig that are aliases of them:
 *     collisions      enable_collisional_coupling      photoionization   enable_photoionization
 *     cooling         enable_radiative_cooling         reactions         enable_chemical_reactions
 *     body_force      has_body_force
 */

#include "src/Core/HookRegistry.H"
#include "src/Core/ProblemInterface.H"
#include "src/Physics/Sources/SourceTerm.H"

#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace Tulip {

/// What a factory can use to build its engine, and where it can report facts for the start-up checks
struct EngineContext {
    const PhysicsConfig& config;
    const SpeciesRegistry& registry;
    const ProblemParams& params;
    int num_reactions{0};     ///< set by the reaction engine: the size of the network (the rate hook is probed with it)
};

struct EngineInfo {
    std::string id;                          ///< name used in PhysicsConfig::enableEngine
    std::string description;                 ///< one line, shown at start-up
    std::vector<Hook> required_hooks;        ///< the engine cannot work with the default of these hooks
    std::vector<Hook> optional_hooks;        ///< hooks the problem may implement
    std::function<std::shared_ptr<SourceTerm>(EngineContext&)> make;
};

class EngineRegistry {
public:
    static EngineRegistry& instance() {
        static EngineRegistry r;
        return r;
    }
    /// Returns true (so that it can initialize a static variable); a duplicate id stops the program
    bool add(EngineInfo info) {
        if (find(info.id) != nullptr) {
            amrex::Abort("EngineRegistry: the engine '" + info.id + "' is registered twice");
        }
        m_engines.push_back(std::move(info));
        return true;
    }
    const EngineInfo* find(const std::string& id) const {
        for (const auto& e : m_engines) if (e.id == id) return &e;
        return nullptr;
    }
    const std::vector<EngineInfo>& all() const { return m_engines; }

    std::string knownIds() const {
        std::string s;
        for (const auto& e : m_engines) s += (s.empty() ? "" : ", ") + e.id;
        return s;
    }

private:
    std::vector<EngineInfo> m_engines;
};

/// hookList(Hook::A, Hook::B) -> std::vector<Hook> (used by TULIP_REGISTER_ENGINE)
template <class... H>
std::vector<Hook> hookList(H... h) { return std::vector<Hook>{h...}; }

} // namespace Tulip

/// Registers an engine at program start (use at namespace scope of a .cpp). REQUIRED and OPTIONAL are parenthesized lists of Hook
/// ids; the factory is a callable taking a `Tulip::EngineContext&` and returning a `std::shared_ptr<Tulip::SourceTerm>`.
#define TULIP_REGISTER_ENGINE(ID, DESCRIPTION, REQUIRED, OPTIONAL, ...)                                                   \
    namespace {                                                                                                           \
    const bool tulip_engine_registered_##ID = ::Tulip::EngineRegistry::instance().add(                                    \
        ::Tulip::EngineInfo{#ID, DESCRIPTION, ::Tulip::hookList REQUIRED, ::Tulip::hookList OPTIONAL, __VA_ARGS__});      \
    }

#endif // TULIP_ENGINE_REGISTRY_H
