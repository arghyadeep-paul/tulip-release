#ifndef TULIP_PROBLEM_PARAMS_H
#define TULIP_PROBLEM_PARAMS_H

/**
 * @file ProblemParams.H
 * @brief GPU-compatible parameter container with compile-time string hashing.
 * 
 * Provides trivially copyable parameter storage accessible inside AMReX GPU device
 * kernels without heap allocations or host-device synchronizations.
 */

#include "src/Core/Types.H"
#include <AMReX.H>
#include <AMReX_GpuQualifiers.H>
#include <cstdint>
#include <string>

namespace Tulip {

/**
 * @brief Compile-time, case-insensitive FNV-1a 32-bit string hashing.
 * Evaluates string literals to 32-bit unsigned integers at compile time. ASCII upper-case
 * letters are folded to lower case before hashing, so "R_orbit" and "r_orbit" hash identically
 * (parameter-deck keys are lower-cased by the deck parser).
 */
constexpr uint32_t fnv1a(const char* str, uint32_t hash = 2166136261u) {
    return (*str == 0)
        ? hash
        : fnv1a(str + 1,
                (hash ^ static_cast<uint8_t>((*str >= 'A' && *str <= 'Z') ? (*str + 32) : *str)) * 16777619u);
}

/**
 * @struct ProblemParams
 * @brief Trivially copyable POD struct storing user problem parameters.
 */
struct ProblemParams {
    static constexpr int MAX_PARAMS = 128;

    int count{0};
    uint32_t hashes[MAX_PARAMS]{};
    Real values[MAX_PARAMS]{};

    /**
     * @brief Sets or updates a parameter by string key (Host only).
     * Aborts if the table is full (MAX_PARAMS distinct keys) instead of silently dropping the key.
     */
    void set(const char* key, Real val) {
        // Hash key string using FNV-1a algorithm
        uint32_t h = fnv1a(key);
        // Linear scan checking if key hash already exists to update value in-place
        for (int i = 0; i < count; ++i) {
            if (hashes[i] == h) {
                values[i] = val;
                return;
            }
        }
        // Append new key hash and value; refuse to silently drop parameters
        if (count >= MAX_PARAMS) {
            amrex::Abort(std::string("ProblemParams: more than ") + std::to_string(MAX_PARAMS) +
                         " distinct parameters; cannot store key '" + key + "'");
        }
        hashes[count] = h;
        values[count] = val;
        count++;
    }

    /**
     * @brief Retrieves a parameter value by string key.
     * Evaluates key hash at compile time for constant string literals.
     */
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    Real get(const char* key, Real default_val = 0.0) const {
        // Compute FNV-1a hash of input key
        uint32_t h = fnv1a(key);
        // Scan stored hashes for match
        for (int i = 0; i < count; ++i) {
            if (hashes[i] == h) {
                // Return matched parameter value
                return values[i];
            }
        }
        // Return fallback default value if parameter is not defined
        return default_val;
    }

    /**
     * @brief Checks if a parameter exists in the container.
     */
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    bool has(const char* key) const {
        // Compute FNV-1a hash of input key
        uint32_t h = fnv1a(key);
        // Check if hash exists in table
        for (int i = 0; i < count; ++i) {
            if (hashes[i] == h) {
                return true;
            }
        }
        return false;
    }

    /**
     * @brief Direct indexed access for enumerated parameters.
     */
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
    Real operator[](int idx) const {
        // Bounds-safe array index access
        return (idx >= 0 && idx < count) ? values[idx] : 0.0;
    }
};

} // namespace Tulip

#endif // TULIP_PROBLEM_PARAMS_H
