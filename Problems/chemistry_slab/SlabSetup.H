#ifndef CHEMISTRY_SLAB_SETUP_H
#define CHEMISTRY_SLAB_SETUP_H
#pragma once
/**
 * @file SlabSetup.H
 * @brief The initial state of the slab, per species of the chemistry file: computed once on the host (physics.cpp) from the deck
 *        and the chemistry file, and copied to a device global variable for the kernels (setupOf).
 */
#include "src/Core/ProblemParams.H"
#include "src/Core/Types.H"
#include <AMReX_GpuQualifiers.H>

namespace Slab {

using Tulip::Real;

struct Setup {
    int ns{0};                              ///< number of species (fluids) of the chemistry file
    Real rho[Tulip::kMaxSpecies]{};         ///< initial mass density of each species [code]
    Real p[Tulip::kMaxSpecies]{};           ///< initial pressure of each species [code]
};

/// The set-up on the host (computed on the first call; physics.cpp)
const Setup& hostSetup(const Tulip::ProblemParams& p);

/// The copy of the set-up for device kernels
extern AMREX_DEVICE_GLOBAL_VARIABLE(Setup, g_setup);

AMREX_GPU_DEVICE AMREX_FORCE_INLINE const Setup& deviceSetup() {
#if defined(AMREX_USE_SYCL)
    return g_setup.get();
#else
    return g_setup;
#endif
}

/// The set-up in host or device code
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
const Setup& setupOf(const Tulip::ProblemParams& p) {
    AMREX_IF_ON_DEVICE((amrex::ignore_unused(p); return deviceSetup();))
    AMREX_IF_ON_HOST((return hostSetup(p);))
}

} // namespace Slab

#endif // CHEMISTRY_SLAB_SETUP_H
