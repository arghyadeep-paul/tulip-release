#ifndef TULIP_PHOTO_HOOKS_H
#define TULIP_PHOTO_HOOKS_H

/**
 * @file PhotoHooks.H
 * @brief Problem hooks of the generic photoionization module.
 *
 * ProblemSetupPhotoionization is required when PhysicsConfig::enable_photoionization is set.
 * The two other hooks are optional; DefaultProblemHooks.cpp provides weak defaults:
 *   - ProblemPhotoelectronOutcome : eta = 1, no secondary ionizations
 *   - ProblemPhotoInflowFlux      : returns the incident flux F0_b unchanged (uniform illumination, constant in time)
 * The recipients of the photo-heating are chosen by the generic hook ProblemEnergyRouting (channel PhotoHeating,
 * ProblemInterface.H): by default the electrons if they are evolved, otherwise all species by heat capacity (one temperature rise).
 */

#include "src/Core/Types.H"
#include "src/Core/ProblemParams.H"
#include "src/Physics/Radiation/PhotoChemistry.H"

#include <AMReX_GpuQualifiers.H>

namespace Tulip {

/// Fills units, spectrum and absorption channels of the problem (host, called once at start-up)
void ProblemSetupPhotoionization(PhotoChemistry& chem, const ProblemParams& params);

/// What happens to the photoelectron of one primary photoionization (heating efficiency, secondary ionizations).
/// Evaluated on the host inside the stiff integration; may depend on the local gas state.
void ProblemPhotoelectronOutcome(const PhotoQuery& query, const PhotoCellState& cell,
                                 PhotoOutcome& out, const ProblemParams& params);

/// Incident flux of spectral bin `bin` on the x_min face at transverse position (y, z) and time `time`.
/// F0_b is the incident flux given in the spectrum. Must return a value >= 0.
AMREX_GPU_HOST_DEVICE
Real ProblemPhotoInflowFlux(int bin, Real y, Real z, Real time, Real F0_b, const ProblemParams& params);

} // namespace Tulip

#endif // TULIP_PHOTO_HOOKS_H
