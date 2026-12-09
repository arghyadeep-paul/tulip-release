/**
 * @file icbc.cpp
 * @brief chemistry_slab: the gas at rest, uniform, every element in its neutral ground state (SlabSetup.H, physics.cpp); walls on
 *        every side (tulip.params), so that the box is closed and every element is conserved.
 */
#include "src/Core/ProblemInterface.H"
#include "SlabSetup.H"

namespace Tulip {

AMREX_GPU_HOST_DEVICE
void ProblemInitCell(Real x, Real y, Real z, int s, SpeciesPrimitiveState& prim, MagneticState& mag, const ProblemParams& params) {
    amrex::ignore_unused(x, y, z);
    const Slab::Setup& S = Slab::setupOf(params);
    prim.rho = S.rho[s];
    prim.vx = prim.vy = prim.vz = 0.0;
    prim.pressure = S.p[s];
    mag.Bx = mag.By = mag.Bz = mag.psi = 0.0;
}

AMREX_GPU_HOST_DEVICE
void ProblemUserBoundary(int idim, int side, Real x, Real y, Real z, Real time, int s, SpeciesPrimitiveState& prim, MagneticState& mag,
                         const ProblemParams& params) {
    amrex::ignore_unused(idim, side, x, y, z, time, s, prim, mag, params);
}

AMREX_GPU_HOST_DEVICE
bool ProblemTagCell(int lev, Real x, Real y, Real z, const amrex::Array4<const Real>& cons, int i, int j, int k, const ProblemParams& params) {
    amrex::ignore_unused(lev, x, y, z, cons, i, j, k, params);
    return false;
}

} // namespace Tulip
