#ifndef TULIP_TEST_SHARE_CONVERSIONS_H
#define TULIP_TEST_SHARE_CONVERSIONS_H

/**
 * @file ShareConversions.H
 * @brief Conversions between conserved and primitive variables of a species whose energy contains the share fs of the
 *        magnetic energy, E = e + rho u^2/2 + fs B^2/2.
 *
 * TULIP evolves hydrodynamic species energies (fs = 0, MultifluidState::primitiveToConserved / conservedToPrimitive). The
 * reference single-fluid solvers in this directory (HLLSolver.H, HLLSolverBackgroundField.H) are written for a fluid that carries
 * the full energy, and the unit tests compare the solver with them: these two functions build that representation. They
 * are used by the tests only and are not part of the solver.
 */

#include "src/Core/Types.H"
#include "src/Physics/EOS/EquationOfState.H"

namespace Tulip {
namespace reference {

inline SpeciesConservedState primitiveToConservedWithShare(const SpeciesPrimitiveState& prim, const MagneticState& mag,
                                                           const EquationOfState& eos, Real fs) {
    SpeciesConservedState cons;
    const Real mag_energy = (fs > 0.0) ? (fs * 0.5 * mag.B2()) : 0.0;
    if (prim.rho <= 0.0) {
        cons.rho = cons.mx = cons.my = cons.mz = 0.0;
        cons.energy = mag_energy;
        return cons;
    }
    cons.rho = prim.rho;
    cons.mx = prim.rho * prim.vx;
    cons.my = prim.rho * prim.vy;
    cons.mz = prim.rho * prim.vz;
    const Real kinetic = 0.5 * prim.rho * (prim.vx * prim.vx + prim.vy * prim.vy + prim.vz * prim.vz);
    cons.energy = eos.internalEnergyDensity(prim.rho, prim.pressure) + kinetic + mag_energy;
    return cons;
}

} // namespace reference
} // namespace Tulip

#endif // TULIP_TEST_SHARE_CONVERSIONS_H
