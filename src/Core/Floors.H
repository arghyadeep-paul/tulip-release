#ifndef TULIP_FLOORS_H
#define TULIP_FLOORS_H

#pragma once

/**
 * @file Floors.H
 * @brief The positivity repair of TULIP: the single global floor and the rule that repairs a species of a cell.
 *
 * TULIP imposes NO ceilings, NO caps and NO minimum values on any physical variable. The only
 * modification of a state variable that the code performs is the repair of an unphysical
 * (negative) value produced by the solve. The conserved state of the species is repaired cell by cell,
 * all species of the cell together (repairCellSpecies):
 *
 *   - mass density     rho_s < 0                      ->  rho_s = POSITIVITY_FLOOR, at rest
 *   - thermal pressure p_s <= 0 where rho_s > 0       ->  T_s = T_gas
 *
 * and a species repaired for its density also receives T_gas. T_gas is the temperature of the species
 * of the cell that need no repair, weighted by their heat capacities,
 *
 *     T_gas = sum_r e_r / sum_r C_r,   e_r = E_r - rho_r u_r^2 / 2 > 0,   C_r = tp_r rho_r / (m_r (gamma_r - 1)),
 *
 * (tp_r = Species::thermal_particles, k_B = 1 in code units), i.e. the temperature that the healthy gas
 * would have if its thermal energy were shared out at one temperature. The repaired species gets
 * p_s = tp_s (rho_s / m_s) T_gas, its momentum is kept, and E_s = rho_s u_s^2 / 2 + p_s / (gamma_s - 1).
 * Only when no species of the cell is healthy is p_s = POSITIVITY_FLOOR (the rule of a single-fluid code).
 *
 * Why the gas temperature and not the floor: in a cold, fast flow (internal energy ~1e-3 of the kinetic
 * energy, Mach numbers of tens) the internal energy of a species, the total minus the kinetic energy,
 * can come out negative from truncation error alone. A species set to POSITIVITY_FLOOR then has a
 * temperature many orders of magnitude below its neighbours in the same cell (1e-5 K next to 2000 K neutrals).
 * Rates that scale with negative powers of T (Coulomb collisions T^-3/2, radiative recombination T^-0.8)
 * then grow by as many orders and the implicit source integration cannot follow (the stiff integrator
 * fails in every sub-interval). The collisions of the source step drive a cold species towards the gas
 * temperature anyway; the repair starts it there. Like the floor, the repair does not conserve energy: it
 * adds the thermal energy C_s T_gas of the repaired species (and removes the negative internal energy
 * that it replaces). The step line marks a step with any repair (`*`), and tulip.verbose_floors prints
 * every repaired cell with the temperature it received.
 *
 * The electron pressure p_e (evolved electrons, ElectronPressure.H) is repaired separately: p_e <= 0 where
 * n_e > 0 -> p_e = POSITIVITY_FLOOR.
 *
 * `POSITIVITY_FLOOR` is a compile-time constant in code units. Its default, 1e-12, is the smallest
 * positive value that leaves about four decimal digits of margin above the round-off of a double
 * precision quantity of order one. A problem changes it by defining the macro TULIP_POSITIVITY_FLOOR
 * at the top of its Config.H (before any other line), e.g.
 *
 *     #define TULIP_POSITIVITY_FLOOR 1.0e-14
 *
 * The same constant is used in every kernel (conserved/primitive conversion, the floor passes of the
 * Runge-Kutta stages, the electron entropy, the stiff sources); there is no other threshold in the
 * code that acts on a state variable. The conversions of a single species to primitive variables
 * (repairPressure) cannot see the other species and use POSITIVITY_FLOOR; they act only on
 * intermediate states, the stored state is repaired by repairCellSpecies.
 */

#include "src/Core/Types.H"

#if __has_include(<Config.H>)
#include <Config.H>
#elif __has_include("Config.H")
#include "Config.H"
#endif

#ifndef TULIP_POSITIVITY_FLOOR
#define TULIP_POSITIVITY_FLOOR 1.0e-12
#endif

// Negligible species of the stiff step (SundialsOdeSolver.cpp, evaluateStiffRates; user guide, chapter "Trace Species and Dual Energy"): a
// species whose mass fraction in the cell is below TULIP_NEGLIGIBLE_FRACTION_LO hands all its momentum and energy sources to the
// rest of the gas, one above TULIP_NEGLIGIBLE_FRACTION_HI keeps them, and in between the handed fraction falls smoothly (smoothstep
// in log10 of the mass fraction). NUMERICAL: the defaults lie far below any species that matters for the dynamics and far above the
// default floor relative to a cell of order one; a problem with a lower or higher floor, or with species that matter at smaller
// fractions, sets them at the top of its Config.H, e.g.
//
//     #define TULIP_NEGLIGIBLE_FRACTION_LO 1.0e-25
//     #define TULIP_NEGLIGIBLE_FRACTION_HI 1.0e-23
//
// TULIP_NEGLIGIBLE_FRACTION_LO = 0 switches the rerouting off.
#ifndef TULIP_NEGLIGIBLE_FRACTION_LO
#define TULIP_NEGLIGIBLE_FRACTION_LO 1.0e-21
#endif
#ifndef TULIP_NEGLIGIBLE_FRACTION_HI
#define TULIP_NEGLIGIBLE_FRACTION_HI 1.0e-19
#endif

namespace Tulip {

/// Positivity floor of density and pressures [code units]; see the file documentation
inline constexpr Real POSITIVITY_FLOOR = static_cast<Real>(TULIP_POSITIVITY_FLOOR);

/// Mass fractions below which a species of the stiff step is negligible, fully (LO) or not at all (HI); see above
inline constexpr Real NEGLIGIBLE_FRACTION_LO = static_cast<Real>(TULIP_NEGLIGIBLE_FRACTION_LO);
inline constexpr Real NEGLIGIBLE_FRACTION_HI = static_cast<Real>(TULIP_NEGLIGIBLE_FRACTION_HI);
static_assert(NEGLIGIBLE_FRACTION_LO >= 0.0 && (NEGLIGIBLE_FRACTION_LO == 0.0 || NEGLIGIBLE_FRACTION_HI > NEGLIGIBLE_FRACTION_LO),
              "TULIP_NEGLIGIBLE_FRACTION_HI must exceed TULIP_NEGLIGIBLE_FRACTION_LO (or LO = 0: rerouting off)");

/// Density after the positivity repair: unchanged unless negative
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real repairDensity(Real rho) { return (rho < Real(0.0)) ? POSITIVITY_FLOOR : rho; }

/// Pressure of a cell with positive density after the positivity repair: unchanged unless <= 0
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real repairPressure(Real p) { return (p <= Real(0.0)) ? POSITIVITY_FLOOR : p; }


/**
 * @brief Thermal energy density of a species for its pressure and temperature (dual energy: Bryan et al. 1995; Bryan et al.
 *        2014, ApJS 211, 19, Eq. 44; user guide, chapter "Trace Species and Dual Energy").
 * @param E       total (hydrodynamic) energy density.
 * @param ke      kinetic energy density rho u^2 / 2.
 * @param e       advanced internal energy density (component DUAL_INDEX).
 * @param select  eta_1 (tulip.dual_energy_select); negative: dual energy off.
 * @return E - ke, or e where E - ke is below select * E or not positive and e is positive.
 *
 * The total energy is never replaced: it stays the conserved variable, and the difference E - ke - e of a cell where e is
 * selected stays in E (it is dynamically negligible there, since the thermal energy is then a small part of E).
 */
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real thermalEnergy(Real E, Real ke, Real e, Real select) {
    const Real eE = E - ke;
    if (select >= Real(0.0) && e > Real(0.0) && (!(eE > Real(0.0)) || eE < select * E)) return e;
    return eE;
}

/**
 * @brief Synchronization of the advanced internal energy of all species of one cell (Bryan et al. 2014, Eq. 45, with the
 *        energy of the cell in place of the maximum over its neighbours).
 * @param u       u[s][0..NUM_FLUID_VARS-1]: conserved state of species s including the advanced internal energy u[s][DUAL_INDEX].
 * @param sync    eta_2: where e_E = E - rho u^2 / 2 is at least sync * E, the advanced internal energy is set to e_E (so that
 *                shock heating reaches it); where the advanced internal energy is not positive it is set to a positive e_E.
 *
 * Only the advanced internal energy changes: the total energy is conserved (the pressure follows from thermalEnergy).
 */
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void selectDualEnergy(int ns, Real (*u)[NUM_FLUID_VARS], const int *active, Real sync) {
    for (int s = 0; s < ns; ++s) {
        if (!active[s]) continue;
        Real *w = u[s];
        if (!(w[D_INDEX] > Real(0.0))) continue;
        const Real ke = Real(0.5) * (w[MX_INDEX] * w[MX_INDEX] + w[MY_INDEX] * w[MY_INDEX] + w[MZ_INDEX] * w[MZ_INDEX]) / w[D_INDEX];
        const Real eE = w[ENG_INDEX] - ke;
        if (eE > Real(0.0) && (eE >= sync * w[ENG_INDEX] || !(w[DUAL_INDEX] > Real(0.0)))) w[DUAL_INDEX] = eE;
    }
}

/// Outcome of repairCellSpecies for one species
enum CellRepair : int { kRepairNone = 0, kRepairDensity = 1, kRepairPressureGas = 2, kRepairPressureFloor = 3 };

/**
 * @brief Positivity repair of all species of one cell (the rule of this file).
 * @param ns      Number of species.
 * @param u       u[s][0..NUM_FLUID_VARS-1]: conserved state (rho, mx, my, mz, E) of species s; repaired in place.
 * @param active  active[s] = 0: species s is left alone and does not enter T_gas (e.g. a cell of an immersed body for that species).
 * @param tp_m    tp_m[s] = thermal_particles_s / m_s: thermal particles per unit mass.
 * @param gamma   Adiabatic index of each species.
 * @param outcome outcome[s]: a CellRepair value.
 * @param dual_select  tulip.dual_energy_select with the dual energy (negative without): the thermal energy of a species is that
 *                of thermalEnergy, so a cold cell whose pressure comes from its advanced internal energy is not repaired.
 * @return T_gas of the cell (0 if no species is healthy).
 */
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real repairCellSpecies(int ns, Real (*u)[NUM_FLUID_VARS], const int *active, const Real *tp_m, const Real *gamma, int *outcome,
                       Real dual_select = Real(-1.0)) {
    Real sum_e = 0.0, sum_c = 0.0;
    for (int s = 0; s < ns; ++s) {
        outcome[s] = kRepairNone;
        if (!active[s]) continue;
        Real *w = u[s];
        if (w[D_INDEX] < Real(0.0)) {
            w[D_INDEX] = POSITIVITY_FLOOR;
            w[MX_INDEX] = w[MY_INDEX] = w[MZ_INDEX] = Real(0.0);
            outcome[s] = kRepairDensity;
        } else if (w[D_INDEX] > Real(0.0)) {
            const Real ke = Real(0.5) * (w[MX_INDEX] * w[MX_INDEX] + w[MY_INDEX] * w[MY_INDEX] + w[MZ_INDEX] * w[MZ_INDEX]) / w[D_INDEX];
            const Real e = thermalEnergy(w[ENG_INDEX], ke, w[DUAL_INDEX], dual_select);
            if (e > Real(0.0)) {
                sum_e += e;
                sum_c += tp_m[s] * w[D_INDEX] / (gamma[s] - Real(1.0));
            } else {
                outcome[s] = kRepairPressureGas;
            }
        }
    }
    const Real T_gas = (sum_c > Real(0.0) && sum_e > Real(0.0)) ? sum_e / sum_c : Real(0.0);
    for (int s = 0; s < ns; ++s) {
        if (outcome[s] == kRepairNone) continue;
        Real *w = u[s];
        Real p = tp_m[s] * w[D_INDEX] * T_gas;
        if (!(p > Real(0.0))) {
            p = POSITIVITY_FLOOR;
            if (outcome[s] == kRepairPressureGas) outcome[s] = kRepairPressureFloor;
        }
        const Real ke = Real(0.5) * (w[MX_INDEX] * w[MX_INDEX] + w[MY_INDEX] * w[MY_INDEX] + w[MZ_INDEX] * w[MZ_INDEX]) / w[D_INDEX];
        w[ENG_INDEX] = ke + p / (gamma[s] - Real(1.0));
    }
    return T_gas;
}

} // namespace Tulip

#endif // TULIP_FLOORS_H
