#ifndef TULIP_TRACE_SPECIES_H
#define TULIP_TRACE_SPECIES_H
#pragma once

/**
 * @file TraceSpecies.H
 * @brief Trace species: groups of species that move as one fluid (user guide, chapter "Trace Species and Dual Energy").
 *
 * A species declared as a trace of a parent fluid (Species::trace_parent, key `trace` of the chemistry file) belongs to the group of
 * its parent. The mass of the group is the sum of the densities of its members (the parent's own density and its traces), and the
 * group has ONE velocity and ONE temperature:
 *
 *     u_g = sum_j m_j / sum_j rho_j,     T_g = (sum_j E_j - (1/2) rho_g u_g^2) / sum_j C_j,    C_j = tp_j rho_j / (m_j (gamma - 1)).
 *
 * Every member is stored as a species of its own (so the sources, the chemistry, the charges and the plotfiles see the same species
 * as without traces), but its momentum and energy are those of the group: rho_j u_g and C_j T_g + (1/2) rho_j u_g^2. A trace has
 * no velocity and no temperature of its own, so the velocity of a species whose density is the residual of large fluxes
 * cannot arise. The group is advanced as one fluid (the fluxes of its members are the fluxes of the group, shared by the upwind mass
 * fractions: computeFaceFluxes), and its members are brought back to the common state after every update (slaveTraceGroups, called
 * by enforceSpeciesFloors). Momentum and energy of the group are conserved exactly.
 */

#include "src/Core/Types.H"
#include "src/Core/SpeciesRegistry.H"

namespace Tulip {

/// Group of every species: root[s] = s for a full fluid or a parent, the parent's index for a trace
struct TraceGroups {
    int any{0};                          ///< 1 if a species is a trace
    int root[kMaxSpecies]{};             ///< index of the parent fluid of species s (s itself for a full fluid)
    int size[kMaxSpecies]{};             ///< number of members of the group whose root is s (1 for a full fluid, 0 for a trace)
    int charged[kMaxSpecies]{};          ///< 1 if species s is charged (its charge class; a trace has the class of its parent)
};

/// The groups of a species registry (host)
inline TraceGroups makeTraceGroups(const SpeciesRegistry &reg) {
    TraceGroups tg;
    const int ns = reg.numSpecies();
    for (int s = 0; s < ns; ++s) {
        const int p = reg.getSpecies(s).trace_parent;
        tg.root[s] = (p >= 0) ? p : s;
        tg.charged[s] = reg.getSpecies(s).is_charged ? 1 : 0;
        if (p >= 0) tg.any = 1;
    }
    for (int s = 0; s < ns; ++s) ++tg.size[tg.root[s]];
    return tg;
}

/**
 * @brief Brings the members of every group of one cell to the common velocity and temperature of the group.
 * @param ns     Number of species.
 * @param u      u[s][0..NUM_FLUID_VARS-1]: conserved state of species s; modified in place.
 * @param active active[s] = 0: species s is not touched (a cell of an immersed body for that species).
 * @param tp_m   thermal particles per unit mass of each species.
 * @param gamma  adiabatic index of each species.
 * @param tg     the groups.
 *
 * @param dual   dual energy (tulip.dual_energy): the selection of the dual energy is made for the group as a whole, with its
 *               totals (a member alone has no meaningful thermal energy between two unifications: its fluxes are shares of the
 *               group's fluxes by the upwind mass fraction, which differs between its faces).
 * @param select, sync  the thresholds of the dual energy (tulip.dual_energy_select, tulip.dual_energy_sync); a group uses select
 *               alone (see the selection below), sync is accepted for the interface.
 *
 * Runs before the positivity repair: a member whose own E_j - rho_j u_j^2 / 2 is not positive is not a defect if the thermal
 * energy of its group is positive. A group without positive thermal energy is left as it is (the positivity repair then acts on
 * its members, and a second call unifies the repaired group). The mass, momentum and total energy of the group are preserved to
 * round-off in every case (the total energy is never replaced by the advanced internal energy, Bryan et al. 2014, Sect. 4.1.1).
 */
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void slaveTraceGroups(int ns, Real (*u)[NUM_FLUID_VARS], const int *active, const Real *tp_m, const Real *gamma,
                      const TraceGroups &tg, bool dual = false, Real select = 0.0, Real sync = 1.0) {
    (void)sync;   // a group uses the single threshold select (see below)
    if (!tg.any) return;
    for (int f = 0; f < ns; ++f) {
        if (tg.size[f] < 2) continue;
        Real R = 0.0, M[3] = {0.0, 0.0, 0.0}, E = 0.0, C = 0.0, e_sum = 0.0, k_sum = 0.0;
        for (int j = 0; j < ns; ++j) {
            if (tg.root[j] != f || !active[j] || !(u[j][D_INDEX] > Real(0.0))) continue;
            R += u[j][D_INDEX];
            M[0] += u[j][MX_INDEX]; M[1] += u[j][MY_INDEX]; M[2] += u[j][MZ_INDEX];
            E += u[j][ENG_INDEX];
            e_sum += u[j][DUAL_INDEX];
            k_sum += Real(0.5) * (u[j][MX_INDEX] * u[j][MX_INDEX] + u[j][MY_INDEX] * u[j][MY_INDEX] + u[j][MZ_INDEX] * u[j][MZ_INDEX]) / u[j][D_INDEX];
            C += tp_m[j] * u[j][D_INDEX] / (gamma[j] - Real(1.0));
        }
        if (!(R > Real(0.0)) || !(C > Real(0.0))) continue;
        const Real ug[3] = {M[0] / R, M[1] / R, M[2] / R};
        // thermal energy of the group from its total energy, e_E = E - rho_g u_g^2 / 2. Dual energy: the advanced one is the sum of
        // the internal energies of the members plus the kinetic energy of their relative motion, e_a = sum e_j + (sum k_j - k_g)
        // (the relative motion the unification removes is heat). Regimes of thermalEnergy (Floors.H) with the totals of the group:
        //   select  (e_E < select E, e_a > 0): pressure from e_a; E keeps its value;
        //   otherwise:                         pressure from E, e := e_E.
        // A group has the single threshold select (sync is not used): the members must take their pressure from the same energy,
        // and the ratio (E_j - k_j) / E_j of a member whose E_j is shared by heat capacity differs from that of the group by its
        // heat capacity per mass, so a member could select its e where the group does not; with e := e_E both give one temperature.
        const Real k_g = Real(0.5) * (M[0] * ug[0] + M[1] * ug[1] + M[2] * ug[2]);
        const Real eE = E - k_g;
        bool from_e = false;   // the pressure of the group comes from the advanced internal energy
        Real e_d = eE;         // the new advanced internal energy of the group
        if (dual) {
            const Real ea = e_sum + (k_sum - k_g);
            if ((!(eE > Real(0.0)) || eE < select * E) && ea > Real(0.0)) { from_e = true; e_d = ea; }
        }
        if (!from_e && !(eE > Real(0.0))) continue;   // no positive thermal energy: the positivity repair acts
        const Real T = eE / C, T_d = e_d / C;
        const Real u2 = ug[0] * ug[0] + ug[1] * ug[1] + ug[2] * ug[2];
        for (int j = 0; j < ns; ++j) {
            if (tg.root[j] != f || !active[j] || !(u[j][D_INDEX] > Real(0.0))) continue;
            const Real r = u[j][D_INDEX];
            u[j][MX_INDEX] = r * ug[0];
            u[j][MY_INDEX] = r * ug[1];
            u[j][MZ_INDEX] = r * ug[2];
            // the total energy of the group is shared without change of its sum: by heat capacity where it gives the pressure
            // (one temperature); by mass where the advanced internal energy does (then (E_j - k_j) / E_j = e_E / E for every
            // member, so each member selects its e as the group did)
            u[j][ENG_INDEX] = (from_e ? eE * (r / R) : tp_m[j] * r * T / (gamma[j] - Real(1.0))) + Real(0.5) * r * u2;
            u[j][DUAL_INDEX] = tp_m[j] * r * T_d / (gamma[j] - Real(1.0));
        }
    }
}

/// Partner of a trace of the cell (cellTracePartners): the rest of the neutral class, of the charged class, or of the whole cell
enum : int { kCellTraceNone = -1, kCellTraceNeutral = 0, kCellTraceCharged = 1, kCellTraceWhole = 2 };

/**
 * @brief Decides, in one cell, which species are traces of the cell and which gas each follows (user guide, chapter "Trace Species and Dual Energy",
 *        Section 10). The one rule used by slaveCellTraces, the pressure-split force share (prepareAmbipolarStiff) and the shared
 *        fluxes (computeFaceFluxes).
 * @param rho    rho[s]: density of species s in the cell (negative values count as 0).
 * @param active active[s] = 0: species s takes no part (a cell of an immersed body for it); may be nullptr (all active).
 * @param frac   tulip.cell_trace; <= 0: no trace.
 * @param[out] code code[s]: kCellTraceNone for a species that is not a trace of the cell; for a trace, the rest it follows:
 *        kCellTraceNeutral / kCellTraceCharged, the species of its own charge class that are not traces, where the cell has any;
 *        kCellTraceWhole, every species that is not a trace, where its class has none.
 * @return number of traces (0 also where every species would be one: no gas to follow).
 *
 * A species is a trace where its group (itself, or its parent fluid with the parent's static traces) holds less than frac of the
 * cell's mass. It follows its own charge class because ions and neutrals move differently wherever the field matters (an ion drifts
 * with E x B and along the field, a neutral does not): a minor ion follows the ions, a minor neutral the neutrals. Where its class
 * has no abundant member (every ion is minor in the neutral, shadowed atmosphere of a planet), the species is collision-dominated
 * and follows the whole gas. What any trace loses is only its own motion relative to the gas it follows: the forces on it are still
 * computed with its own charge-to-mass ratio, and their momentum stays in that gas.
 */
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
int cellTracePartners(int ns, const Real *rho, const int *active, const TraceGroups &tg, Real frac, int *code) {
    for (int s = 0; s < ns; ++s) code[s] = kCellTraceNone;
    if (!(frac > Real(0.0))) return 0;
    Real rc = 0.0, Rg[kMaxSpecies];
    for (int s = 0; s < ns; ++s) Rg[s] = 0.0;
    for (int s = 0; s < ns; ++s) {
        if ((active && !active[s]) || !(rho[s] > Real(0.0))) continue;
        rc += rho[s];
        Rg[tg.root[s]] += rho[s];
    }
    if (!(rc > Real(0.0))) return 0;
    int is_trace[kMaxSpecies], has_rest[2] = {0, 0}, n_trace = 0, n_rest = 0;
    for (int s = 0; s < ns; ++s) {
        is_trace[s] = 0;
        if ((active && !active[s]) || !(rho[s] > Real(0.0))) continue;
        if (Rg[tg.root[s]] < frac * rc) { is_trace[s] = 1; ++n_trace; }
        else { has_rest[tg.charged[s] ? 1 : 0] = 1; ++n_rest; }
    }
    if (n_trace == 0 || n_rest == 0) return 0;
    for (int s = 0; s < ns; ++s) {
        if (!is_trace[s]) continue;
        const int c = tg.charged[s] ? 1 : 0;
        code[s] = has_rest[c] ? c : kCellTraceWhole;
    }
    return n_trace;
}

/// True if species s (not a trace, code[s] = kCellTraceNone) belongs to the rest that the traces with partner p follow
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
bool inCellTraceRest(int s, int p, const int *code, const TraceGroups &tg) {
    if (code[s] != kCellTraceNone) return false;
    return (p == kCellTraceWhole) || ((tg.charged[s] ? 1 : 0) == p);
}

/**
 * @brief Traces of the cell (user guide, chapter "Trace Species and Dual Energy"): a species whose group holds less than the fraction `frac`
 *        of the cell's mass (tulip.cell_trace, a numerical threshold) takes the velocity and the temperature of the gas it follows
 *        (cellTracePartners: the rest of its own charge class, or the whole gas where its class has no abundant member), in that
 *        cell, for that step.
 * @return 1 if the cell was changed.
 *
 * Why. A full fluid can be a negligible part of a cell (an ion at 1e-8 - 1e-34 of the mass in the neutral, shadowed atmosphere of a
 * planet): its velocity and temperature are then the residuals of large fluxes, and the hydro step or the stiff step drive them to
 * values the gas cannot have (hydrogen-helium escape, 3D: He+ at 2e5 code units of velocity). Its friction with the gas is strong
 * (nu dt ~ 1e4 there), so the velocity and temperature of the gas are what the physics gives it as well; the decision is made per
 * cell, so the same species is a full fluid where it is abundant.
 *
 * Conservation. For each partner p, with its rest R_p and its traces T_p: every trace takes u* = P_V / rho_V, the velocity of the gas
 * V_p it follows (its class, traces included; the whole cell for p = whole); the momentum the traces gain, dP = rho_T u* - P_T, is
 * taken from the members of R_p by mass (each keeps its velocity relative to the others, shifted by -dP / rho_R). Traces and rest
 * then mix thermally: with Eth = sum_{T,R} (E - k_new) (their thermal energies plus the kinetic energy of the relative motion that
 * is removed), every trace takes T* = Eth / (C_T + C_R) and the members of R_p their thermal energies scaled by C_R T* / e_R (they
 * keep their temperature ratios), so traces and rest end at one temperature. T* lies between the old temperatures and is positive;
 * for a true trace (C_T << C_R) it is the temperature of the rest. Mass, momentum and total energy of the cell are unchanged to
 * round-off. With the dual energy the advanced internal energies follow: a trace's e is C_t T*, a member of R_p receives the change
 * of its thermal energy in e as well. The partners are treated in the order neutral, charged, whole; the rests of the first two are
 * disjoint, the whole rest contains both.
 *
 * Nothing is done where no group is a trace, where every group is (no gas to follow), or where a rest has no positive thermal energy
 * (the positivity repair acts first). Called after slaveTraceGroups, so a group's members already share one state.
 */
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
int slaveCellTraces(int ns, Real (*u)[NUM_FLUID_VARS], const int *active, const Real *tp_m, const Real *gamma,
                    const TraceGroups &tg, Real frac, bool dual) {
    if (!(frac > Real(0.0))) return 0;
    Real rho_s[kMaxSpecies];
    int act[kMaxSpecies], code[kMaxSpecies];
    for (int s = 0; s < ns; ++s) {
        act[s] = active[s] && (u[s][D_INDEX] > Real(0.0));
        rho_s[s] = u[s][D_INDEX];
    }
    if (cellTracePartners(ns, rho_s, act, tg, frac, code) == 0) return 0;
    int changed = 0;
    for (int p = kCellTraceNeutral; p <= kCellTraceWhole; ++p) {
        int n_trace = 0;
        for (int s = 0; s < ns; ++s) n_trace += (code[s] == p);
        if (n_trace == 0) continue;
        // the gas followed (V), the rest (R) and the traces (T) of partner p
        Real rho_V = 0.0, PV[3] = {0.0, 0.0, 0.0}, rho_T = 0.0, PT[3] = {0.0, 0.0, 0.0}, rho_R = 0.0, eR = 0.0, CR = 0.0;
        for (int s = 0; s < ns; ++s) {
            if (!act[s]) continue;
            const bool inT = (code[s] == p), inR = inCellTraceRest(s, p, code, tg);
            const bool inV = (p == kCellTraceWhole) || ((tg.charged[s] ? 1 : 0) == p);
            const Real r = u[s][D_INDEX];
            if (inV) { rho_V += r; PV[0] += u[s][MX_INDEX]; PV[1] += u[s][MY_INDEX]; PV[2] += u[s][MZ_INDEX]; }
            if (inT) { rho_T += r; PT[0] += u[s][MX_INDEX]; PT[1] += u[s][MY_INDEX]; PT[2] += u[s][MZ_INDEX]; }
            if (inR) {
                rho_R += r;
                const Real k = Real(0.5) * (u[s][MX_INDEX] * u[s][MX_INDEX] + u[s][MY_INDEX] * u[s][MY_INDEX] + u[s][MZ_INDEX] * u[s][MZ_INDEX]) / r;
                eR += u[s][ENG_INDEX] - k;
                CR += tp_m[s] * r / (gamma[s] - Real(1.0));
            }
        }
        if (!(rho_V > Real(0.0)) || !(rho_R > Real(0.0)) || !(eR > Real(0.0)) || !(CR > Real(0.0))) continue;
        const Real us[3] = {PV[0] / rho_V, PV[1] / rho_V, PV[2] / rho_V};
        const Real dP[3] = {rho_T * us[0] - PT[0], rho_T * us[1] - PT[1], rho_T * us[2] - PT[2]};
        // the new momenta (traces: rho u*; rest: shifted by -dP by mass) and the thermal energy of traces and rest together,
        // Eth = sum (E - k_new): their thermal energies and the kinetic energy of the relative motion that is removed
        Real E_old = 0.0, K_new = 0.0, CT = 0.0;
        Real mnew[kMaxSpecies][3];
        for (int s = 0; s < ns; ++s) {
            if (!act[s]) continue;
            const bool inT = (code[s] == p), inR = inCellTraceRest(s, p, code, tg);
            if (!inT && !inR) continue;
            const Real r = u[s][D_INDEX];
            E_old += u[s][ENG_INDEX];
            for (int d = 0; d < 3; ++d) mnew[s][d] = inT ? r * us[d] : u[s][MX_INDEX + d] - (r / rho_R) * dP[d];
            K_new += Real(0.5) * (mnew[s][0] * mnew[s][0] + mnew[s][1] * mnew[s][1] + mnew[s][2] * mnew[s][2]) / r;
            if (inT) CT += tp_m[s] * r / (gamma[s] - Real(1.0));
        }
        const Real Eth = E_old - K_new;
        if (!(Eth > Real(0.0))) continue;
        // thermal mixing: traces and rest end at one temperature T* = Eth / (C_T + C_R), energy conserved; the traces take T*, the
        // members of the rest keep their temperature ratios (thermal energies scaled by C_R T* / e_R). T* lies between the old
        // temperatures and is positive; for a true trace (C_T << C_R) it is the temperature of the rest. Imposing the rest's
        // temperature on the traces and giving the difference back to the rest failed where a trace holds more heat capacity than
        // its rest (H at 5e-5 of the cell following He at 1e-4, hydrogen-helium planet in a stellar wind): the rest's thermal energy went
        // negative, and the repair to the gas temperature followed by the next call doubled the rest's excess at every call.
        const Real Tstar = Eth / (CT + CR);
        const Real scale = CR * Tstar / eR;
        for (int s = 0; s < ns; ++s) {
            if (!act[s]) continue;
            const bool inT = (code[s] == p), inR = inCellTraceRest(s, p, code, tg);
            if (!inT && !inR) continue;
            const Real r = u[s][D_INDEX];
            const Real k_old = Real(0.5) * (u[s][MX_INDEX] * u[s][MX_INDEX] + u[s][MY_INDEX] * u[s][MY_INDEX] + u[s][MZ_INDEX] * u[s][MZ_INDEX]) / r;
            const Real e_old = u[s][ENG_INDEX] - k_old;
            u[s][MX_INDEX] = mnew[s][0]; u[s][MY_INDEX] = mnew[s][1]; u[s][MZ_INDEX] = mnew[s][2];
            const Real k_new = Real(0.5) * (mnew[s][0] * mnew[s][0] + mnew[s][1] * mnew[s][1] + mnew[s][2] * mnew[s][2]) / r;
            const Real e_new = inT ? tp_m[s] * r * Tstar / (gamma[s] - Real(1.0)) : e_old * scale;
            u[s][ENG_INDEX] = e_new + k_new;
            if (dual) u[s][DUAL_INDEX] = inT ? e_new : u[s][DUAL_INDEX] + (e_new - e_old);
        }
        changed = 1;
    }
    return changed;
}

} // namespace Tulip

#endif // TULIP_TRACE_SPECIES_H
