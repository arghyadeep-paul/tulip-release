#ifndef TULIP_AMBIPOLAR_SPLIT_SOURCE_H
#define TULIP_AMBIPOLAR_SPLIT_SOURCE_H

#pragma once

/**
 * @file AmbipolarSplitSource.H
 * @brief Stiff part of the ambipolar force (electron_model = evolved, at least two species of which one is charged).
 *
 * The ambipolar force on ion species s is f_s F_a, F_a = -grad p_e, f_s = Z_s n_s / n_e. Per unit mass this is
 * Z_s grad(p_e) / (n_e m_s), independent of the density of the species and of the neutral gas around it: a trace ion, or the
 * plasma of a weakly ionized gas, feels the full electron pressure gradient. Where the ions are collisionally locked to a dense
 * gas (charge exchange with the parent neutral, for example) their physical drift is a / nu, but an explicit force over a
 * hydrodynamic step accelerates them to a dt, which can exceed their sound and flow speeds by orders of magnitude.
 *
 * TULIP therefore splits the ambipolar force (assembleRHS, SolverRHS.cpp):
 *   - the hydrodynamic step gives F_a to ALL species by their mass, w_s F_a with w_s = rho_s / rho (neutrals included: the same,
 *     bounded acceleration F_a / rho for the whole gas; total force and its conservation unchanged). F_a is the divergence of the
 *     face p_e, stored in its own stress components (FluxLayout::pe), so at a coarse-fine interface the refluxed p_e and, with
 *     subcycling, the reflux correction of p_e act by mass as well: no part of the force reaches an ion explicitly with f_s;
 *   - this stiff source adds the remainder G_s = (f_s - w_s) F_a (f_s = 0 for a neutral) and its work u_s . G_s, integrated
 *     implicitly by CVODE together with the collisions, so every species reaches the velocity that the force and the collisions
 *     allow together. Collisionless species get exactly f_s F_a over the step (up to the splitting error).
 * sum_s G_s = 0 in every cell (sum_s f_s = sum_s w_s = 1): momentum is conserved exactly. f_s and w_s are evaluated from the
 * current state of the integration; F_a is frozen over the stiff half step (as the photon flux of the photoionization engine):
 * it is -grad p_e of the state at the start of the half step (AmrMultifluidSolver::prepareAmbipolarStiff), i.e. of t^n and of
 * t^(n+1) for the two half steps of a step, which keeps the Strang splitting second order.
 * Energy: the hydrodynamic step withholds the work of the remainder from the total-energy budget (energy correction) and stores
 * it; the stiff half steps inject exactly that energy (rate P, the 4th input component), so the total energy is conserved
 * exactly between regrids (see computeRHS).
 * With one species (a single-ion plasma) f_s = w_s = 1 and there is no split; without evolved electrons F_a has no p_e part.
 *
 * Pressure split (tulip.pressure_split): the same construction for the partial-pressure forces A_s = -grad p_s of the species
 * themselves. The hydrodynamic step gives every species w_s A, A = sum_j A_j (the force of the total gas pressure, by mass); this
 * source adds the remainder A_s - w_s A and its work, so the diffusion of collisionally coupled species is the drift A_s / nu of
 * the friction instead of the explicit A_s dt of a step (an error of order nu dt otherwise). The A_s are components 4 + 3 s ..
 * 6 + 3 s of the input (central differences of the cell pressures at the start of the half step); the work withheld by the
 * hydrodynamic step is part of the same energy rate P. sum_s (A_s - w_s A) = 0: momentum is conserved exactly. Active in any
 * cell with two species or more, charged or not.
 * (Design and tests: user guide, chapter "Collisionally Coupled Species".)
 *
 * References:
 *   Pannekoek (1922), Bull. Astron. Inst. Netherlands 1, 107; Rosseland (1924), MNRAS 84, 720: the ambipolar electric field.
 *   Strang (1968), SIAM J. Numer. Anal. 5, 506: symmetric splitting.
 */

#include "src/Physics/Sources/SourceTerm.H"
#include "src/Physics/Sources/ElectronCoupling.H"
#include "src/Core/EquationTarget.H"

#include <AMReX_MultiFab.H>
#include <iomanip>
#include <sstream>

namespace Tulip {

class AmbipolarSplitSource : public SourceTerm {
public:
    /// @param force per-level input (AmrMultifluidSolver::m_ambipolar_force: -grad p_e (+ j x B), the energy rate P of the
    ///              withheld work and, with the pressure split, -grad p_s of every species s in components 4 + 3 s .. 6 + 3 s),
    ///              owned by the solver, filled before every stiff half step and valid for the whole run
    explicit AmbipolarSplitSource(const amrex::Vector<amrex::MultiFab>* force) : m_force(force) {}

    bool isStiff() const override { return true; }
    std::string name() const override { return "AmbipolarSplitSource"; }

    void setFabContext(const amrex::MFIter& mfi, int lev) override {
        // (not FabArray::ok(): it opens an MFIter, and this is called inside the solver's MFIter loop)
        const int nc = (m_force != nullptr && lev < static_cast<int>(m_force->size())) ? (*m_force)[lev].nComp() : 0;
        m_have = (nc >= 4) && (nc <= kNMax) && ((nc - 4) % 3 == 0);
        m_ncomp = m_have ? nc : 4;
        if (m_have) m_arr = (*m_force)[lev].const_array(mfi);
    }

    void setCellContext(int i, int j, int k, int lev) override {
        amrex::ignore_unused(lev);
        m_any = false;
        for (int c = 0; c < m_ncomp; ++c) {
            m_F[c] = m_have ? m_arr(i, j, k, c) : Real(0.0);
            m_any = m_any || (m_F[c] != 0.0);
        }
    }

    bool isActive(const SpeciesRegistry& registry, const Real* y) const override {
        if (!m_any) return false;
        StateVectorView state(y, registry.numSpecies());
        int n = 0, nq = 0;
        for (int s = 0; s < registry.numSpecies(); ++s) {
            if (state.getSpeciesConserved(s).rho > 0.0) {
                ++n;
                if (registry.getSpecies(s).is_charged) ++nq;
            }
        }
        return (n >= 2) && ((nq >= 1) || (m_ncomp > 4));
    }

    /**
     * Momentum: G_s = (f_s - w_s) F_a (+ A_s - w_s sum_j A_j with the pressure split). Energy: the source injects exactly the rate P (the work that the hydrodynamic step withheld
     * from the total-energy budget), so the total energy is conserved exactly. Each species receives the work of its force,
     * u_s . G_s (so its thermal energy is not changed by the force), and the difference P - sum_s u_s . G_s, of second order in the
     * time step, is shared by all components with TULIP's rule of a heat gain (heat capacity) or a debit (thermal energy), see
     * defaultEnergyRouting.
     */
    void computeRHS(const SpeciesRegistry& registry, const Real* y, Real* dydt, Real time) const override {
        amrex::ignore_unused(time);
        const int num_sp = registry.numSpecies();
        StateVectorView state(y, num_sp);
        Real qtot = 0.0, rho_all = 0.0;
        for (int s = 0; s < num_sp; ++s) {
            const auto& sp = registry.getSpecies(s);
            const Real rho = state.getSpeciesConserved(s).rho;
            if (!(rho > 0.0)) continue;
            rho_all += rho;
            if (sp.is_charged) qtot += sp.q_over_m * rho;
        }
        if (!(rho_all > 0.0)) return;
        const bool with_p = (m_ncomp >= 4 + 3 * num_sp);
        if (!(qtot > 0.0) && !with_p) return;
        Real At[3] = {0.0, 0.0, 0.0};
        if (with_p) {
            for (int s = 0; s < num_sp; ++s)
                for (int c = 0; c < 3; ++c) At[c] += m_F[4 + 3 * s + c];
        }
        Real work = 0.0;
        for (int s = 0; s < num_sp; ++s) {
            const auto& sp = registry.getSpecies(s);
            const SpeciesConservedState c = state.getSpeciesConserved(s);
            if (!(c.rho > 0.0)) continue;
            const Real wsm = c.rho / rho_all;
            const Real fs = (sp.is_charged && qtot > 0.0) ? sp.q_over_m * c.rho / qtot : Real(0.0);
            const Real g = (qtot > 0.0) ? fs - wsm : Real(0.0);                  // f_s - w_s
            Real G[3] = {g * m_F[0], g * m_F[1], g * m_F[2]};
            if (with_p) {
                for (int d = 0; d < 3; ++d) G[d] += m_F[4 + 3 * s + d] - wsm * At[d];
            }
            const Real ws = (c.mx * G[0] + c.my * G[1] + c.mz * G[2]) / c.rho;
            work += ws;
            addRate(dydt, EquationTarget{TargetType::SpeciesMomentumX, s}, num_sp, G[0]);
            addRate(dydt, EquationTarget{TargetType::SpeciesMomentumY, s}, num_sp, G[1]);
            addRate(dydt, EquationTarget{TargetType::SpeciesMomentumZ, s}, num_sp, G[2]);
            addRate(dydt, EquationTarget{TargetType::SpeciesEnergy, s}, num_sp, ws);
        }
        const Real mismatch = m_F[3] - work;
        if (mismatch == 0.0) return;
        const ElectronCellState cell = computeElectronCellState(state, registry);
        const bool gain = (mismatch > 0.0);
        Real w[kMaxSpecies];
        Real wsum = 0.0;
        for (int s = 0; s < num_sp; ++s) {
            const Real gm1 = cell.gamma[s] - 1.0;
            w[s] = !(cell.rho[s] > 0.0) ? Real(0.0) : (gain ? cell.dof[s] * cell.n[s] / gm1 : amrex::max(cell.p[s], Real(0.0)) / gm1);
            wsum += w[s];
        }
        Real we = 0.0;
        if (cell.electrons_evolved) {
            const Real gm1 = cell.gamma_e - 1.0;
            we = gain ? cell.n_e / gm1 : amrex::max(cell.p_e, Real(0.0)) / gm1;
            wsum += we;
        }
        if (!(wsum > 0.0)) return;
        const Real scale = mismatch / wsum;
        for (int s = 0; s < num_sp; ++s) {
            if (w[s] > 0.0) addRate(dydt, EquationTarget{TargetType::SpeciesEnergy, s}, num_sp, w[s] * scale);
        }
        if (we > 0.0) addRate(dydt, EquationTarget{TargetType::ElectronEnergy}, num_sp, we * scale);
    }

    /// The frozen inputs of the cell: the ambipolar/Lorentz force F_a, the energy rate P of the withheld work and, with the
    /// pressure split, the pressure (+ source) force A_s of every species (prepareAmbipolarStiff)
    std::string describeCell(const SpeciesRegistry& registry) const override {
        if (!m_any) return std::string();
        std::ostringstream o;
        o << std::setprecision(3) << "frozen force F_a = (" << m_F[0] << ", " << m_F[1] << ", " << m_F[2] << "), energy rate P = " << m_F[3];
        const int ns = registry.numSpecies();
        if (m_ncomp >= 4 + 3 * ns) {
            o << "; pressure-split forces A_s:";
            for (int s = 0; s < ns; ++s)
                o << " " << registry.getSpecies(s).name << " (" << m_F[4 + 3 * s] << ", " << m_F[5 + 3 * s] << ", " << m_F[6 + 3 * s] << ")";
        }
        return o.str();
    }
private:
    const amrex::Vector<amrex::MultiFab>* m_force{nullptr};
    bool m_have{false};
    amrex::Array4<const Real> m_arr{};
    static constexpr int kNMax = 4 + 3 * kMaxSpecies;
    int m_ncomp{4};
    bool m_any{false};
    Real m_F[kNMax]{};
};

} // namespace Tulip

#endif // TULIP_AMBIPOLAR_SPLIT_SOURCE_H
