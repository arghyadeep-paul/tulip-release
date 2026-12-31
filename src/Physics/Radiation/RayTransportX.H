#ifndef TULIP_RAY_TRANSPORT_X_H
#define TULIP_RAY_TRANSPORT_X_H

/**
 * @file RayTransportX.H
 * @brief Photon transport along +x through a block-structured AMR hierarchy (rays enter at x_min).
 *
 * The photon flux F_b(x; y, z) of every spectral bin b obeys, along a straight ray,
 *
 *     F_out = F_in * T,        T = exp(-alpha_b dx_lev)      (T = 0 in an opaque internal-boundary cell)
 *
 * on the composite grid. The transport is exact for the discrete transmissions it is given (the
 * caller supplies T per cell and bin, see PhotoChemistry::computeTransmission) and obeys these rules,
 * all of which conserve the photon number flux through every cell face:
 *
 *   1. Uncovered cell:      F_out = F_in * T.
 *   2. Cell covered by a finer level: F_out is the average over the r_y * r_z fine cells of the
 *      fine F_out of the last fine layer of the covered cell (restriction, fine -> coarse).
 *   3. F_in of a cell is the F_out of its upstream neighbour at the shared face:
 *        - same level: that neighbour's F_out;
 *        - coarser neighbour: the coarse face flux, injected unchanged into every fine sub-face;
 *        - upstream domain face: F0_b(y, z, t) from the inflow functor.
 *
 * Consequently (i) the photon number crossing any x-plane of the composite grid equals the incident
 * number minus the photons absorbed upstream, to round-off, (ii) a structure resolved only on the
 * finest level casts its resolved shadow onto downstream coarse cells (area-averaged transmission of
 * the fine pencils), and (iii) this holds for any number of coarse -> fine -> coarse crossings.
 *
 * Parallel solution: every operation is linear in F and each dependency points upstream (-x), so
 * the composite problem is solved by passes (ghost exchange, per-box pencil sweep, restriction)
 * until no value changes. Within a pass every rank sweeps its own boxes of a level in order of
 * increasing x, and a box first takes the flux that its local upstream boxes have just produced in
 * this pass (Gauss-Seidel order); fluxes from boxes on other ranks come from the ghost exchange at
 * the start of the pass (Jacobi). The fixed point and the arithmetic of every cell are those of a
 * sequential sweep, so the result does not depend on the order or on the decomposition; only the
 * number of passes does: it is bounded by the longest chain of rank changes (and fine -> coarse
 * transitions) along a ray, plus one confirming pass. Converged bins drop out of later passes.
 *
 * x must not be periodic (rays do not wrap). y and z may be periodic.
 *
 * References:
 *   Abel, Norman & Madau (1999), ApJ 523, 66; Mellema, Iliev, Alvarez & Shapiro (2006), New Astron. 11, 374:
 *     photon-conserving transport (the number of photons removed by a cell is F_in (1 - T) for any optical depth).
 */

#include "src/Core/Types.H"

#include <AMReX_MultiFab.H>
#include <AMReX_iMultiFab.H>
#include <AMReX_Geometry.H>
#include <AMReX_MultiFabUtil.H>
#include <AMReX_Reduce.H>
#include <AMReX_ParallelDescriptor.H>

#include <algorithm>
#include <utility>
#include <cmath>
#include <vector>

namespace Tulip {

/// Photon budget of the last solve [photons per code time, summed over the cross section]
struct PhotonBudget {
    std::vector<Real> inflow;        ///< entering through the x_min face
    std::vector<Real> outflow;       ///< leaving through the x_max face
    std::vector<Real> gas_absorbed;  ///< absorbed in non-opaque cells (transport estimate)
    std::vector<Real> body_absorbed; ///< absorbed by opaque internal-boundary cells (T = 0)

    Real total(const std::vector<Real>& v) const {
        Real s = 0.0;
        for (Real x : v) s += x;
        return s;
    }
    /// |inflow - outflow - gas - body| / inflow; zero to round-off when the transport is conservative
    Real relativeImbalance() const {
        const Real in = total(inflow);
        if (in <= 0.0) return 0.0;
        return std::abs(in - total(outflow) - total(gas_absorbed) - total(body_absorbed)) / in;
    }
};

class RayTransportX {
public:
    /// Per-level storage
    struct LevelData {
        amrex::MultiFab tr;       ///< transmission T per cell and bin (filled by the caller)
        amrex::MultiFab fin;      ///< photon flux entering each cell
        amrex::MultiFab fout;     ///< photon flux leaving each cell through +x (1 ghost layer in x)
        amrex::iMultiFab cover;   ///< 1 where the cell is covered by the next finer level
        amrex::MultiFab cg;       ///< coarse upstream fluxes for the x-lo ghost layer (lev > 0)
        amrex::MultiFab rs;       ///< restriction staging on the coarsened grids of this level (lev > 0)
        amrex::MultiFab rc;       ///< restricted values on the parent level
        amrex::BoxArray ba;
        amrex::DistributionMapping dm;
        amrex::BoxArray fine_ba;
        amrex::BoxArray parent_ba;
        amrex::DistributionMapping parent_dm;
        amrex::IntVect ratio{AMREX_D_DECL(1, 1, 1)}; ///< refinement ratio to the parent level
        /// Local boxes (global indices) in order of increasing x: the sweep order within a pass
        std::vector<int> sweep_order;
        /// For every local box (same position as in sweep_order): the local upstream boxes of the same level and the
        /// part of the box's x-lo ghost layer that each of them covers (copied before the box is swept)
        std::vector<std::vector<std::pair<int, amrex::Box>>> local_upstream;
    };

    /// Number of levels with allocated data
    int numLevels() const { return static_cast<int>(m_lev.size()); }

    LevelData& level(int lev) { return m_lev[lev]; }
    const LevelData& level(int lev) const { return m_lev[lev]; }

    bool hasLevel(int lev) const { return lev >= 0 && lev < numLevels() && (m_lev[lev].fin.size() > 0); }

    /// Photon flux entering the cells of level lev (nbins components)
    const amrex::MultiFab& fluxIn(int lev) const { return m_lev[lev].fin; }
    /// Transmission of the cells of level lev
    const amrex::MultiFab& transmission(int lev) const { return m_lev[lev].tr; }

    int lastPassCount() const { return m_last_passes; }

    /// One level that holds only the fluxes entering the cells; they are computed by the caller (spherical shell)
    amrex::MultiFab& defineFluxOnly(const amrex::BoxArray& ba, const amrex::DistributionMapping& dm, int nbins) {
        m_nbins = nbins;
        m_lev.resize(1);
        if (m_lev[0].ba != ba || m_lev[0].dm != dm || m_lev[0].fin.nComp() != nbins) {
            m_lev[0].ba = ba;
            m_lev[0].dm = dm;
            m_lev[0].fin.define(ba, dm, nbins, 0);
        }
        return m_lev[0].fin;
    }

    /**
     * @brief (Re)allocates the level data for the current grids; keeps existing data when the grids are unchanged.
     * @param geom Geometry of every level
     * @param ba, dm Grids of every level
     */
    void define(const amrex::Vector<amrex::Geometry>& geom,
                const amrex::Vector<amrex::BoxArray>& ba,
                const amrex::Vector<amrex::DistributionMapping>& dm,
                int nbins)
    {
        const int nlev = static_cast<int>(ba.size());
        if (geom[0].isPeriodic(0)) {
            amrex::Abort("RayTransportX: radiation is transported along +x and requires a non-periodic x direction");
        }
        m_nbins = nbins;
        m_lev.resize(nlev);
        const amrex::IntVect ng_x(AMREX_D_DECL(1, 0, 0));
        for (int lev = 0; lev < nlev; ++lev) {
            auto& L = m_lev[lev];
            amrex::BoxArray fba = (lev < nlev - 1) ? ba[lev + 1] : amrex::BoxArray();
            amrex::IntVect ratio(AMREX_D_DECL(1, 1, 1));
            if (lev > 0) {
                for (int d = 0; d < AMREX_SPACEDIM; ++d) {
                    ratio[d] = std::max(1, static_cast<int>(std::lround(geom[lev - 1].CellSize(d) / geom[lev].CellSize(d))));
                }
            }
            const bool same = (L.fin.size() > 0) && L.ba == ba[lev] && L.dm == dm[lev] && L.fine_ba == fba &&
                              (lev == 0 || (L.parent_ba == ba[lev - 1] && L.parent_dm == dm[lev - 1])) &&
                              L.ratio == ratio && L.fin.nComp() == nbins;
            if (same) continue;
            L.ba = ba[lev];
            L.dm = dm[lev];
            L.fine_ba = fba;
            if (lev > 0) { L.parent_ba = ba[lev - 1]; L.parent_dm = dm[lev - 1]; }
            L.ratio = ratio;
            L.tr.define(ba[lev], dm[lev], nbins, 0);
            L.fin.define(ba[lev], dm[lev], nbins, 0);
            L.fout.define(ba[lev], dm[lev], nbins, ng_x);
            L.tr.setVal(1.0);
            L.fin.setVal(0.0);
            L.fout.setVal(0.0);
            if (lev < nlev - 1) {
                const amrex::IntVect rr = refRatio(geom, lev + 1);
                L.cover = amrex::makeFineMask(ba[lev], dm[lev], ba[lev + 1], rr, 0, 1);
            } else {
                L.cover.clear();
            }
            buildSweepOrder(L);
            if (lev > 0) {
                amrex::BoxArray cba = ba[lev];
                cba.coarsen(ratio);
                L.cg.define(cba, dm[lev], nbins, ng_x);
                L.rs.define(cba, dm[lev], nbins, 0);
                L.rc.define(ba[lev - 1], dm[lev - 1], nbins, 0);
            } else {
                L.cg.clear();
                L.rs.clear();
                L.rc.clear();
            }
        }
    }

    /**
     * @brief Solves the transport. The transmissions level(lev).tr must have been filled.
     *
     * @tparam InflowF device callable  Real(int bin, Real y, Real z, Real time, Real F0_b)  giving the incident flux
     * @param F0 incident flux of every bin [code units], used for skipping dark bins and for the convergence scale
     */
    template <class InflowF>
    void solve(const amrex::Vector<amrex::Geometry>& geom, const std::vector<Real>& F0, Real time,
               InflowF inflow, int max_passes = 4096)
    {
        const int nlev = numLevels();
        const int nb = m_nbins;
        // Zero state; dark bins stay zero
        for (int lev = 0; lev < nlev; ++lev) {
            m_lev[lev].fout.setVal(0.0);
            m_lev[lev].fin.setVal(0.0);
        }
        std::vector<int> active;
        for (int b = 0; b < nb; ++b) {
            if (F0[b] > 0.0) active.push_back(b);
        }

        constexpr Real tol_rel = 1.0e-14;
        int pass = 0;
        while (!active.empty()) {
            ++pass;
            if (pass > max_passes) {
                amrex::Abort("RayTransportX: transport did not converge in " + std::to_string(max_passes) + " passes");
            }
            std::vector<Real> delta(nb, 0.0);

            for (int lev = 0; lev < nlev; ++lev) {
                prepareUpstream(lev, geom, active, F0, time, inflow);
                sweep(lev, active, delta);
            }
            for (int lev = nlev - 1; lev >= 1; --lev) {
                restrictToParent(lev, active, delta);
            }
            amrex::ParallelDescriptor::ReduceRealMax(delta.data(), nb);

            std::vector<int> still;
            for (int b : active) {
                if (delta[b] > tol_rel * F0[b]) still.push_back(b);
            }
            active.swap(still);
        }
        m_last_passes = pass;

        // Covered coarse cells: the entering flux is the mean of the fine entering fluxes (diagnostic only)
        for (int lev = nlev - 1; lev >= 1; --lev) {
            amrex::average_down(m_lev[lev].fin, m_lev[lev - 1].fin, 0, nb, m_lev[lev].ratio);
        }
    }

    /**
     * @brief Photon bookkeeping of the converged solution: inflow = outflow + absorbed in gas + absorbed by bodies.
     */
    PhotonBudget budget(const amrex::Vector<amrex::Geometry>& geom) const {
        const int nlev = numLevels();
        const int nb = m_nbins;
        amrex::Gpu::streamSynchronize(); // host loop over the converged fluxes
        PhotonBudget pb;
        pb.inflow.assign(nb, 0.0);
        pb.outflow.assign(nb, 0.0);
        pb.gas_absorbed.assign(nb, 0.0);
        pb.body_absorbed.assign(nb, 0.0);

        for (int lev = 0; lev < nlev; ++lev) {
            const auto& L = m_lev[lev];
            const auto& dom = geom[lev].Domain();
            const int ilo_dom = dom.smallEnd(0);
            const int ihi_dom = dom.bigEnd(0);
            Real area = 1.0;
            for (int d = 1; d < AMREX_SPACEDIM; ++d) area *= geom[lev].CellSize(d);
            const bool has_cov = (L.cover.size() > 0);

            for (amrex::MFIter mfi(L.fin); mfi.isValid(); ++mfi) {
                const amrex::Box& bx = mfi.validbox();
                auto fin = L.fin.const_array(mfi);
                auto fout = L.fout.const_array(mfi);
                auto tr = L.tr.const_array(mfi);
                amrex::Array4<const int> cov = has_cov ? L.cover.const_array(mfi) : amrex::Array4<const int>{};
                const auto lo = amrex::lbound(bx);
                const auto hi = amrex::ubound(bx);
                for (int k = lo.z; k <= hi.z; ++k) {
                    for (int j = lo.y; j <= hi.y; ++j) {
                        for (int i = lo.x; i <= hi.x; ++i) {
                            if (has_cov && cov(i, j, k)) continue;
                            for (int b = 0; b < nb; ++b) {
                                const Real fi = fin(i, j, k, b);
                                const Real t = tr(i, j, k, b);
                                if (t > 0.0) pb.gas_absorbed[b] += (fi - fout(i, j, k, b)) * area;
                                else pb.body_absorbed[b] += fi * area;
                                if (i == ilo_dom) pb.inflow[b] += fi * area;
                                if (i == ihi_dom) pb.outflow[b] += fout(i, j, k, b) * area;
                            }
                        }
                    }
                }
            }
        }
        amrex::ParallelDescriptor::ReduceRealSum(pb.inflow.data(), nb);
        amrex::ParallelDescriptor::ReduceRealSum(pb.outflow.data(), nb);
        amrex::ParallelDescriptor::ReduceRealSum(pb.gas_absorbed.data(), nb);
        amrex::ParallelDescriptor::ReduceRealSum(pb.body_absorbed.data(), nb);
        return pb;
    }

    /// Refinement ratio between level lev-1 and lev from the cell sizes
    static amrex::IntVect refRatio(const amrex::Vector<amrex::Geometry>& geom, int lev) {
        amrex::IntVect r(AMREX_D_DECL(1, 1, 1));
        for (int d = 0; d < AMREX_SPACEDIM; ++d) {
            r[d] = std::max(1, static_cast<int>(std::lround(geom[lev - 1].CellSize(d) / geom[lev].CellSize(d))));
        }
        return r;
    }

    // ---------------------------------------------------------------------------------------
    // Pass building blocks (public: device lambdas must not live in private member functions)
    // ---------------------------------------------------------------------------------------

    /// Fills the x-lo ghost layer of fout of level lev: neighbouring same-level boxes, else coarse injection, else inflow
    template <class InflowF>
    void prepareUpstream(int lev, const amrex::Vector<amrex::Geometry>& geom, const std::vector<int>& active,
                         const std::vector<Real>& F0, Real time, InflowF inflow)
    {
        auto& L = m_lev[lev];
        const int nb = m_nbins;
        L.fout.setBndry(-1.0, 0, nb);
        L.fout.FillBoundary(0, nb, geom[lev].periodicity());
        if (lev > 0) {
            L.cg.setVal(0.0);
            L.cg.ParallelCopy(m_lev[lev - 1].fout, 0, 0, nb, amrex::IntVect(0),
                              amrex::IntVect(AMREX_D_DECL(1, 0, 0)), geom[lev - 1].periodicity());
        }

        const int ilo_dom = geom[lev].Domain().smallEnd(0);
        const auto prob_lo = geom[lev].ProbLoArray();
        const auto dxv = geom[lev].CellSizeArray();
        const amrex::IntVect ratio = L.ratio;
        const bool has_coarse = (lev > 0);

        for (amrex::MFIter mfi(L.fout); mfi.isValid(); ++mfi) {
            const amrex::Box& bx = mfi.validbox();
            const int ilo = bx.smallEnd(0);
            amrex::Box gb = bx;
            gb.setSmall(0, ilo - 1);
            gb.setBig(0, ilo - 1);
            auto fo = L.fout.array(mfi);
            amrex::Array4<const Real> cg = has_coarse ? L.cg.const_array(mfi) : amrex::Array4<const Real>{};
            for (int b : active) {
                const Real f0b = F0[b];
                amrex::ParallelFor(gb, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
                    if (fo(i, j, k, b) >= 0.0) return;   // filled from a same-level neighbour
                    Real v;
                    if (i < ilo_dom) {
                        const Real y = cellCoord(prob_lo, dxv, 1, j);
#if (AMREX_SPACEDIM == 3)
                        const Real z = prob_lo[2] + (k + 0.5) * dxv[2];
#else
                        const Real z = 0.0;
#endif
                        v = inflow(b, y, z, time, f0b);
                    } else {
                        const int ic = amrex::coarsen(i, ratio[0]);
#if (AMREX_SPACEDIM >= 2)
                        const int jc = amrex::coarsen(j, ratio[1]);
#else
                        const int jc = 0;
#endif
#if (AMREX_SPACEDIM == 3)
                        const int kc = amrex::coarsen(k, ratio[2]);
#else
                        const int kc = 0;
#endif
                        v = cg(ic, jc, kc, b);
                    }
                    fo(i, j, k, b) = v;
                });
            }
        }
    }

    /// Sweeps the pencils of every box of level lev in +x (rule 1 and rule 3). The local boxes are swept in order of
    /// increasing x; before a box is swept, the part of its x-lo ghost layer that belongs to a local upstream box is
    /// refreshed with the flux that box produced in this pass (ghost values from other ranks are those of the exchange
    /// at the start of the pass). Kernels are issued in this order on one stream, so the order also holds on a GPU.
    void sweep(int lev, const std::vector<int>& active, std::vector<Real>& delta) {
        auto& L = m_lev[lev];
        const bool has_cov = (L.cover.size() > 0);
        const int nloc = static_cast<int>(L.sweep_order.size());
        for (int b : active) {
            amrex::ReduceOps<amrex::ReduceOpMax> reduce_op;
            amrex::ReduceData<Real> reduce_data(reduce_op);
            using ReduceTuple = typename decltype(reduce_data)::Type;
            for (int n = 0; n < nloc; ++n) {
                const int K = L.sweep_order[n];
                auto fo = L.fout.array(K);
                for (const auto& [Kup, ovl] : L.local_upstream[n]) {
                    auto fup = L.fout.const_array(Kup);
                    amrex::ParallelFor(ovl, [=] AMREX_GPU_DEVICE(int i, int j, int k) {
                        fo(i, j, k, b) = fup(i, j, k, b);
                    });
                }
                const amrex::Box& bx = L.ba[K];
                const int ilo = bx.smallEnd(0);
                const int ihi = bx.bigEnd(0);
                amrex::Box col = bx;
                col.setBig(0, ilo);
                auto fi = L.fin.array(K);
                auto tr = L.tr.const_array(K);
                amrex::Array4<const int> cov = has_cov ? L.cover.const_array(K) : amrex::Array4<const int>{};
                reduce_op.eval(col, reduce_data, [=] AMREX_GPU_DEVICE(int, int j, int k) -> ReduceTuple {
                    Real F = fo(ilo - 1, j, k, b);
                    Real dmax = 0.0;
                    for (int i = ilo; i <= ihi; ++i) {
                        if (has_cov && cov(i, j, k)) {
                            fi(i, j, k, b) = F;
                            F = fo(i, j, k, b);   // restricted value of the covered cell
                        } else {
                            const Real fnew = F * tr(i, j, k, b);
                            dmax = amrex::max(dmax, amrex::Math::abs(fnew - fo(i, j, k, b)));
                            fi(i, j, k, b) = F;
                            fo(i, j, k, b) = fnew;
                            F = fnew;
                        }
                    }
                    return {dmax};
                });
            }
            ReduceTuple hv = reduce_data.value(reduce_op);
            delta[b] = amrex::max(delta[b], amrex::get<0>(hv));
        }
    }

    /// Rule 2: covered coarse cells receive the average of the last fine x-layer
    void restrictToParent(int lev, const std::vector<int>& active, std::vector<Real>& delta) {
        auto& L = m_lev[lev];
        auto& P = m_lev[lev - 1];
        const amrex::IntVect ratio = L.ratio;
        const int nb = m_nbins;
        for (amrex::MFIter mfi(L.rs); mfi.isValid(); ++mfi) {
            const amrex::Box& cb = mfi.validbox();
            auto rs = L.rs.array(mfi);
            auto fo = L.fout.const_array(mfi);
            for (int b : active) {
                amrex::ParallelFor(cb, [=] AMREX_GPU_DEVICE(int ic, int jc, int kc) {
                    const int i_f = ratio[0] * ic + (ratio[0] - 1);
                    Real sum = 0.0;
#if (AMREX_SPACEDIM == 3)
                    for (int dz = 0; dz < ratio[2]; ++dz) {
                        for (int dy = 0; dy < ratio[1]; ++dy) {
                            sum += fo(i_f, ratio[1] * jc + dy, ratio[2] * kc + dz, b);
                        }
                    }
                    rs(ic, jc, kc, b) = sum / (ratio[1] * ratio[2]);
#elif (AMREX_SPACEDIM == 2)
                    for (int dy = 0; dy < ratio[1]; ++dy) {
                        sum += fo(i_f, ratio[1] * jc + dy, 0, b);
                    }
                    rs(ic, jc, kc, b) = sum / ratio[1];
#else
                    sum = fo(i_f, 0, 0, b);
                    rs(ic, jc, kc, b) = sum;
#endif
                });
            }
        }
        L.rc.setVal(-1.0, 0, nb);
        L.rc.ParallelCopy(L.rs, 0, 0, nb);
        for (int b : active) {
            amrex::ReduceOps<amrex::ReduceOpMax> reduce_op;
            amrex::ReduceData<Real> reduce_data(reduce_op);
            using ReduceTuple = typename decltype(reduce_data)::Type;
            for (amrex::MFIter mfi(P.fout); mfi.isValid(); ++mfi) {
                const amrex::Box& bx = mfi.validbox();
                auto fo = P.fout.array(mfi);
                auto rc = L.rc.const_array(mfi);
                reduce_op.eval(bx, reduce_data, [=] AMREX_GPU_DEVICE(int i, int j, int k) -> ReduceTuple {
                    const Real r = rc(i, j, k, b);
                    if (r < 0.0) return {Real(0.0)};
                    const Real d = amrex::Math::abs(r - fo(i, j, k, b));
                    fo(i, j, k, b) = r;
                    return {d};
                });
            }
            ReduceTuple hv = reduce_data.value(reduce_op);
            delta[b] = amrex::max(delta[b], amrex::get<0>(hv));
        }
    }

private:
    /// Sweep order of the local boxes of a level and their local upstream neighbours (see sweep)
    static void buildSweepOrder(LevelData& L) {
        const amrex::Vector<int>& local = L.fout.IndexArray();
        L.sweep_order.assign(local.begin(), local.end());
        std::sort(L.sweep_order.begin(), L.sweep_order.end(), [&](int a, int c) {
            const int xa = L.ba[a].smallEnd(0), xc = L.ba[c].smallEnd(0);
            return (xa != xc) ? (xa < xc) : (a < c);
        });
        L.local_upstream.assign(L.sweep_order.size(), {});
        for (std::size_t n = 0; n < L.sweep_order.size(); ++n) {
            const amrex::Box& bx = L.ba[L.sweep_order[n]];
            amrex::Box ghost = bx;
            ghost.setSmall(0, bx.smallEnd(0) - 1);
            ghost.setBig(0, bx.smallEnd(0) - 1);
            for (std::size_t m = 0; m < n; ++m) {   // an upstream box starts further upstream in x
                const int Kup = L.sweep_order[m];
                const amrex::Box ovl = ghost & L.ba[Kup];
                if (ovl.ok()) L.local_upstream[n].emplace_back(Kup, ovl);
            }
        }
    }

    std::vector<LevelData> m_lev;
    int m_nbins{0};
    int m_last_passes{0};
};

} // namespace Tulip

#endif // TULIP_RAY_TRANSPORT_X_H
