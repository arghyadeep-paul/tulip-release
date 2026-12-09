/**
 * @file test_ray_transport.cpp
 * @brief Verification of RayTransportX on hand-built AMR hierarchies (any dimension, any MPI decomposition).
 *
 *   A. Beer-Lambert: uniform absorber, 3 levels with several coarse -> fine -> coarse crossings along x,
 *      patches touching the inflow and outflow faces. Exact analytic flux at every uncovered cell.
 *   B. Equivalence: opacity piecewise constant on the coarse cells (random, with opaque blocks); the composite
 *      solution equals the solution on a uniform grid at the finest resolution, on every level.
 *   C. Resolved shadow: an opaque structure resolved only on the fine level; downstream coarse cells see the
 *      area-averaged transmission, a second fine patch further downstream inherits that flux.
 *   D. Conservation: random, level-independent transmissions and opaque cells; the photon budget
 *      inflow = outflow + gas absorption + absorption by bodies closes to round-off.
 */

#include <AMReX.H>
#include <AMReX_Print.H>
#include <AMReX_ParallelDescriptor.H>

#include "src/Core/Types.H"
#include "src/Physics/Radiation/RayTransportX.H"

#include <cstdint>
#include <iostream>
#include <vector>

using namespace Tulip;
using amrex::Box;
using amrex::IntVect;

static int g_failed = 0;
#define CHECK(cond, msg) do { if (!(cond)) { amrex::Print() << "  [FAIL] " << msg << "\n"; ++g_failed; } } while (0)

static Real hash01(int lev, int i, int j, int k, int b, std::uint64_t seed = 12345) {
    std::uint64_t x = seed;
    auto mix = [&](std::uint64_t v) {
        x += 0x9E3779B97F4A7C15ULL + v;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
        x = x ^ (x >> 31);
    };
    mix(lev + 1000); mix(i + 100000); mix(j + 100000); mix(k + 100000); mix(b);
    return static_cast<Real>(x >> 11) * (1.0 / 9007199254740992.0);
}

static Box mk(int i0, int i1, int j0, int j1, int k0, int k1) {
    amrex::ignore_unused(k0, k1);
    return Box(IntVect(AMREX_D_DECL(i0, j0, k0)), IntVect(AMREX_D_DECL(i1, j1, k1)));
}

struct Hier {
    amrex::Vector<amrex::Geometry> geom;
    amrex::Vector<amrex::BoxArray> ba;
    amrex::Vector<amrex::DistributionMapping> dm;
    int nlev() const { return static_cast<int>(ba.size()); }
};

/// patches[lev-1] lists the boxes of level lev (in that level's index space); level 0 covers the domain
static Hier makeHier(const Box& dom0, Real Lx, const std::vector<std::vector<Box>>& patches, int maxgrid) {
    Hier h;
    amrex::RealBox rb({AMREX_D_DECL(0.0, 0.0, 0.0)}, {AMREX_D_DECL(Lx, Lx * dom0.length(1) / dom0.length(0),
                                                                    Lx * dom0.length(AMREX_SPACEDIM - 1) / dom0.length(0))});
    amrex::Array<int, AMREX_SPACEDIM> per{AMREX_D_DECL(0, 0, 0)};
    amrex::Geometry g0(dom0, &rb, 0, per.data());
    h.geom.push_back(g0);
    amrex::BoxArray ba0(dom0);
    ba0.maxSize(maxgrid);
    h.ba.push_back(ba0);
    for (size_t l = 0; l < patches.size(); ++l) {
        h.geom.push_back(amrex::refine(h.geom.back(), 2));
        amrex::BoxList bl;
        for (const auto& b : patches[l]) bl.push_back(b);
        amrex::BoxArray ba(bl);
        ba.maxSize(maxgrid);
        h.ba.push_back(ba);
    }
    for (const auto& ba : h.ba) h.dm.emplace_back(ba);
    return h;
}

template <class TF>
static void fillTransmission(RayTransportX& rt, int lev, TF f) {
    auto& L = rt.level(lev);
    for (amrex::MFIter mfi(L.tr); mfi.isValid(); ++mfi) {
        auto a = L.tr.array(mfi);
        amrex::LoopOnCpu(mfi.validbox(), L.tr.nComp(), [&](int i, int j, int k, int b) { a(i, j, k, b) = f(lev, i, j, k, b); });
    }
}

static auto uniformInflow() {
    return [=] AMREX_GPU_HOST_DEVICE(int, Real, Real, Real, Real f0) { return f0; };
}

/// max relative deviation of fin/fout of uncovered cells from f(lev, i,j,k, b) = {expected_in, expected_out}
template <class EF>
static Real maxDeviation(const RayTransportX& rt, const Hier& h, int nb, const std::vector<Real>& F0, EF expected) {
    Real worst = 0.0;
    for (int lev = 0; lev < h.nlev(); ++lev) {
        const auto& L = rt.level(lev);
        for (amrex::MFIter mfi(L.fin); mfi.isValid(); ++mfi) {
            auto fin = L.fin.const_array(mfi);
            auto fout = L.fout.const_array(mfi);
            amrex::Array4<const int> cov = (L.cover.size() > 0) ? L.cover.const_array(mfi) : amrex::Array4<const int>{};
            const bool has_cov = (L.cover.size() > 0);
            amrex::LoopOnCpu(mfi.validbox(), nb, [&](int i, int j, int k, int b) {
                if (has_cov && cov(i, j, k)) return;
                Real ein, eout;
                expected(lev, i, j, k, b, ein, eout);
                worst = std::max(worst, std::abs(fin(i, j, k, b) - ein) / F0[b]);
                worst = std::max(worst, std::abs(fout(i, j, k, b) - eout) / F0[b]);
            });
        }
    }
    amrex::ParallelDescriptor::ReduceRealMax(worst);
    return worst;
}

// Three-level hierarchy with multiple coarse -> fine -> coarse crossings along x (2D index space shown; 3D adds z)
static Hier hierarchy3(int maxgrid) {
    const int nz = (AMREX_SPACEDIM == 3) ? 8 : 1;
    const Box dom = mk(0, 63, 0, 15, 0, nz - 1);
    auto zr = [&](int lev) { return std::pair<int, int>{0, (nz << lev) - 1}; };
    std::vector<std::vector<Box>> p(2);
    // level 1 (index space 128 x 32): patches touching the inflow and outflow faces and two inner ones separated in x
    p[0] = {mk(0, 7, 4, 11, zr(1).first, zr(1).second), mk(16, 47, 8, 23, zr(1).first, zr(1).second),
            mk(80, 111, 0, 15, zr(1).first, zr(1).second), mk(120, 127, 20, 27, zr(1).first, zr(1).second)};
    // level 2 (index space 256 x 64), properly nested inside level 1
    p[1] = {mk(48, 79, 24, 47, zr(2).first, zr(2).second), mk(176, 207, 8, 23, zr(2).first, zr(2).second)};
    return makeHier(dom, 64.0, p, maxgrid);
}

int main(int argc, char* argv[]) {
    amrex::Initialize(argc, argv);
    {
        const int nb = 3;
        const std::vector<Real> F0 = {1.0, 2.5, 0.75};

        for (int maxgrid : {64, 16, 8}) {
            amrex::Print() << "---- maxgrid " << maxgrid << " ----\n";

            // ---------------------------------------------------------------- A
            {
                Hier h = hierarchy3(maxgrid);
                RayTransportX rt;
                rt.define(h.geom, h.ba, h.dm, nb);
                const Real alpha[nb] = {0.02, 0.05, 0.11};
                for (int lev = 0; lev < h.nlev(); ++lev) {
                    const Real dx = h.geom[lev].CellSize(0);
                    fillTransmission(rt, lev, [&](int, int, int, int, int b) { return std::exp(-alpha[b] * dx); });
                }
                rt.solve(h.geom, F0, 0.0, uniformInflow());
                Real dev = maxDeviation(rt, h, nb, F0, [&](int lev, int i, int, int, int b, Real& ein, Real& eout) {
                    const Real dx = h.geom[lev].CellSize(0);
                    ein = F0[b] * std::exp(-alpha[b] * i * dx);
                    eout = F0[b] * std::exp(-alpha[b] * (i + 1) * dx);
                });
                auto pb = rt.budget(h.geom);
                amrex::Print() << "A Beer-Lambert (3 levels): max deviation " << dev << ", passes " << rt.lastPassCount()
                               << ", budget imbalance " << pb.relativeImbalance() << "\n";
                CHECK(dev < 1.0e-12, "A: deviation from the analytic Beer-Lambert law " << dev);
                CHECK(pb.relativeImbalance() < 1.0e-12, "A: photon budget does not close");
            }

            // ---------------------------------------------------------------- B
            {
                Hier h = hierarchy3(maxgrid);
                // Reference: uniform grid at the finest resolution (4x the base), single level
                const Box dom_f = amrex::refine(h.geom[0].Domain(), 4);
                Hier ref = makeHier(dom_f, 64.0, {}, maxgrid);
                auto alphaCoarse = [&](int ic, int jc, int kc, int b) {
                    return 0.15 * hash01(0, ic, jc, kc, b);
                };
                auto blocked = [&](int ic, int jc, int kc) { return hash01(7, ic, jc, kc, 0) < 0.06; };
                auto tFor = [&](int ratio_to_base, Real dx) {
                    return [&, ratio_to_base, dx](int, int i, int j, int k, int b) {
                        const int ic = amrex::coarsen(i, ratio_to_base);
                        const int jc = amrex::coarsen(j, ratio_to_base);
                        const int kc = (AMREX_SPACEDIM == 3) ? amrex::coarsen(k, ratio_to_base) : 0;
                        if (blocked(ic, jc, kc)) return Real(0.0);
                        return std::exp(-alphaCoarse(ic, jc, kc, b) * dx);
                    };
                };
                RayTransportX rt, rr;
                rt.define(h.geom, h.ba, h.dm, nb);
                rr.define(ref.geom, ref.ba, ref.dm, nb);
                for (int lev = 0; lev < h.nlev(); ++lev) {
                    fillTransmission(rt, lev, tFor(1 << lev, h.geom[lev].CellSize(0)));
                }
                fillTransmission(rr, 0, tFor(4, ref.geom[0].CellSize(0)));
                rt.solve(h.geom, F0, 0.0, uniformInflow());
                rr.solve(ref.geom, F0, 0.0, uniformInflow());
                Real worst = 0.0;
                for (int lev = 0; lev < h.nlev(); ++lev) {
                    const auto& L = rt.level(lev);
                    const int r = 4 >> lev;   // fine cells (of the reference) per cell of this level, per direction
                    // The reference values under every cell of this level, on the refined copy of the level grids
                    amrex::MultiFab ref_rs_o(amrex::refine(L.ba, r), L.dm, nb, 0), ref_rs_i(amrex::refine(L.ba, r), L.dm, nb, 0);
                    ref_rs_o.ParallelCopy(rr.level(0).fout, 0, 0, nb);
                    ref_rs_i.ParallelCopy(rr.level(0).fin, 0, 0, nb);
                    for (amrex::MFIter mfi(L.fin); mfi.isValid(); ++mfi) {
                        auto fin = L.fin.const_array(mfi);
                        auto fout = L.fout.const_array(mfi);
                        auto qo = ref_rs_o.const_array(mfi);
                        auto qi = ref_rs_i.const_array(mfi);
                        amrex::Array4<const int> cov = (L.cover.size() > 0) ? L.cover.const_array(mfi) : amrex::Array4<const int>{};
                        const bool has_cov = (L.cover.size() > 0);
                        amrex::LoopOnCpu(mfi.validbox(), nb, [&](int i, int j, int k, int b) {
                            if (has_cov && cov(i, j, k)) return;
                            const int i_up = i * r;           // first reference cell of the cell (its upstream face)
                            const int i_dn = (i + 1) * r - 1; // last reference cell (its downstream face)
                            const int jr = j * r;
                            const int kr = (AMREX_SPACEDIM == 3) ? k * r : 0;
                            worst = std::max(worst, std::abs(fin(i, j, k, b) - qi(i_up, jr, kr, b)) / F0[b]);
                            worst = std::max(worst, std::abs(fout(i, j, k, b) - qo(i_dn, jr, kr, b)) / F0[b]);
                        });
                    }
                }
                amrex::ParallelDescriptor::ReduceRealMax(worst);
                auto pb = rt.budget(h.geom);
                amrex::Print() << "B equivalence with uniform fine grid: max deviation " << worst << ", passes "
                               << rt.lastPassCount() << " (reference " << rr.lastPassCount() << "), budget imbalance "
                               << pb.relativeImbalance() << "\n";
                CHECK(worst < 1.0e-12, "B: composite solution differs from the uniform fine-grid solution " << worst);
                CHECK(pb.relativeImbalance() < 1.0e-12, "B: photon budget does not close");
            }

            // ---------------------------------------------------------------- C
            {
                const int nz = (AMREX_SPACEDIM == 3) ? 8 : 1;
                const Box dom = mk(0, 63, 0, 7, 0, nz - 1);
                std::vector<std::vector<Box>> p(1);
                const int z1 = (nz << 1) - 1;
                p[0] = {mk(16, 47, 0, 15, 0, z1), mk(80, 95, 0, 15, 0, z1)};
                Hier h = makeHier(dom, 64.0, p, maxgrid);
                RayTransportX rt;
                rt.define(h.geom, h.ba, h.dm, 1);
                const std::vector<Real> f0 = {1.0};
                // opaque on the fine level only: fine columns j = 5 of coarse cell row 2 for fine x-cells 24..27
                for (int lev = 0; lev < 2; ++lev) {
                    fillTransmission(rt, lev, [&](int l, int i, int j, int, int) {
                        if (l == 1 && i >= 24 && i <= 27 && j == 5) return Real(0.0);
                        return Real(1.0);
                    });
                }
                rt.solve(h.geom, f0, 0.0, uniformInflow());
                Real worst = 0.0;
                // coarse cells downstream of the first patch (i >= 24) and upstream of the second (i < 40): row 2 sees 1/2
                {
                    const auto& L = rt.level(0);
                    for (amrex::MFIter mfi(L.fin); mfi.isValid(); ++mfi) {
                        auto fin = L.fin.const_array(mfi);
                        amrex::Array4<const int> cov = L.cover.const_array(mfi);
                        amrex::LoopOnCpu(mfi.validbox(), 1, [&](int i, int j, int k, int) {
                            if (cov(i, j, k)) return;
                            if (i >= 24) {
                                const Real expect = (j == 2) ? 0.5 : 1.0;
                                worst = std::max(worst, std::abs(fin(i, j, k, 0) - expect));
                            }
                        });
                    }
                    // fine patch 2: both fine rows of the coarse row 2 inherit the averaged flux 1/2 (resolution lost)
                    const auto& F = rt.level(1);
                    for (amrex::MFIter mfi(F.fin); mfi.isValid(); ++mfi) {
                        auto fin = F.fin.const_array(mfi);
                        amrex::LoopOnCpu(mfi.validbox(), 1, [&](int i, int j, int k, int) {
                            if (i < 80) return;
                            const Real expect = (j == 4 || j == 5) ? 0.5 : 1.0;
                            worst = std::max(worst, std::abs(fin(i, j, k, 0) - expect));
                        });
                    }
                }
                amrex::ParallelDescriptor::ReduceRealMax(worst);
                auto pb = rt.budget(h.geom);
                amrex::Print() << "C resolved shadow: max deviation " << worst << ", passes " << rt.lastPassCount()
                               << ", budget imbalance " << pb.relativeImbalance() << "\n";
                CHECK(worst < 1.0e-13, "C: downstream flux is not the area average of the resolved shadow " << worst);
                CHECK(pb.relativeImbalance() < 1.0e-12, "C: photon budget does not close");
            }

            // ---------------------------------------------------------------- D
            {
                Hier h = hierarchy3(maxgrid);
                RayTransportX rt;
                rt.define(h.geom, h.ba, h.dm, nb);
                for (int lev = 0; lev < h.nlev(); ++lev) {
                    fillTransmission(rt, lev, [&](int l, int i, int j, int k, int b) {
                        const Real u = hash01(l, i, j, k, b, 99);
                        if (hash01(l, i, j, k, 17, 5) < 0.04) return Real(0.0);
                        return 0.4 + 0.6 * u;
                    });
                }
                rt.solve(h.geom, F0, 0.0, uniformInflow());
                auto pb = rt.budget(h.geom);
                amrex::Print() << "D random opacity and bodies: budget imbalance " << pb.relativeImbalance()
                               << ", passes " << rt.lastPassCount() << ", inflow " << pb.total(pb.inflow)
                               << ", outflow " << pb.total(pb.outflow) << ", gas " << pb.total(pb.gas_absorbed)
                               << ", bodies " << pb.total(pb.body_absorbed) << "\n";
                CHECK(pb.relativeImbalance() < 1.0e-12, "D: photon budget does not close " << pb.relativeImbalance());
            }
        }
    }
    const int failed = g_failed;
    amrex::Finalize();
    if (failed == 0 && amrex::ParallelDescriptor::IOProcessor()) std::cout << "ALL RAY TRANSPORT TESTS PASSED\n";
    return failed == 0 ? 0 : 1;
}
