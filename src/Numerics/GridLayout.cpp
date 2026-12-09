/**
 * @file GridLayout.cpp
 * @brief tulip --grid-layout N <deck>: the AMR hierarchy that the deck creates at t = 0, and its load balance on N MPI ranks,
 *        without allocating the state of the run (only refinement tags and one box of initial data at a time).
 *
 * The grids are made by AMReX from the [mesh] keys of the deck (n_cell, max_level, ref_ratio, blocking_factor, max_grid_size,
 * grid_eff, n_error_buf) and the refinement criterion of the problem (ProblemTagCell) applied to the initial state
 * (ProblemInitCell) of every species, as AmrMultifluidSolver::ErrorEst does at the start of a run; the ghost cells of the tagged
 * box hold the initial state too, and the magnetic field is that of species 0, as in the run. For N ranks every level is
 * distributed by itself (the levels take their steps one after the other: level l takes w_l = r_0 ... r_(l-1) steps per coarse
 * step, the product of the refinement ratios, when sub-cycled, and w_l = 1 with tulip.subcycling = 0), by a greedy knapsack
 * (largest box first onto the least loaded rank) and by a Morton space-filling curve cut into N pieces of equal cost (AMReX's
 * default strategy, approximated). The cost of a box is its number of interior cells (the stiff integration dominates a step);
 * the cells with the 2 ghost layers give the memory and the communication. Reported per level and for the whole step:
 *   boxes, cells, boxes per rank, ranks without a box, ghost overhead, load-balance efficiency (mean / max cost of the ranks);
 *   the efficiency of a coarse step, sum_l w_l mean_l / sum_l w_l max_l, and the memory of a rank at 2 KB per cell with its
 *   ghosts (measured on a 3D problem of six fluids).
 */
#include "src/Numerics/GridLayout.H"
#include "src/Core/ProblemInterface.H"
#include "src/Core/ParamParser.H"
#include "src/Physics/Chemistry/ChemistryModel.H"
#include <AMReX_AmrCore.H>
#include <AMReX_FArrayBox.H>
#include <AMReX_MultiFab.H>
#include <AMReX_ParmParse.H>
#include <AMReX_Print.H>
#include <AMReX_TagBox.H>
#include <algorithm>
#include <cmath>
#include <limits>
#include <cstdio>
#include <iomanip>
#include <numeric>
#include <queue>
#include <sstream>

namespace Tulip {
namespace {

constexpr int kGhost = 2;   ///< ghost layers of the state (MultifluidState::allocateLevelData)

class LayoutCore : public amrex::AmrCore {
public:
    LayoutCore(std::vector<Real> gamma, const ProblemParams& params) : m_gamma(std::move(gamma)), m_params(params) {}
    void MakeNewLevelFromScratch(int, Real, const amrex::BoxArray&, const amrex::DistributionMapping&) override {}
    void MakeNewLevelFromCoarse(int, Real, const amrex::BoxArray&, const amrex::DistributionMapping&) override {}
    void RemakeLevel(int, Real, const amrex::BoxArray&, const amrex::DistributionMapping&) override {}
    void ClearLevel(int) override {}
    void ErrorEst(int lev, amrex::TagBoxArray& tags, Real time, int) override {
        const auto lo = geom[lev].ProbLoArray();
        const auto dx = geom[lev].CellSizeArray();
        const int ns = static_cast<int>(m_gamma.size());
        for (amrex::MFIter mfi(tags); mfi.isValid(); ++mfi) {
            const amrex::Box& vb = mfi.validbox();
            const amrex::Box gb = amrex::grow(vb, 1);
            amrex::FArrayBox cons(gb, NUM_FLUID_VARS, amrex::The_Cpu_Arena());
            amrex::FArrayBox mag(gb, NUM_MAG_VARS, amrex::The_Cpu_Arena());
            auto c = cons.array();
            auto bf = mag.array();
            auto m = mag.const_array();
            auto t = tags.array(mfi);
            for (int s = 0; s < ns; ++s) {
                amrex::LoopOnCpu(gb, [&](int i, int j, int k) {
                    const Real x = lo[0] + (i + 0.5) * dx[0];
                    const Real y = (AMREX_SPACEDIM >= 2) ? cellCoord(lo, dx, 1, j) : 0.0;
                    const Real z = (AMREX_SPACEDIM == 3) ? lo[2] + (k + 0.5) * dx[2] : 0.0;
                    SpeciesPrimitiveState p;
                    MagneticState b;
                    ProblemInitCell(x, y, z, s, p, b, m_params);
                    if (s == 0) {   // the field of the run is the one given for species 0
                        bf(i, j, k, BX_INDEX) = b.Bx;
                        bf(i, j, k, BY_INDEX) = b.By;
                        bf(i, j, k, BZ_INDEX) = b.Bz;
                        bf(i, j, k, PSI_INDEX) = b.psi;
                    }
                    c(i, j, k, D_INDEX) = p.rho;
                    c(i, j, k, MX_INDEX) = p.rho * p.vx;
                    c(i, j, k, MY_INDEX) = p.rho * p.vy;
                    c(i, j, k, MZ_INDEX) = p.rho * p.vz;
                    c(i, j, k, ENG_INDEX) = p.pressure / (m_gamma[s] - 1.0) + 0.5 * p.rho * (p.vx * p.vx + p.vy * p.vy + p.vz * p.vz);
                });
                const amrex::Array4<const Real> cc = cons.const_array();
                amrex::LoopOnCpu(vb, [&](int i, int j, int k) {
                    const Real x = lo[0] + (i + 0.5) * dx[0];
                    const Real y = (AMREX_SPACEDIM >= 2) ? cellCoord(lo, dx, 1, j) : 0.0;
                    const Real z = (AMREX_SPACEDIM == 3) ? lo[2] + (k + 0.5) * dx[2] : 0.0;
                    if (ProblemTagCell(lev, x, y, z, cc, m, i, j, k, m_params)) t(i, j, k) = amrex::TagBox::SET;
                });
            }
        }
        amrex::ignore_unused(time);
    }

private:
    std::vector<Real> m_gamma;
    ProblemParams m_params;
};

/// Interleaved bits of the box's lower corner (Morton order)
unsigned long long morton(const amrex::IntVect& v) {
    unsigned long long key = 0;
    for (int bit = 0; bit < 21; ++bit) {
        for (int d = 0; d < AMREX_SPACEDIM; ++d) {
            key |= static_cast<unsigned long long>((static_cast<unsigned>(v[d]) >> bit) & 1u) << (AMREX_SPACEDIM * bit + d);
        }
    }
    return key;
}

struct Balance { double max_cost{0}, mean_cost{0}; int empty{0}; double max_grown{0}; };

/// Greedy knapsack: largest box first onto the least loaded rank
Balance knapsack(const std::vector<double>& cost, const std::vector<double>& grown, int n) {
    std::vector<int> order(cost.size());
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) { return cost[a] > cost[b]; });
    using Item = std::pair<double, int>;
    std::priority_queue<Item, std::vector<Item>, std::greater<Item>> q;
    for (int r = 0; r < n; ++r) q.push({0.0, r});
    std::vector<double> load(n, 0.0), cl(n, 0.0);
    std::vector<int> nb(n, 0);
    for (int i : order) {
        auto [l, r] = q.top();
        q.pop();
        load[r] = l + cost[i];
        cl[r] += grown[i];
        ++nb[r];
        q.push({load[r], r});
    }
    Balance b;
    b.max_cost = *std::max_element(load.begin(), load.end());
    b.mean_cost = std::accumulate(load.begin(), load.end(), 0.0) / n;
    b.empty = static_cast<int>(std::count(nb.begin(), nb.end(), 0));
    b.max_grown = *std::max_element(cl.begin(), cl.end());
    return b;
}

/// Space-filling curve: boxes in Morton order, cut into n contiguous pieces of about equal cost
Balance sfc(const amrex::BoxArray& ba, const std::vector<double>& cost, const std::vector<double>& grown, int n) {
    std::vector<int> order(cost.size());
    std::iota(order.begin(), order.end(), 0);
    std::vector<unsigned long long> key(cost.size());
    for (size_t i = 0; i < key.size(); ++i) { const amrex::Box b = ba[static_cast<int>(i)]; key[i] = morton(b.smallEnd()); }
    std::sort(order.begin(), order.end(), [&](int a, int b) { return key[a] < key[b]; });
    const double total = std::accumulate(cost.begin(), cost.end(), 0.0);
    std::vector<double> load(n, 0.0), cl(n, 0.0);
    std::vector<int> nb(n, 0);
    double acc = 0.0;
    for (int i : order) {
        int r = static_cast<int>((acc + 0.5 * cost[i]) / total * n);
        r = std::min(std::max(r, 0), n - 1);
        load[r] += cost[i];
        cl[r] += grown[i];
        ++nb[r];
        acc += cost[i];
    }
    Balance b;
    b.max_cost = *std::max_element(load.begin(), load.end());
    b.mean_cost = total / n;
    b.empty = static_cast<int>(std::count(nb.begin(), nb.end(), 0));
    b.max_grown = *std::max_element(cl.begin(), cl.end());
    return b;
}

} // namespace

void gridLayoutReport(int nranks) {
    // the problem's parameters and species (the solver has been built: chemistry file, set-up)
    ProblemParams params;
    {
        ParameterSet declared;
        ProblemDeclareParameters(declared);
        ParamParser::loadProblemParams(params, declared);
    }
    std::vector<Real> gamma;
    if (const Chem::ChemistryModel* chem = Chem::ChemistryModel::get(); chem != nullptr && chem->has("SPECIES")) {
        for (const auto& s : chem->data().species) gamma.push_back(s.gamma);
    } else {
        PhysicsConfig cfg;
        ProblemSetupPhysics(cfg);
        for (const auto& s : cfg.species) gamma.push_back(s.gamma);
    }
    if (gamma.empty()) amrex::Abort("tulip --grid-layout: the problem registers no species");

    LayoutCore core(gamma, params);
    core.InitFromScratch(0.0);
    const int nlev = core.finestLevel() + 1;

    std::ostringstream os;
    os << std::fixed;
    os << "\nTULIP --grid-layout: the hierarchy of the deck at t = 0 and its distribution over " << nranks << " ranks\n"
       << "(cost of a box = its interior cells, the work of the stiff integration that dominates a step; ghost = cells with " << kGhost
       << " ghost layers / interior cells, the overhead of memory and communication; every level distributed by itself; KS = greedy knapsack, "
       << "SFC = Morton curve; eff = mean / max cost of the ranks)\n\n"
       << "level   cell size   boxes      cells   box size min/mean/max   boxes/rank  ghost   empty ranks   eff KS   eff SFC\n";
    double num_ks = 0, den_ks = 0, num_sfc = 0, den_sfc = 0, cells_total = 0, mem_ks = 0;
    bool subcycling = true;
    amrex::ParmParse("tulip").query("subcycling", subcycling);
    double w = 1.0;   // steps of the level per coarse step
    for (int lev = 0; lev < nlev; ++lev) {
        if (lev > 0 && subcycling) w *= core.refRatio(lev - 1)[0];
        const amrex::BoxArray& ba = core.boxArray(lev);
        const int nb = static_cast<int>(ba.size());
        std::vector<double> cost(nb), grown(nb);
        long long minsz = std::numeric_limits<long long>::max(), maxsz = 0;
        double sum_cells = 0, sum_cost = 0;
        for (int i = 0; i < nb; ++i) {
            const amrex::Box& b = ba[i];
            cost[i] = static_cast<double>(b.numPts());                       // interior cells: the stiff integration
            grown[i] = static_cast<double>(amrex::grow(b, kGhost).numPts());  // with the ghost layers: memory, communication
            minsz = std::min<long long>(minsz, b.numPts());
            maxsz = std::max<long long>(maxsz, b.numPts());
            sum_cells += cost[i];
            sum_cost += grown[i];
        }
        const Balance ks = knapsack(cost, grown, nranks), sf = sfc(ba, cost, grown, nranks);
        num_ks += w * ks.mean_cost; den_ks += w * ks.max_cost;
        num_sfc += w * sf.mean_cost; den_sfc += w * sf.max_cost;
        cells_total += sum_cells;
        mem_ks += ks.max_grown;
        char line[400];
        std::snprintf(line, sizeof(line), "%5d   %9.4g   %5d   %9.3e   %7lld/%7.0f/%7lld   %9.2f   %5.2f   %11d   %6.3f   %7.3f\n", lev,
                      core.Geom(lev).CellSize(0), nb, sum_cells, minsz, sum_cells / nb, maxsz, static_cast<double>(nb) / nranks,
                      sum_cost / sum_cells, std::min(ks.empty, sf.empty), ks.mean_cost / ks.max_cost, sf.mean_cost / sf.max_cost);
        os << line;
    }
    char tail[600];
    std::snprintf(tail, sizeof(tail),
                  "\ncells %.3e; coarse step (levels weighted by their steps): efficiency %.3f (knapsack), %.3f (SFC); cell updates per coarse step "
                  "per rank (interior cells), largest rank: %.3e (knapsack)\nmemory of a rank, at most (its largest share of every level, cells with ghosts "
                  "at 2 KB each, measured): %.2f GB (knapsack)\n",
                  cells_total, num_ks / den_ks, num_sfc / den_sfc, den_ks, mem_ks * 2.0e3 / 1.0e9);
    os << tail;
    amrex::Print() << os.str();
}

} // namespace Tulip
