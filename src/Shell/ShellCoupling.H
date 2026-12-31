#ifndef TULIP_SHELL_COUPLING_H
#define TULIP_SHELL_COUPLING_H
/**
 * @file ShellCoupling.H
 * @brief Data of the coupling between the Cartesian hierarchy and the spherical shell (SolverShell.cpp).
 *
 * The shell is a second AmrMultifluidSolver on the grid of ShellGrid.H, r_min <= r <= r_max. The Cartesian hierarchy is solved above
 * the interface radius r_i < r_max; its cells below r_i ("covered") take the solution of the shell, and the ghost cells of the shell
 * beyond r_max take the solution of the Cartesian hierarchy. Both are interpolated on the rank that owns the data and sent to the rank
 * that needs them (PointExchange).
 *
 * Radiation (ShellRays.H): the photons travel along +x through both grids. The Cartesian hierarchy delivers the flux that arrives at r_max;
 * the shell returns the transmission of the covered cells, exp(-tau) along x through the cell with its own densities.
 *
 * Interpolated quantities, trilinear, per species: ln(rho), rho u r^2, p / rho; B1, psi; T_e with evolved electrons. ln(rho) of an
 * isothermal hydrostatic atmosphere is linear in 1 / r and rho u r^2 of a steady radial flow is constant.
 */
#include "src/Core/Types.H"
#include <AMReX_MultiFab.H>
#include <functional>
#include <vector>

namespace Tulip::Shell {

/// Values at points: the rank that needs a point sends its position to the rank that owns the data there and gets nc values back
class PointExchange {
public:
    /// Collective. x: the points this rank needs; owner[m]: the rank that evaluates point m
    void define(const std::vector<Vector3>& x, const std::vector<int>& owner);
    /// Collective. eval(x, out) is called on the owner for every point; the result, nc values per point, in the order of define()
    void values(int nc, const std::function<void(const Vector3&, Real*)>& eval, std::vector<Real>& out) const;
    std::size_t size() const { return m_order.size(); }

private:
    std::vector<int> m_nsend, m_nrecv;     ///< points per rank: needed from / evaluated for
    std::vector<std::size_t> m_order;      ///< position in the caller's list of the points sorted by owner
    std::vector<Vector3> m_eval;           ///< points to evaluate here, sorted by the asking rank
};

/// Covered cells of one level of the Cartesian hierarchy and the shell solution in them at the start and at the end of the step
struct CoveredCells {
    amrex::BoxArray ba;                    ///< grids the lists were made for
    amrex::DistributionMapping dm;
    PointExchange exchange;
    struct Range { int box; std::size_t begin, end; };
    std::vector<Range> ranges;             ///< cells of each local box
    amrex::Gpu::DeviceVector<amrex::IntVect> cells;
    amrex::Gpu::DeviceVector<Real> w[2];   ///< nc values per cell
    std::vector<Real> column[2];           ///< radiation: column of every absorber along x through the cell; first one < 0: blocked by the body
};

struct Coupling {
    Real r_interface{0.0};
    int interface_level{0};                ///< level of the Cartesian cells at the interface
    bool correct{true};                    ///< mass-flux correction
    Real t[2]{0.0, 0.0};                   ///< times of the shell solution in CoveredCells::w
    /// Weight of the shell solution at t[1] for the time `time`
    Real weight(Real time) const { return t[1] > t[0] ? amrex::max(Real(0.0), amrex::min(Real(1.0), (time - t[0]) / (t[1] - t[0]))) : Real(0.0); }
    amrex::Vector<CoveredCells> covered;   ///< per level
    std::vector<Real> passed, entered;     ///< per species, this step: mass out of the shell / into the Cartesian grid at r_interface
    std::vector<Real> debt;                ///< passed - entered not yet returned to the first Cartesian cells
    std::vector<Real> sum_passed, sum_entered;
};

} // namespace Tulip::Shell
#endif
