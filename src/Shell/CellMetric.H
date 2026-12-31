#ifndef TULIP_CELL_METRIC_H
#define TULIP_CELL_METRIC_H
/**
 * @file CellMetric.H
 * @brief Geometry of the cells for the device kernels of the solver: a Cartesian level, or the spherical shell (cubed sphere).
 *
 * With `on` = false the expressions are those of the Cartesian grid, unchanged. With `on` = true the cells are those of
 * Shell::Grid: vectors stay Cartesian everywhere, a face has an area and a unit normal, and the kernels
 *   - rotate the reconstructed states into the frame (n, t1, t2) of the face, solve the Riemann problem along X, rotate the vector
 *     fluxes back and multiply every flux by the area of the face, so that a divergence is the sum of the six face values over the
 *     volume of the cell;
 *   - turn differences between cells into gradients with the reciprocal vectors of the three index directions.
 */
#include "src/Core/Types.H"
#include "src/Core/ProblemInterface.H"
#include "src/Numerics/Reconstruction.H"
#include "src/Shell/ShellGrid.H"

namespace Tulip {

/// One face of the shell grid: area, frame, centre, and the distances of the piecewise-linear reconstruction on both sides
struct FaceGeometry {
    Real area{1.0};
    Vector3 n{1.0, 0.0, 0.0}, t1{0.0, 1.0, 0.0}, t2{0.0, 0.0, 1.0}, x{0.0, 0.0, 0.0};
    /// side 0: the cell below the face, 1: the cell above; distances to its lower and upper neighbour, and from its centre to the face
    Real hm[2]{1.0, 1.0}, hp[2]{1.0, 1.0}, hf[2]{0.5, -0.5};
    Real r[2]{1.0, 1.0}, rf{1.0};   ///< radii of the two cells and of the face (radial faces)

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void toFace(Real& a, Real& b, Real& c) const {
        const Real u = a * n.x + b * n.y + c * n.z, v = a * t1.x + b * t1.y + c * t1.z, w = a * t2.x + b * t2.y + c * t2.z;
        a = u; b = v; c = w;
    }
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void toCartesian(Real& a, Real& b, Real& c) const {
        const Real u = a * n.x + b * t1.x + c * t2.x, v = a * n.y + b * t1.y + c * t2.y, w = a * n.z + b * t1.z + c * t2.z;
        a = u; b = v; c = w;
    }
    /// Limited value on the face from the cell of side s (value q0) and its neighbours below (qm) and above (qp)
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real value(int s, Real qm, Real q0, Real qp, LimiterType lim) const {
        return q0 + hf[s] * SlopeLimiter::limit((q0 - qm) / hm[s], (qp - q0) / hp[s], lim);
    }
    /// Both face states of the 4-cell stencil p[0..3] (first order where a density or pressure is not positive)
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void states(const SpeciesPrimitiveState p[4], SpeciesPrimitiveState& L, SpeciesPrimitiveState& R,
                                                         LimiterType lim, int* fallback) const {
        for (int s = 0; s < 2; ++s) {
            const SpeciesPrimitiveState &a = p[s], &b = p[s + 1], &c = p[s + 2];
            SpeciesPrimitiveState& q = (s == 0) ? L : R;
            q.rho = value(s, a.rho, b.rho, c.rho, lim);
            q.vx = value(s, a.vx, b.vx, c.vx, lim);
            q.vy = value(s, a.vy, b.vy, c.vy, lim);
            q.vz = value(s, a.vz, b.vz, c.vz, lim);
            q.pressure = value(s, a.pressure, b.pressure, c.pressure, lim);
            if (q.rho <= 0.0 || q.pressure < 0.0) {
                q = b;
                if (fallback) amrex::HostDevice::Atomic::Add(fallback, 1);
            }
        }
    }
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void states(const MagneticState m[4], MagneticState& L, MagneticState& R, LimiterType lim) const {
        for (int s = 0; s < 2; ++s) {
            const MagneticState &a = m[s], &b = m[s + 1], &c = m[s + 2];
            MagneticState& q = (s == 0) ? L : R;
            q.Bx = value(s, a.Bx, b.Bx, c.Bx, lim);
            q.By = value(s, a.By, b.By, c.By, lim);
            q.Bz = value(s, a.Bz, b.Bz, c.Bz, lim);
            q.psi = value(s, a.psi, b.psi, c.psi, lim);
        }
    }
    /// Pressure at radius rb of an isothermal gas at rest that has (rho, p) at ra, over p; g: radial acceleration at ra, scaled as r^-2
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE static Real hydrostatic(Real g, Real rho, Real p, Real ra, Real rb) {
        return std::exp(-g * ra * ra * (Real(1.0) / rb - Real(1.0) / ra) * rho / p);
    }
    /**
     * Well-balanced density and pressure on a radial face: the pressure is (isothermal hydrostatic profile of the cell) x exp(w); the
     * logarithmic deviation w and p / rho are reconstructed instead of p and rho. g[s]: radial acceleration in the cell of side s.
     * Exact for an isothermal atmosphere at rest, second order otherwise.
     * References: Botta+ 2004, J. Comput. Phys. 196, 539; Kaeppeli & Mishra 2016, A&A 587, A94 (well-balanced schemes).
     */
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void wellBalanced(const SpeciesPrimitiveState p[4], const Real rad[4], const Real g[2],
                                                               SpeciesPrimitiveState& L, SpeciesPrimitiveState& R, LimiterType lim) const {
        for (int s = 0; s < 2; ++s) {
            const SpeciesPrimitiveState &a = p[s], &b = p[s + 1], &c = p[s + 2];
            if (!(g[s] < 0.0) || !(a.rho > 0.0 && b.rho > 0.0 && c.rho > 0.0 && a.pressure > 0.0 && b.pressure > 0.0 && c.pressure > 0.0)) continue;
            const Real dm = std::log(b.pressure / a.pressure) + std::log(hydrostatic(g[s], b.rho, b.pressure, r[s], rad[s]));
            const Real dp = std::log(c.pressure / b.pressure) - std::log(hydrostatic(g[s], b.rho, b.pressure, r[s], rad[s + 2]));
            const Real pf = b.pressure * hydrostatic(g[s], b.rho, b.pressure, r[s], rf) *
                            std::exp(hf[s] * SlopeLimiter::limit(dm / hm[s], dp / hp[s], lim));
            const Real tf = value(s, a.pressure / a.rho, b.pressure / b.rho, c.pressure / c.rho, lim);
            if (!(tf > 0.0) || !(pf > 0.0)) continue;
            SpeciesPrimitiveState& q = (s == 0) ? L : R;
            q.pressure = pf;
            q.rho = pf / tf;
        }
    }
};

/// Radial boundaries of the shell: reflective walls (wall) and boundary slopes (tulip.boundary_slopes)
struct ShellRadialEdges {
    int nr{0};
    bool wall[2]{false, false}, slope[2]{false, false};
};

struct CellMetric {
    bool on{false};                                  ///< the spherical shell
    Real r_cover{0.0};                               ///< Cartesian grid coupled to a shell: the cells below this radius belong to the shell
    amrex::GpuArray<Real, AMREX_SPACEDIM> lo{}, dx{};
#if (AMREX_SPACEDIM == 3)
    Shell::GridData g;
#endif

    /// Centre of cell (i, j, k)
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void center(int i, int j, int k, Real& x, Real& y, Real& z) const {
#if (AMREX_SPACEDIM == 3)
        if (on) {
            const Vector3 c = g.positionExt(i, j, k);
            x = c.x; y = c.y; z = c.z;
            return;
        }
#endif
        x = lo[0] + (i + 0.5) * dx[0];
        y = cellCoord(lo, dx, 1, j);
        z = (AMREX_SPACEDIM == 3) ? (lo[2] + (k + 0.5) * dx[2]) : 0.0;
        amrex::ignore_unused(k);
    }
    /// 1 / dt factor of the Courant condition: dt = CFL x width / speed. Cartesian: the smallest dx. Shell: 3 V / sum_d A_d, which gives
    /// the same sum over the directions of the one-dimensional Courant numbers as a cube of that width
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real width(int i, int j, int k) const {
#if (AMREX_SPACEDIM == 3)
        if (on) {
            Real s = 0.0;
            for (int d = 0; d < 3; ++d) s += amrex::max(area(d, i, j, k), area(d, i + (d == 0), j + (d == 1), k + (d == 2)));
            return 3.0 / (s * g.invVolume(i, j, k));
        }
#endif
        amrex::ignore_unused(i, j, k);
        return minDx();
    }
    /// Smallest extent of the cell (diffusive limits, damping of the cleaning field)
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real minWidth(int i, int j, int k) const {
#if (AMREX_SPACEDIM == 3)
        if (on) {
            Real s = 0.0;
            for (int d = 0; d < 3; ++d) s = amrex::max(s, area(d, i, j, k), area(d, i + (d == 0), j + (d == 1), k + (d == 2)));
            return 1.0 / (s * g.invVolume(i, j, k));
        }
#endif
        amrex::ignore_unused(i, j, k);
        return minDx();
    }
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real minDx() const {
        Real h = dx[0];
        for (int d = 1; d < AMREX_SPACEDIM; ++d) h = amrex::min(h, dx[d]);
        return h;
    }
    /// 1 / volume and face areas of the shell
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real invVolume(int i, int j, int k) const {
#if (AMREX_SPACEDIM == 3)
        if (on) return g.invVolume(i, j, k);
#endif
        amrex::ignore_unused(i, j, k);
        return 0.0;
    }
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real area(int d, int i, int j, int k) const {
#if (AMREX_SPACEDIM == 3)
        if (on) {
            Real a;
            Vector3 n, x;
            g.face(d, i, j, k, a, n, x);
            return a;
        }
#endif
        amrex::ignore_unused(d, i, j, k);
        return 0.0;
    }
    /// Lower face of cell (i, j, k) in direction d (shell only)
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE FaceGeometry face(int d, int i, int j, int k) const {
        FaceGeometry f;
#if (AMREX_SPACEDIM == 3)
        g.face(d, i, j, k, f.area, f.n, f.x);
        const Vector3 h = (std::abs(f.n.x) < 0.7) ? Vector3{1, 0, 0} : Vector3{0, 1, 0};
        f.t1 = Shell::cross(f.n, h);
        const Real l = f.t1.norm();
        f.t1 = {f.t1.x / l, f.t1.y / l, f.t1.z / l};
        f.t2 = Shell::cross(f.n, f.t1);
        if (d == 0) {
            f.rf = g.rf[i];
            for (int s = 0; s < 2; ++s) {
                const int I = i - 1 + s;
                f.r[s] = g.rc[I];
                f.hm[s] = g.rc[I] - g.rc[I - 1];
                f.hp[s] = g.rc[I + 1] - g.rc[I];
                f.hf[s] = g.rf[i] - g.rc[I];
            }
        }
#endif
        amrex::ignore_unused(d, i, j, k);
        return f;
    }
    /// Radial force density that balances the pressure of the well-balanced reconstruction in cell i (gas at rest, acceleration gr < 0)
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real balancedForce(int i, Real gr, Real rho, Real p) const {
#if (AMREX_SPACEDIM == 3)
        const Real a = g.rf[i], b = g.rf[i + 1], rc = g.rc[i];
        const Real ha = FaceGeometry::hydrostatic(gr, rho, p, rc, a), hb = FaceGeometry::hydrostatic(gr, rho, p, rc, b);
        return p * ((hb - 1.0) * b * b - (ha - 1.0) * a * a) * g.ivr[i];
#else
        amrex::ignore_unused(i, p);
        return rho * gr;
#endif
    }
    /// Unit vector of the radius at the centre of a valid cell of the shell
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Vector3 radial(int i, int j, int k) const {
        Real x, y, z;
        center(i, j, k, x, y, z);
        const Real r = std::sqrt(x * x + y * y + z * z);
        return {x / r, y / r, z / r};
    }
    /**
     * Gradient from differences: D[a] is the difference of a quantity along index direction a and X[a] the same difference of the
     * position; returns the vector G with X[a] . G = D[a] (reciprocal basis).
     */
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE static void gradient(const Vector3 X[3], const Real D[3], Real G[3]) {
        auto cr = [](const Vector3& a, const Vector3& b) { return Vector3{a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; };
        const Vector3 k0 = cr(X[1], X[2]), k1 = cr(X[2], X[0]), k2 = cr(X[0], X[1]);
        const Real det = X[0].x * k0.x + X[0].y * k0.y + X[0].z * k0.z;
        G[0] = (D[0] * k0.x + D[1] * k1.x + D[2] * k2.x) / det;
        G[1] = (D[0] * k0.y + D[1] * k1.y + D[2] * k2.y) / det;
        G[2] = (D[0] * k0.z + D[1] * k1.z + D[2] * k2.z) / det;
    }
    /// Half the difference of the positions of the two neighbours of cell (i, j, k) along each index direction (shell)
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void centralBasis(int i, int j, int k, Vector3 X[3]) const {
        for (int a = 0; a < 3; ++a) {
            const int di = (a == 0), dj = (a == 1), dk = (a == 2);
            Real p[3], m[3];
            center(i + di, j + dj, k + dk, p[0], p[1], p[2]);
            center(i - di, j - dj, k - dk, m[0], m[1], m[2]);
            X[a] = {0.5 * (p[0] - m[0]), 0.5 * (p[1] - m[1]), 0.5 * (p[2] - m[2])};
        }
    }
};

/// A cell that the solver does not advance: inside the body of the problem, or below the interface to the spherical shell. The cells of
/// the shell itself all lie outside the body (checked at start-up, createShell).
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE bool excludedCell(const CellMetric& mt, Real x, Real y, Real z, Real time, int s, ObstacleState& obs,
                                                           const ProblemParams& prob) {
    if (mt.on) return false;
    const bool body = ProblemObstacle(x, y, z, time, s, obs, prob);
    return body || (mt.r_cover > 0.0 && x * x + y * y + z * z < mt.r_cover * mt.r_cover);
}

} // namespace Tulip
#endif
