#ifndef TULIP_SHELL_GRID_H
#define TULIP_SHELL_GRID_H
/**
 * @file ShellGrid.H
 * @brief Index layout, metric tables and panel communication of the spherical shell.
 *
 * Index space (cell-centred, one BoxArray for all panels): i = radius, j = xi, k = eta. Panel p occupies
 *     i in [0, nr), j in [p * stride, p * stride + n), k in [0, n),    stride = n + kGap,
 * so that the panels never touch in index space: MultiFab::FillBoundary exchanges ghost cells inside a panel only, and the 12
 * edges of the cube are joined by amrex::NonLocalBC with one MultiBlockIndexMapping per panel side (24).
 */
#include "src/Shell/CubedSphere.H"

#if (AMREX_SPACEDIM == 3)

#include <AMReX_Geometry.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_MultiFab.H>
#include <AMReX_NonLocalBC.H>

#include <memory>
#include <vector>

namespace Tulip::Shell {

constexpr int kNGrow = 2;     ///< ghost cells of the state: piecewise-linear reconstruction
constexpr int kNGrowTan = 6;  ///< tangential ghost cells of the raw panel copy: kNGrow ghost columns + shift <= 1.5 cells + cubic stencil
constexpr int kGap = 16;      ///< index gap between panels (> 2 kNGrowTan)

/// Sides of a panel: 0 = xi low, 1 = xi high, 2 = eta low, 3 = eta high
constexpr int kSides = 4;

/// Metric data for device kernels (plain pointers into the tables of Grid; faces in the frame of the panel)
struct GridData {
    int nr{0}, n{0}, stride{0};
    Real dxi{0.0};
    const Real* rf{nullptr};       ///< radii of the faces, valid for i = -kNGrow .. nr + kNGrow
    const Real* rc{nullptr};       ///< reference radius of the cells, valid for i = -kNGrow .. nr + kNGrow - 1
    const Real* arc_xi{nullptr};   ///< angle spanned by the xi faces, (n+1) x n
    const Real* arc_eta{nullptr};  ///< angle spanned by the eta faces, n x (n+1)
    const Vector3* w{nullptr};     ///< vector solid angle W of the cells, n x n
    const Real* iom{nullptr};      ///< 1 / |W| of the cells, n x n
    const Real* ivr{nullptr};      ///< 3 / (r2^3 - r1^3) of the cells, valid for i = -kNGrow .. nr + kNGrow - 1

    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE int panel(int j) const { return (j + kGap / 2) / stride; }
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real xiNode(int jl) const { return -Real(0.25) * kPi + jl * dxi; }

    /// unit direction and size |W| of the angular cell (jl, k), jl = j - panel * stride, valid cells only
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Vector3 cellDirection(int p, int jl, int k, Real& omega) const {
        const Vector3& v = w[jl + n * k];
        omega = v.norm();
        return toCartesian(panelFrame(p), {v.x / omega, v.y / omega, v.z / omega});
    }
    /// Panel of the direction x and its position (sj, sk) in cells, cell centres at integers
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE int locate(const Vector3& x, Real& sj, Real& sk) const {
        int p = 0;
        Real best = -1.0e300;
        for (int q = 0; q < kPanels; ++q) {
            const Real c = dot(panelFrame(q).c, x);
            if (c > best) { best = c; p = q; }
        }
        const PanelFrame f = panelFrame(p);
        sj = (std::atan2(dot(f.a, x), best) + Real(0.25) * kPi) / dxi - Real(0.5);
        sk = (std::atan2(dot(f.b, x), best) + Real(0.25) * kPi) / dxi - Real(0.5);
        return p;
    }
    /// position of the cell centre
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Vector3 position(int i, int j, int k) const {
        const int p = panel(j);
        Real om;
        const Vector3 d = cellDirection(p, j - p * stride, k, om);
        return {rc[i] * d.x, rc[i] * d.y, rc[i] * d.z};
    }
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real volume(int i, int j, int k) const {
        const int p = panel(j);
        return w[j - p * stride + n * k].norm() * (rf[i + 1] * rf[i + 1] * rf[i + 1] - rf[i] * rf[i] * rf[i]) / Real(3.0);
    }
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real invVolume(int i, int j, int k) const {
        const int p = panel(j);
        return iom[j - p * stride + n * k] * ivr[i];
    }
    /// Position of the centre of any cell, the ghost cells beyond the sides of the panel included (there: the continued coordinates
    /// of the panel, where fillPanelGhosts interpolates)
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Vector3 positionExt(int i, int j, int k) const {
        const int p = panel(j), jl = j - p * stride;
        if (jl >= 0 && jl < n && k >= 0 && k < n) return position(i, j, k);
        const Vector3 d = toCartesian(panelFrame(p), localDirection(xiNode(jl) + Real(0.5) * dxi, xiNode(k) + Real(0.5) * dxi));
        return {rc[i] * d.x, rc[i] * d.y, rc[i] * d.z};
    }
    /// Area, unit normal (towards increasing index) and centre of the lower face of cell (i, j, k) in direction d
    AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void face(int d, int i, int j, int k, Real& area, Vector3& nrm, Vector3& x) const {
        // the upper xi face of a panel (jl = n) has the index of the first cell beyond it, still nearest to its panel (kGap / 2)
        const int p = panel(j), jl = j - p * stride;
        const PanelFrame f = panelFrame(p);
        if (d == 0) {
            Real om;
            nrm = cellDirection(p, jl, k, om);
            area = om * rf[i] * rf[i];
            x = {rf[i] * nrm.x, rf[i] * nrm.y, rf[i] * nrm.z};
            return;
        }
        const Real rm = Real(0.5) * (rf[i] + rf[i + 1]), ring = Real(0.5) * (rf[i + 1] * rf[i + 1] - rf[i] * rf[i]);
        Vector3 e;
        if (d == 1) {
            area = arc_xi[jl + (n + 1) * k] * ring;
            nrm = toCartesian(f, normalXi(xiNode(jl)));
            e = toCartesian(f, localDirection(xiNode(jl), xiNode(k) + Real(0.5) * dxi));
        } else {
            area = arc_eta[jl + n * k] * ring;
            nrm = toCartesian(f, normalEta(xiNode(k)));
            e = toCartesian(f, localDirection(xiNode(jl) + Real(0.5) * dxi, xiNode(k)));
        }
        x = {rm * e.x, rm * e.y, rm * e.z};
    }
};

class Grid {
public:
    /// Radial cells: nr between r_min and r_max, each `stretch` times the one below. Angular cells: n x n per panel.
    void define(int nr, int n, Real r_min, Real r_max, Real stretch, int max_grid_r, int max_grid_a);

    const amrex::BoxArray& boxArray() const { return m_ba; }
    const amrex::DistributionMapping& distributionMap() const { return m_dm; }
    /// The same boxes, those at the inner and outer radius extended by the kNGrow radial ghost cells (same distribution)
    const amrex::BoxArray& extendedBoxArray() const { return m_ba_ext; }
    /// Geometry of the INDEX space (unit cells): box layout and plotfiles only, the metric is in data()
    const amrex::Geometry& indexGeometry() const { return m_geom; }
    GridData data() const { return m_data; }
    amrex::Box panelBox(int p) const;

    /**
     * @brief Fills the ghost cells of `w` across the sides of the panels.
     *
     * The coordinate lines of two adjacent panels meet at the edge but continue in different directions. A ghost cell at xi beyond
     * pi/4 has its centre exactly on a cell row of the neighbour (same distance from the edge) but shifted ALONG this row to
     * tan(eta') = tan(eta) / tan(xi): the values of the row are interpolated there with a cubic polynomial (Ronchi+ 1996, the
     * composite-mesh treatment). All vector components are Cartesian and need no transformation.
     * `w` lives on extendedBoxArray(), its radial ghost cells filled. The cells beyond two sides at once (a corner of the cube has
     * no fourth neighbour) take the plane through the three cells around them.
     * `positive[c]` marks components that must stay positive (linear interpolation if the cubic leaves [min/2, 2 max]).
     */
    void fillPanelGhosts(amrex::MultiFab& w, const std::vector<int>& positive) const;

    /**
     * @brief Makes the fluxes through the panel edges unique.
     *
     * The two panels compute the flux through a shared face from differently interpolated states. Both are replaced by their mean,
     * so that what leaves one panel enters the other to round-off. Fluxes are integrated over the face, vectors Cartesian.
     */
    void matchEdgeFluxes(amrex::MultiFab& flux_xi, amrex::MultiFab& flux_eta) const;

private:
    struct Joint {   ///< one side of one panel: ghost region and mapping to the neighbour
        int panel, side, nbr_side;
        amrex::Box ghost, ghost_ext;   ///< kNGrow deep, whole side; ghost_ext with the radial ghost cells
        amrex::NonLocalBC::MultiBlockIndexMapping map;
        std::unique_ptr<amrex::NonLocalBC::MultiBlockCommMetaData> cmd_state, cmd_flux;
    };
    void buildJoints();

    int m_nr{0}, m_n{0}, m_stride{0};
    amrex::BoxArray m_ba, m_ba_ext;
    amrex::DistributionMapping m_dm;
    amrex::Geometry m_geom;
    GridData m_data;
    amrex::Gpu::DeviceVector<Real> m_rf, m_rc, m_arc_xi, m_arc_eta, m_iom, m_ivr;
    amrex::Gpu::DeviceVector<Vector3> m_w;
    std::vector<Joint> m_joints;
};

} // namespace Tulip::Shell
#endif // AMREX_SPACEDIM == 3
#endif
