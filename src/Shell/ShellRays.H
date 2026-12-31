#ifndef TULIP_SHELL_RAYS_H
#define TULIP_SHELL_RAYS_H
/**
 * @file ShellRays.H
 * @brief Straight rays along +x through the spherical shell.
 *
 * The photon flux of a spectral bin in a cell of the shell is F = F_in(y, z) exp(-sum_p sigma_p N_p), with N_p the column of the
 * absorber p along the line of constant (y, z) from the sphere r_max to the cell, and F_in the flux that arrives at r_max. A line crosses
 * the sphere of radius a at x = -+ sqrt(a^2 - y^2 - z^2): it is cut at the faces of the radial layers, and each piece into parts that span
 * at most one angular cell, integrated with two Gauss points. The density is bilinear in the two angles and linear with a limited slope
 * in the radius within a layer; its mean over a layer is the density of the cell, so that a radial line absorbs layer by layer what the
 * source terms of the cells take from it.
 * A line that meets r_min is blocked there.
 *
 * A line passes through panels of many ranks. Every rank therefore holds the densities of the absorbers of the whole shell
 * (8 bytes per cell and absorber) and follows the lines of its own cells without communication.
 */
#include "src/Shell/ShellGrid.H"

#if (AMREX_SPACEDIM == 3)

namespace Tulip::Shell {

class Rays {
public:
    /// comps: number of absorbers
    void define(const GridData& g, int comps);
    bool defined() const { return m_nc > 0; }
    int numAbsorbers() const { return m_nc; }
    /// Collective. rho[p]: MultiFab with the density of absorber p in component 0, on the grid of the shell
    void setDensities(const std::vector<const amrex::MultiFab*>& rho);
    /// N[p] = integral of the density of p along (y, z) from x0 to x1 (the parts beyond r_max excluded); false: the line meets r_min
    /// before x1 (and x1 is not in front of the body)
    bool column(Real y, Real z, Real x0, Real x1, Real* N) const;
    /// The part xa <= x <= xb of the line through the centre of the cell that lies in the cell
    void chord(int i, int j, int k, Real& xa, Real& xb) const;

private:
    void density(int i, const Vector3& x, Real f, Real* N) const;   ///< N += f * density at x in layer i
    std::size_t index(int c, int p, int i, int jl, int k) const {
        return c + static_cast<std::size_t>(m_nc) * (i + static_cast<std::size_t>(m_g.nr) * ((jl + 1) + (m_g.n + 2) * ((k + 1) + static_cast<std::size_t>(m_g.n + 2) * p)));
    }
    GridData m_g;
    int m_nc{0};
    std::vector<Real> m_rho;                 ///< all panels, with one ghost column around each
    struct Ghost { int p, jl, k, q, sj, sk; Real fj, fk; };
    std::vector<Ghost> m_ghost;              ///< ghost columns: panel, column; source panel, lower column, weights
};

/// Photon flux arriving at the shell along +x: values on a square grid of (y, z), known by every rank, at two times
struct EntranceMap {
    int m{0}, nb{0};                         ///< nodes per direction, bins
    Real lo{0.0}, h{0.0};
    std::vector<Real> f[2];
    Real t[2]{0.0, 0.0};
    void define(Real r_max, Real spacing, int bins);
    Real node(int a) const { return lo + a * h; }
    /// Fluxes at (y, z), extrapolated in time by one interval at most
    void at(Real y, Real z, Real time, Real* out) const;
};

} // namespace Tulip::Shell
#endif
#endif
