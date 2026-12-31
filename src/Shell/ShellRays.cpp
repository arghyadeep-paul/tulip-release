/**
 * @file ShellRays.cpp
 * @brief Rays through the spherical shell (see ShellRays.H).
 */
#include "src/Shell/ShellRays.H"

#if (AMREX_SPACEDIM == 3)

#include <AMReX_ParallelDescriptor.H>
#include <algorithm>

namespace Tulip::Shell {

void Rays::define(const GridData& g, int comps) {
    m_g = g;
    m_nc = comps;
    m_rho.assign(static_cast<std::size_t>(comps) * g.nr * (g.n + 2) * (g.n + 2) * kPanels, 0.0);
    m_ghost.clear();
    for (int p = 0; p < kPanels; ++p) {
        for (int k = -1; k <= g.n; ++k) {
            for (int jl = -1; jl <= g.n; ++jl) {
                if (jl >= 0 && jl < g.n && k >= 0 && k < g.n) continue;
                const Vector3 d = g.positionExt(0, p * g.stride + jl, k);
                Ghost G;
                G.p = p; G.jl = jl; G.k = k;
                Real sj, sk;
                G.q = g.locate(d, sj, sk);
                G.sj = std::max(0, std::min(g.n - 2, static_cast<int>(std::floor(sj))));
                G.sk = std::max(0, std::min(g.n - 2, static_cast<int>(std::floor(sk))));
                G.fj = sj - G.sj;
                G.fk = sk - G.sk;
                m_ghost.push_back(G);
            }
        }
    }
}

void Rays::setDensities(const std::vector<const amrex::MultiFab*>& rho) {
    std::fill(m_rho.begin(), m_rho.end(), 0.0);
    amrex::Gpu::streamSynchronize();
    for (int c = 0; c < m_nc; ++c) {
        for (amrex::MFIter mfi(*rho[c]); mfi.isValid(); ++mfi) {
            auto a = rho[c]->const_array(mfi);
            const int p = m_g.panel(mfi.validbox().smallEnd(1));
            amrex::LoopOnCpu(mfi.validbox(), [&](int i, int j, int k) {
                m_rho[index(c, p, i, j - p * m_g.stride, k)] = std::max(a(i, j, k, 0), Real(0.0));
            });
        }
    }
    amrex::ParallelDescriptor::ReduceRealSum(m_rho.data(), static_cast<int>(m_rho.size()));
    for (const Ghost& G : m_ghost) {
        for (int i = 0; i < m_g.nr; ++i) {
            for (int c = 0; c < m_nc; ++c) {
                const Real v = (1.0 - G.fk) * ((1.0 - G.fj) * m_rho[index(c, G.q, i, G.sj, G.sk)] + G.fj * m_rho[index(c, G.q, i, G.sj + 1, G.sk)]) +
                               G.fk * ((1.0 - G.fj) * m_rho[index(c, G.q, i, G.sj, G.sk + 1)] + G.fj * m_rho[index(c, G.q, i, G.sj + 1, G.sk + 1)]);
                m_rho[index(c, G.p, i, G.jl, G.k)] = std::max(v, Real(0.0));   // beyond a corner of the cube the weights extrapolate
            }
        }
    }
}

void Rays::density(int i, const Vector3& x, Real f, Real* N) const {
    Real sj, sk;
    const int p = m_g.locate(x, sj, sk);
    const int j = std::max(-1, std::min(m_g.n - 1, static_cast<int>(std::floor(sj)))), k = std::max(-1, std::min(m_g.n - 1, static_cast<int>(std::floor(sk))));
    const Real fj = sj - j, fk = sk - k;
    const Real w[4] = {(1.0 - fk) * (1.0 - fj), (1.0 - fk) * fj, fk * (1.0 - fj), fk * fj};
    const Real* a[4] = {&m_rho[index(0, p, i, j, k)], &m_rho[index(0, p, i, j + 1, k)], &m_rho[index(0, p, i, j, k + 1)], &m_rho[index(0, p, i, j + 1, k + 1)]};
    const int dn = (i > 0) ? -m_nc : 0, up = (i < m_g.nr - 1) ? m_nc : 0;
    // coordinate of x in its layer, -1/2 .. 1/2 (difference of squares: accurate for thin layers)
    const Real a0 = m_g.rf[i], a1 = m_g.rf[i + 1], u = (x.norm2() - a0 * a0) / ((x.norm() + a0) * (a1 - a0)) - 0.5;
    for (int q = 0; q < m_nc; ++q) {
        Real c = 0.0, l = 0.0, r = 0.0;
        for (int m = 0; m < 4; ++m) { c += w[m] * a[m][q]; l += w[m] * a[m][q + dn]; r += w[m] * a[m][q + up]; }
        // limited slope per layer; at the first and last layer the difference to the only neighbour
        const Real dl = c - l, dr = r - c;
        Real s = 0.0;
        if (!dn) s = dr; else if (!up) s = dl;
        else if (dl * dr > 0.0) s = std::copysign(std::min(std::min(2.0 * std::abs(dl), 2.0 * std::abs(dr)), 0.5 * std::abs(dl + dr)), dl);
        s = std::max(-1.9 * c, std::min(1.9 * c, s));   // positive in the whole layer
        N[q] += f * (c + s * u);
    }
}

bool Rays::column(Real y, Real z, Real x0, Real x1, Real* N) const {
    for (int c = 0; c < m_nc; ++c) N[c] = 0.0;
    const Real b2 = y * y + z * z, R = m_g.rf[m_g.nr], rm = m_g.rf[0];
    if (b2 < rm * rm && x1 > -std::sqrt(rm * rm - b2) * (1.0 + 1.0e-12)) return false;
    if (!(b2 < R * R)) return true;
    const Real xr = std::sqrt(R * R - b2);
    x0 = std::max(x0, -xr);
    x1 = std::min(x1, xr);
    if (!(x1 > x0)) return true;
    int lo = 0, hi = m_g.nr;   // layer of the start: rf[lo] <= r < rf[hi]
    const Real r0 = std::sqrt(b2 + x0 * x0);
    while (hi - lo > 1) { const int m = (lo + hi) / 2; if (m_g.rf[m] <= r0) lo = m; else hi = m; }
    int i = lo;
    bool inward = x0 < 0.0;
    Real x = x0;
    while (x < x1 && i >= 0 && i < m_g.nr) {
        Real xn;
        const int layer = i;
        if (inward && m_g.rf[i] * m_g.rf[i] > b2) {
            xn = -std::sqrt(m_g.rf[i] * m_g.rf[i] - b2);
            --i;
        } else {
            xn = std::sqrt(std::max(m_g.rf[i + 1] * m_g.rf[i + 1] - b2, Real(0.0)));
            ++i;
            inward = false;
        }
        const Real xe = std::min(xn, x1);
        if (!(xe > x)) continue;
        // angle between the two ends
        const Real angle = std::abs(std::atan2(std::sqrt(b2) * (xe - x), b2 + x * xe));
        const int parts = std::max(1, static_cast<int>(std::ceil(angle / m_g.dxi)));
        const Real s = (xe - x) / parts;
        // Gauss points: r along the line is quadratic near its closest point to the centre, where a line stays in a layer for long
        for (int q = 0; q < parts; ++q) {
            density(layer, Vector3{x + (q + 0.5 - 0.5 / std::sqrt(3.0)) * s, y, z}, 0.5 * s, N);
            density(layer, Vector3{x + (q + 0.5 + 0.5 / std::sqrt(3.0)) * s, y, z}, 0.5 * s, N);
        }
        x = xe;
    }
    return true;
}

void Rays::chord(int i, int j, int k, Real& xa, Real& xb) const {
    const int p = m_g.panel(j), jl = j - p * m_g.stride;
    const Vector3 c = m_g.position(i, j, k);
    const Real b2 = c.y * c.y + c.z * c.z, a1 = m_g.rf[i + 1], a0 = m_g.rf[i];
    xb = std::sqrt(std::max(a1 * a1 - b2, Real(0.0)));
    xa = -xb;
    if (a0 * a0 > b2) {
        const Real s = std::sqrt(a0 * a0 - b2);
        if (c.x < 0.0) xb = -s; else xa = s;
    }
    // the four side faces lie in planes through the centre
    const PanelFrame f = panelFrame(p);
    const Vector3 n[4] = {toCartesian(f, normalXi(m_g.xiNode(jl))), toCartesian(f, normalXi(m_g.xiNode(jl + 1))),
                          toCartesian(f, normalEta(m_g.xiNode(k))), toCartesian(f, normalEta(m_g.xiNode(k + 1)))};
    for (const Vector3& v : n) {
        if (v.x == 0.0) continue;
        const Real x = -(v.y * c.y + v.z * c.z) / v.x;
        if (x > c.x) xb = std::min(xb, x); else xa = std::max(xa, x);
    }
}

void EntranceMap::define(Real r_max, Real spacing, int bins) {
    m = static_cast<int>(std::ceil(2.0 * r_max / spacing)) + 1;
    lo = -r_max;
    h = 2.0 * r_max / (m - 1);
    nb = bins;
    for (auto& v : f) v.assign(static_cast<std::size_t>(m) * m * nb, 0.0);
}

void EntranceMap::at(Real y, Real z, Real time, Real* out) const {
    const Real a = (y - lo) / h, b = (z - lo) / h;
    const int i = std::max(0, std::min(m - 2, static_cast<int>(std::floor(a)))), k = std::max(0, std::min(m - 2, static_cast<int>(std::floor(b))));
    const Real u = a - i, v = b - k;
    Real w = 0.0;
    if (t[1] > t[0]) w = std::max(Real(-1.0), std::min(Real(1.0), (time - t[1]) / (t[1] - t[0])));
    for (int q = 0; q < nb; ++q) {
        Real val[2];
        for (int s = 0; s < 2; ++s) {
            auto F = [&](int c, int d) { return f[s][q + static_cast<std::size_t>(nb) * (c + static_cast<std::size_t>(m) * d)]; };
            val[s] = (1.0 - v) * ((1.0 - u) * F(i, k) + u * F(i + 1, k)) + v * ((1.0 - u) * F(i, k + 1) + u * F(i + 1, k + 1));
        }
        out[q] = std::max(Real(0.0), std::min(Real(2.0) * val[1], val[1] + w * (val[1] - val[0])));
    }
}

} // namespace Tulip::Shell
#endif
