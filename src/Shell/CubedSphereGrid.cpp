#include "src/Shell/ShellGrid.H"

#if (AMREX_SPACEDIM == 3)

#include <AMReX_ParallelDescriptor.H>
#include <AMReX_Print.H>

using namespace amrex;

namespace Tulip::Shell {

Box Grid::panelBox(int p) const {
    return Box(IntVect(0, p * m_stride, 0), IntVect(m_nr - 1, p * m_stride + m_n - 1, m_n - 1));
}

void Grid::define(int nr, int n, Real r_min, Real r_max, Real stretch, int max_grid_r, int max_grid_a) {
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(nr >= 2 && n >= 8 && r_min > 0.0 && r_max > r_min && stretch > 0.0, "shell: bad grid parameters");
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(max_grid_a >= 4, "shell: angular boxes must be at least 4 cells wide");
    m_nr = nr; m_n = n; m_stride = n + kGap;

    // --- boxes
    BoxList bl;
    for (int p = 0; p < kPanels; ++p) bl.push_back(panelBox(p));
    m_ba = BoxArray(bl);
    m_ba.maxSize(IntVect(max_grid_r, max_grid_a, max_grid_a));
    m_dm = DistributionMapping(m_ba);
    BoxList ble;
    for (int b = 0; b < static_cast<int>(m_ba.size()); ++b) {
        Box bx = m_ba[b];
        if (bx.smallEnd(0) == 0) bx.growLo(0, kNGrow);
        if (bx.bigEnd(0) == nr - 1) bx.growHi(0, kNGrow);
        ble.push_back(bx);
    }
    m_ba_ext = BoxArray(ble);
    const Box dom(IntVect(0), IntVect(nr - 1, (kPanels - 1) * m_stride + n - 1, n - 1));
    const RealBox rb({0., 0., 0.}, {Real(dom.length(0)), Real(dom.length(1)), Real(dom.length(2))});
    m_geom.define(dom, rb, 0, {0, 0, 0});

    // --- radial grid, continued by kNGrow cells on both sides
    const int ng = kNGrow;
    const Real dr0 = (std::abs(stretch - 1.0) < 1.0e-12) ? (r_max - r_min) / nr
                                                          : (r_max - r_min) * (stretch - 1.0) / (std::pow(stretch, nr) - 1.0);
    Vector<Real> rf(nr + 1 + 2 * ng), rc(nr + 2 * ng);
    rf[ng] = r_min;
    for (int i = 0; i < nr + ng; ++i) rf[ng + i + 1] = rf[ng + i] + dr0 * std::pow(stretch, i);
    rf[ng + nr] = r_max;
    for (int i = 1; i <= ng; ++i) rf[ng - i] = rf[ng - i + 1] - dr0 * std::pow(stretch, -i);
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(rf[0] > 0.0, "shell: the ghost cells reach r <= 0");
    // reference radius: volume centroid of the cell, 3/4 (r2^4 - r1^4) / (r2^3 - r1^3)
    for (int i = 0; i < nr + 2 * ng; ++i) {
        const Real a = rf[i], b = rf[i + 1];
        rc[i] = 0.75 * (a + b) * (a * a + b * b) / (a * a + a * b + b * b);
    }

    // --- angular metric (the same for all panels, in the frame of the panel)
    m_data.dxi = 0.5 * kPi / n;
    auto node = [&](int j) { return -0.25 * kPi + j * m_data.dxi; };
    Vector<Real> ax((n + 1) * n), ae(n * (n + 1));
    Vector<Vector3> w(n * n);
    for (int k = 0; k < n; ++k)
        for (int j = 0; j <= n; ++j) {
            ax[j + (n + 1) * k] = angleBetween(localDirection(node(j), node(k)), localDirection(node(j), node(k + 1)));
            ae[k + n * j] = angleBetween(localDirection(node(k), node(j)), localDirection(node(k + 1), node(j)));
        }
    for (int k = 0; k < n; ++k)
        for (int j = 0; j < n; ++j) {
            const Real t0 = ax[j + (n + 1) * k], t1 = ax[j + 1 + (n + 1) * k], s0 = ae[j + n * k], s1 = ae[j + n * (k + 1)];
            const Vector3 m0 = normalXi(node(j)), m1 = normalXi(node(j + 1)), q0 = normalEta(node(k)), q1 = normalEta(node(k + 1));
            w[j + n * k] = {-0.5 * (t1 * m1.x - t0 * m0.x + s1 * q1.x - s0 * q0.x), -0.5 * (t1 * m1.y - t0 * m0.y + s1 * q1.y - s0 * q0.y),
                            -0.5 * (t1 * m1.z - t0 * m0.z + s1 * q1.z - s0 * q0.z)};
        }

    auto upload = [](auto& dst, const auto& src) {
        dst.resize(src.size());
        Gpu::copy(Gpu::hostToDevice, src.begin(), src.end(), dst.begin());
    };
    upload(m_rf, rf); upload(m_rc, rc); upload(m_arc_xi, ax); upload(m_arc_eta, ae); upload(m_w, w);
    Vector<Real> iom(n * n), ivr(nr + 2 * ng);
    for (int m = 0; m < n * n; ++m) iom[m] = 1.0 / w[m].norm();
    for (int i = 0; i < nr + 2 * ng; ++i) ivr[i] = 3.0 / (rf[i + 1] * rf[i + 1] * rf[i + 1] - rf[i] * rf[i] * rf[i]);
    upload(m_iom, iom); upload(m_ivr, ivr);
    m_data.nr = nr; m_data.n = n; m_data.stride = m_stride;
    m_data.rf = m_rf.data() + ng; m_data.rc = m_rc.data() + ng;
    m_data.arc_xi = m_arc_xi.data(); m_data.arc_eta = m_arc_eta.data(); m_data.w = m_w.data();
    m_data.iom = m_iom.data(); m_data.ivr = m_ivr.data() + ng;

    buildJoints();
}

/// Connectivity from the panel frames: the neighbour across a side is the panel whose centre lies in the direction of that side
void Grid::buildJoints() {
    m_joints.clear();
    const int n = m_n;
    auto neg = [](const Vector3& v) { return Vector3{-v.x, -v.y, -v.z}; };
    for (int p = 0; p < kPanels; ++p) {
        const PanelFrame f = panelFrame(p);
        for (int s = 0; s < kSides; ++s) {
            const Vector3 out = (s == 0) ? neg(f.a) : (s == 1) ? f.a : (s == 2) ? neg(f.b) : f.b;
            const Vector3 tan = (s < 2) ? f.b : f.a;
            int q = -1;
            for (int m = 0; m < kPanels; ++m) if (dot(panelFrame(m).c, out) > 0.5) q = m;
            const PanelFrame g = panelFrame(q);
            // side of q that faces the centre of p
            const Real pa = dot(f.c, g.a), pb = dot(f.c, g.b);
            const int t = (pa < -0.5) ? 0 : (pa > 0.5) ? 1 : (pb < -0.5) ? 2 : 3;
            const int orient = (dot(tan, (t < 2) ? g.b : g.a) > 0.0) ? 1 : -1;

            Joint J;
            J.panel = p; J.side = s; J.nbr_side = t;
            const Box pb_ = panelBox(p);
            const int dn = (s < 2) ? 1 : 2, dt = (s < 2) ? 2 : 1;       // normal and tangential index directions here
            const int qn = (t < 2) ? 1 : 2, qt = (t < 2) ? 2 : 1;       // and in the neighbour
            J.ghost = (s % 2 == 0) ? adjCellLo(pb_, dn, kNGrow) : adjCellHi(pb_, dn, kNGrow);
            J.ghost_ext = amrex::grow(J.ghost, 0, kNGrow);

            // source index = S * (destination index) + C in each direction
            const Box qb = panelBox(q);
            IntVect perm(0, 0, 0), S(1, 1, 1), C(0, 0, 0);
            perm[qn] = dn; perm[qt] = dt;
            // depth g = 0 (first ghost cell) ... maps to the cell g away from the side t of q
            const int first_ghost = (s % 2 == 0) ? pb_.smallEnd(dn) - 1 : pb_.bigEnd(dn) + 1, dir_out = (s % 2 == 0) ? -1 : 1;
            const int first_src = (t % 2 == 0) ? qb.smallEnd(qn) : qb.bigEnd(qn), dir_in = (t % 2 == 0) ? 1 : -1;
            S[qn] = dir_in * dir_out;
            C[qn] = first_src - S[qn] * first_ghost;
            S[qt] = orient;
            C[qt] = (orient > 0) ? qb.smallEnd(qt) - pb_.smallEnd(dt) : qb.bigEnd(qt) + pb_.smallEnd(dt);
            J.map.permutation = perm;
            J.map.sign = S;
            for (int d = 0; d < 3; ++d) J.map.offset[d] = -S[d] * C[d];   // MultiBlockIndexMapping: src = sign (dst - offset)

            // self-check: the ghost region maps onto valid cells of the neighbour
            AMREX_ALWAYS_ASSERT(qb.contains(NonLocalBC::Image(J.map, J.ghost)));
            // The destination boxes are grown here and ngrow = 0 is passed: MultiBlockCommMetaData applies its ngrow to the SOURCE
            // boxes too, and would then copy from ghost cells of the neighbour that are not filled (or do not exist).
            BoxArray ba_state = m_ba_ext, ba_flux = m_ba;
            ba_state.grow(IntVect(0, kNGrowTan, kNGrowTan));
            ba_flux.grow(IntVect(0, 1, 1));
            J.cmd_state = std::make_unique<NonLocalBC::MultiBlockCommMetaData>(ba_state, m_dm, J.ghost_ext, m_ba_ext, m_dm, IntVect(0), J.map);
            J.cmd_flux = std::make_unique<NonLocalBC::MultiBlockCommMetaData>(ba_flux, m_dm, J.ghost, m_ba, m_dm, IntVect(0), J.map);
            m_joints.push_back(std::move(J));
        }
    }
    amrex::ignore_unused(n);
}

void Grid::fillPanelGhosts(MultiFab& w, const std::vector<int>& positive) const {
    BL_PROFILE("Grid::fillPanelGhosts");
    const int nc = w.nComp();
    AMREX_ALWAYS_ASSERT(static_cast<int>(positive.size()) == nc);
    AMREX_ALWAYS_ASSERT(w.boxArray() == m_ba_ext);
    MultiFab raw(m_ba_ext, m_dm, nc, IntVect(0, kNGrowTan, kNGrowTan));
    for (const auto& J : m_joints) NonLocalBC::ParallelCopy(raw, w, *J.cmd_state, 0, 0, nc, J.map);

    Gpu::DeviceVector<int> pos(nc);
    Gpu::copy(Gpu::hostToDevice, positive.begin(), positive.end(), pos.begin());
    const int* ppos = pos.data();
    const int n = m_n;
    const Real dxi = m_data.dxi;
    for (MFIter mfi(w); mfi.isValid(); ++mfi) {
        const Box vb = mfi.validbox();
        for (const auto& J : m_joints) {
            const int dn = (J.side < 2) ? 1 : 2, dt = (J.side < 2) ? 2 : 1;
            // the ghost columns next to the box along the joint included (stencils that read edge ghost cells)
            const Box gb = amrex::grow(vb, IntVect(0, kNGrow, kNGrow)) & J.ghost_ext;
            if (gb.isEmpty()) continue;
            const Box pb = panelBox(J.panel);
            const int t0 = pb.smallEnd(dt);
            const int edge = (J.side % 2 == 0) ? pb.smallEnd(dn) - 1 : pb.bigEnd(dn) + 1, sgn = (J.side % 2 == 0) ? -1 : 1;
            auto a = w.array(mfi);
            auto const& r = raw.const_array(mfi);
            ParallelFor(gb, nc, [=] AMREX_GPU_DEVICE(int i, int j, int k, int c) noexcept {
                const int in = (dn == 1) ? j : k, it = (dt == 1) ? j : k;
                const int depth = sgn * (in - edge);
                const Real xi = 0.25 * kPi + (depth + 0.5) * dxi, eta = -0.25 * kPi + (it - t0 + 0.5) * dxi;
                const Real s = (std::atan(std::tan(eta) / std::tan(xi)) + 0.25 * kPi) / dxi - 0.5;   // position in cells along the row
                const int m0 = amrex::max(0, amrex::min(n - 4, static_cast<int>(std::floor(s)) - 1));
                const Real x = s - m0;
                auto val = [&](int m) { return (dt == 1) ? r(i, t0 + m0 + m, k, c) : r(i, j, t0 + m0 + m, c); };
                const Real f0 = val(0), f1 = val(1), f2 = val(2), f3 = val(3);
                Real q = -f0 * (x - 1) * (x - 2) * (x - 3) / 6.0 + f1 * x * (x - 2) * (x - 3) / 2.0 - f2 * x * (x - 1) * (x - 3) / 2.0 +
                         f3 * x * (x - 1) * (x - 2) / 6.0;
                if (ppos[c]) {
                    const Real lo = amrex::min(f0, f1, f2, f3), hi = amrex::max(f0, f1, f2, f3);
                    if (q < 0.5 * lo || q > 2.0 * hi) {
                        const int l = amrex::max(0, amrex::min(2, static_cast<int>(std::floor(x))));
                        const Real fl[4] = {f0, f1, f2, f3}, y = amrex::max(Real(0.0), amrex::min(Real(1.0), x - l));
                        q = (1.0 - y) * fl[l] + y * fl[l + 1];
                    }
                }
                a(i, j, k, c) = q;
            });
        }
    }
    // corners of the panels
    for (MFIter mfi(w); mfi.isValid(); ++mfi) {
        const Box vb = mfi.validbox();
        const Box pb = panelBox(m_data.panel(vb.smallEnd(1)));
        for (int cj = 0; cj < 2; ++cj) for (int ck = 0; ck < 2; ++ck) {
            const int je = cj ? pb.bigEnd(1) : pb.smallEnd(1), ke = ck ? pb.bigEnd(2) : pb.smallEnd(2);
            if (!(cj ? vb.bigEnd(1) == je : vb.smallEnd(1) == je) || !(ck ? vb.bigEnd(2) == ke : vb.smallEnd(2) == ke)) continue;
            Box b = vb;
            b.setRange(1, cj ? je + 1 : je - kNGrow, kNGrow).setRange(2, ck ? ke + 1 : ke - kNGrow, kNGrow);
            auto a = w.array(mfi);
            ParallelFor(b, nc, [=] AMREX_GPU_DEVICE(int i, int j, int k, int c) noexcept {
                const Real p = a(i, je, k, c), q = a(i, j, ke, c), s = p + q - a(i, je, ke, c);
                a(i, j, k, c) = (ppos[c] && s < Real(0.5) * amrex::min(p, q)) ? Real(0.5) * (p + q) : s;
            });
        }
    }
    Gpu::streamSynchronize();
}

void Grid::matchEdgeFluxes(MultiFab& fx, MultiFab& fe) const {
    BL_PROFILE("Grid::matchEdgeFluxes");
    const int nc = fx.nComp();
    // outward flux through each of the four panel sides, stored in the valid cell at that side
    MultiFab out(m_ba, m_dm, kSides * nc, IntVect(0, 1, 1));
    auto forSides = [&](auto&& body) {
        for (MFIter mfi(out); mfi.isValid(); ++mfi) {
            const Box vb = mfi.validbox();
            for (const auto& J : m_joints) {
                const Box pb = panelBox(J.panel);
                const int dn = (J.side < 2) ? 1 : 2;
                const Box cells = vb & ((J.side % 2 == 0) ? bdryLo(pb, dn).setType(IndexType::TheCellType())
                                                          : adjCellHi(pb, dn).shift(dn, -1));
                if (cells.isEmpty() || !pb.contains(cells)) continue;
                body(mfi, J, cells);
            }
        }
        Gpu::streamSynchronize();
    };
    forSides([&](MFIter& mfi, const Joint& J, const Box& cells) {
        const int up = J.side % 2, hj = (J.side == 1), hk = (J.side == 3), sc = J.side * nc;
        const Real sg = up ? 1.0 : -1.0;
        auto const& f = (J.side < 2 ? fx : fe).const_array(mfi);
        auto o = out.array(mfi);
        ParallelFor(cells, nc, [=] AMREX_GPU_DEVICE(int i, int j, int k, int c) noexcept { o(i, j, k, sc + c) = sg * f(i, j + hj, k + hk, c); });
    });
    MultiFab nbr(m_ba, m_dm, kSides * nc, IntVect(0, 1, 1));
    for (const auto& J : m_joints)   // of the neighbour only the side facing this panel is needed
        NonLocalBC::ParallelCopy(nbr, out, *J.cmd_flux, J.nbr_side * nc, 0, nc, J.map);
    forSides([&](MFIter& mfi, const Joint& J, const Box& cells) {
        const int up = J.side % 2, hj = (J.side == 1), hk = (J.side == 3), sc = J.side * nc;
        const int gj = (J.side == 0) ? -1 : hj, gk = (J.side == 2) ? -1 : hk;
        const Real sg = up ? 1.0 : -1.0;
        auto const& f = (J.side < 2 ? fx : fe).array(mfi);
        auto const& o = out.const_array(mfi);
        auto const& b = nbr.const_array(mfi);
        ParallelFor(cells, nc, [=] AMREX_GPU_DEVICE(int i, int j, int k, int c) noexcept {
            f(i, j + hj, k + hk, c) = sg * 0.5 * (o(i, j, k, sc + c) - b(i, j + gj, k + gk, c));
        });
    });
}

} // namespace Tulip::Shell
#endif // AMREX_SPACEDIM == 3
