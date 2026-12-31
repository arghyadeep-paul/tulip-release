#ifndef TULIP_SHELL_CUBED_SPHERE_H
#define TULIP_SHELL_CUBED_SPHERE_H
/**
 * @file CubedSphere.H
 * @brief Geometry of the equiangular cubed sphere (Ronchi, Iacono & Paolucci 1996, J. Comput. Phys. 124, 93).
 *
 * The sphere is covered by six panels. Panel p has the orthonormal right-handed frame (c, a, b), c pointing to its centre, and
 * the angular coordinates -pi/4 <= xi, eta <= pi/4:
 *
 *     direction(xi, eta) = (c + tan(xi) a + tan(eta) b) / |...| .
 *
 * The lines xi = const and eta = const are great circles, i.e. they lie in planes through the centre of the sphere. A cell between
 * the radii r1 < r2 therefore has four plane side faces, each with one normal m and the area theta (r2^2 - r1^2) / 2, theta being the
 * angle that the side spans. The two radial faces are parts of spheres; their vector area is r^2 W with
 *
 *     W = int n dOmega = -1/2 sum_sides theta m_out ,
 *
 * which follows from the closure of the cone below the cell (the vector areas of a closed surface sum to zero). With these values
 * the six vector areas of every cell sum to zero to round-off, so a uniform state has no net flux.
 *
 * The volume used is V = |W| (r2^3 - r1^3) / 3 (the divergence theorem applied to the position vector with the vector areas above).
 * With it a radially symmetric state gives the same radial equations in every cell. |W| is smaller than the solid angle by a
 * relative O(dxi^2): the volume of the grid converges to that of the shell at second order.
 */
#include "src/Core/Types.H"

#include <AMReX_Array.H>
#include <cmath>

namespace Tulip::Shell {

using Real = amrex::Real;
using Tulip::Vector3;

constexpr int kPanels = 6;
constexpr Real kPi = 3.14159265358979323846;

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real dot(const Vector3& a, const Vector3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Vector3 cross(const Vector3& a, const Vector3& b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

/// Frame of a panel
struct PanelFrame { Vector3 c, a, b; };

/// The six frames; c = a x b for each
AMREX_GPU_HOST_DEVICE inline PanelFrame panelFrame(int p) {
    const Vector3 X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};
    switch (p) {
        case 0: return {X, Y, Z};
        case 1: return {Y, Z, X};
        case 2: return {Z, X, Y};
        case 3: return {{-1, 0, 0}, Z, Y};
        case 4: return {{0, -1, 0}, X, Z};
        default: return {{0, 0, -1}, Y, X};
    }
}

/// Components (along c, a, b) -> Cartesian vector
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Vector3 toCartesian(const PanelFrame& f, const Vector3& v) {
    return {v.x * f.c.x + v.y * f.a.x + v.z * f.b.x, v.x * f.c.y + v.y * f.a.y + v.z * f.b.y, v.x * f.c.z + v.y * f.a.z + v.z * f.b.z};
}

/// Unit direction in the frame of the panel
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Vector3 localDirection(Real xi, Real eta) {
    const Real X = std::tan(xi), Y = std::tan(eta), s = Real(1.0) / std::sqrt(Real(1.0) + X * X + Y * Y);
    return {s, X * s, Y * s};
}

/// Angle between two unit vectors (accurate for small angles)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real angleBetween(const Vector3& u, const Vector3& v) {
    return std::atan2(cross(u, v).norm(), dot(u, v));
}

/// Unit normal of the plane xi = const, towards +xi (frame of the panel); eta analogous
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Vector3 normalXi(Real xi) { return {-std::sin(xi), std::cos(xi), Real(0.0)}; }
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Vector3 normalEta(Real eta) { return {-std::sin(eta), Real(0.0), std::cos(eta)}; }

} // namespace Tulip::Shell
#endif
