#ifndef TULIP_SOLVER_DETAIL_H
#define TULIP_SOLVER_DETAIL_H

#pragma once

/**
 * @file SolverDetail.H
 * @brief Private to the AmrMultifluidSolver*.cpp files: per-cell device helpers shared by the solver modules (electron density and
 *        temperature of a cell, diode boundary, reconstruction and face-flux helpers). Not part of the interface to problems.
 *
 * References:
 *   Harten, Lax & van Leer (1983), SIAM Rev. 25, 35: HLL.  van Leer (1974, 1977, 1979), J. Comput. Phys. 14, 361; 23, 276;
 *     32, 101 and Roe (1986), Annu. Rev. Fluid Mech. 18, 337: reconstruction and limiters.
 *   Meyer, Balsara & Aslam (2014), J. Comput. Phys. 257, 594: RKL2 super time stepping (ambipolar diffusion).
 *   Dedner et al. (2002), J. Comput. Phys. 175, 645; Mignone & Tzeferacos (2010), J. Comput. Phys. 229, 2117: GLM.
 */

#include "src/Numerics/AmrMultifluidSolver.H"
#include "src/Core/HookCheck.H"
#include "src/Core/BuildInfo.H"
#include "src/Physics/Sources/EngineRegistry.H"
#include "src/Core/ParamParser.H"
#include "src/Numerics/Reconstruction.H"
#include "src/Physics/Sources/ElectronBookkeeping.H"
#include "src/Physics/Sources/ElectronThermalExchangeSource.H"
#include "src/Physics/Sources/GravitySource.H"
#include "src/Physics/Sources/MultiFluidCollisionEngine.H"
#include "src/Physics/Sources/MultiFluidReactionEngine.H"
#include "src/Physics/Sources/OpticallyThinCoolingEngine.H"
#include "src/Physics/Sources/PhotoionizationEngine.H"
#include "src/Physics/Sources/ProblemBodyForceSource.H"
#include <AMReX_FillPatchUtil.H>
#include <AMReX_GpuAtomic.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_MultiFabUtil.H>
#include <AMReX_ParReduce.H>
#include <AMReX_ParallelDescriptor.H>
#include <AMReX_ParmParse.H>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>

namespace Tulip {

// =============================================================================
// Electron helpers (device): n_e, ion mixture temperature, electron entropy of a cell
// =============================================================================

/// Electron number density n_e = sum_s (Z_s / m_s) rho_s of a cell (qm[s] = Z_s/m_s for charged species, 0 for neutrals)
template <class ConsArrays>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE static Real
electronDensityAt(const ConsArrays &cons, int num_sp, const amrex::GpuArray<Real, kMaxSpecies> &qm, int i, int j, int k) {
  Real n_e = 0.0;
  for (int s = 0; s < num_sp; ++s) {
    const Real rho = cons[s](i, j, k, D_INDEX);
    if (qm[s] > 0.0 && rho > 0.0) n_e += qm[s] * rho;
  }
  return n_e;
}

/// Conserved state of species array c at (i, j, k) for conservedToPrimitive; with the dual energy (dual_select >= 0, the value of
/// AmrMultifluidSolver::dualSelect) it carries the advanced internal energy, from which the pressure is taken where E - rho u^2 / 2
/// is round-off (thermalEnergy, Floors.H)
template <class A>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE static Tulip::SpeciesConservedState
consAt(const A &c, int i, int j, int k, Real dual_select) {
  Tulip::SpeciesConservedState u{c(i, j, k, Tulip::D_INDEX), c(i, j, k, Tulip::MX_INDEX), c(i, j, k, Tulip::MY_INDEX),
                                 c(i, j, k, Tulip::MZ_INDEX), c(i, j, k, Tulip::ENG_INDEX)};
  if (dual_select >= 0.0) {
    u.eint = c(i, j, k, Tulip::DUAL_INDEX);
    u.dual_select = dual_select;
  }
  return u;
}

/// Number-weighted temperature of the charged species, T_ion = sum_s p_s / sum_s n_s (0 if there are none),
/// and the electron density n_e of the cell
template <class ConsArrays>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE static Real
chargedTemperatureAt(const ConsArrays &cons, const amrex::Array4<const Real> &mag_arr, int num_sp,
                     const amrex::GpuArray<Real, kMaxSpecies> &gamma, const amrex::GpuArray<Real, kMaxSpecies> &qm,
                     const amrex::GpuArray<Real, kMaxSpecies> &mass, int i, int j, int k, Real &n_e,
                     Real dual_select = -1.0) {
  const MagneticState mag{mag_arr(i, j, k, BX_INDEX), mag_arr(i, j, k, BY_INDEX), mag_arr(i, j, k, BZ_INDEX),
                          mag_arr(i, j, k, PSI_INDEX)};
  Real p_sum = 0.0, n_sum = 0.0;
  n_e = 0.0;
  for (int s = 0; s < num_sp; ++s) {
    if (!(qm[s] > 0.0)) continue;
    const SpeciesConservedState u = consAt(cons[s], i, j, k, dual_select);
    if (!(u.rho > 0.0)) continue;
    const IdealGasEOS eos(gamma[s]);
    const SpeciesPrimitiveState pr = MultifluidState::conservedToPrimitive(u, eos);
    p_sum += pr.pressure;
    n_sum += pr.rho / mass[s];
    n_e += qm[s] * pr.rho;
  }
  return (n_sum > 0.0) ? p_sum / n_sum : Real(0.0);
}

/// Diode boundary: if the copied ghost state flows into the domain (normal momentum along `inward`), its normal velocity is set
/// to zero and the corresponding kinetic energy removed (density, tangential velocity and thermal energy keep their zero-gradient
/// values). Split formulation: the species energy is hydrodynamic.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE static void
diodeVelocity(const amrex::Array4<Real> &arr, int i, int j, int k, int idim, int inward) {
  const Real mn = arr(i, j, k, MX_INDEX + idim);
  const Real rho = arr(i, j, k, D_INDEX);
  if (!(mn * inward > 0.0) || !(rho > 0.0)) return;
  // only the normal momentum is removed (with its kinetic energy); the tangential velocity stays zero-gradient. Removing
  // the whole velocity would create a shear of the size of the tangential flow speed between the ghost and the interior
  // cell, which alternates in space and time wherever the normal velocity changes sign (streaks along the boundary).
  arr(i, j, k, ENG_INDEX) -= 0.5 * mn * mn / rho;
  arr(i, j, k, MX_INDEX + idim) = 0.0;
}

// =============================================================================
// Reconstruction and per-cell device helpers
// =============================================================================

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE static void
getPrimAndMag(const amrex::Array4<const Real> &cons_arr,
              const amrex::Array4<const Real> &mag_arr,
              const Tulip::EquationOfState &eos, int i, int j, int k,
              Tulip::SpeciesPrimitiveState &prim, Tulip::MagneticState &mag, Real dual_select = -1.0) {

  const Tulip::SpeciesConservedState cons = consAt(cons_arr, i, j, k, dual_select);

  mag = Tulip::MagneticState{
      mag_arr(i, j, k, Tulip::BX_INDEX), mag_arr(i, j, k, Tulip::BY_INDEX),
      mag_arr(i, j, k, Tulip::BZ_INDEX), mag_arr(i, j, k, Tulip::PSI_INDEX)};
  prim = Tulip::MultifluidState::conservedToPrimitive(cons, eos);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE static Tulip::MagneticState
loadMagneticState(const amrex::Array4<const Real> &a, int i, int j, int k) {
  return Tulip::MagneticState{a(i, j, k, Tulip::BX_INDEX), a(i, j, k, Tulip::BY_INDEX),
                              a(i, j, k, Tulip::BZ_INDEX), a(i, j, k, Tulip::PSI_INDEX)};
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE static Tulip::SpeciesPrimitiveState
loadBulkState(const amrex::Array4<const Real> &a, int i, int j, int k) {
  Tulip::SpeciesPrimitiveState p;
  p.rho = a(i, j, k, 0);
  p.vx = a(i, j, k, 1);
  p.vy = a(i, j, k, 2);
  p.vz = a(i, j, k, 3);
  p.pressure = a(i, j, k, 4);
  return p;
}

/// Piecewise-linear reconstruction of a primitive state to the two faces of cell p_0.
/// Positivity preservation: first-order (PCM) fallback if a face density/pressure becomes non-positive.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE static void
getCellFaceValues(const Tulip::SpeciesPrimitiveState &p_m1,
                  const Tulip::SpeciesPrimitiveState &p_0,
                  const Tulip::SpeciesPrimitiveState &p_p1,
                  Tulip::SpeciesPrimitiveState &face_left,
                  Tulip::SpeciesPrimitiveState &face_right,
                  Tulip::LimiterType limiter = Tulip::LimiterType::VanLeer,
                  int *fallback_counter = nullptr) {

  Real slope_rho =
      Tulip::SlopeLimiter::limit(p_0.rho - p_m1.rho, p_p1.rho - p_0.rho, limiter);
  Real slope_vx =
      Tulip::SlopeLimiter::limit(p_0.vx - p_m1.vx, p_p1.vx - p_0.vx, limiter);
  Real slope_vy =
      Tulip::SlopeLimiter::limit(p_0.vy - p_m1.vy, p_p1.vy - p_0.vy, limiter);
  Real slope_vz =
      Tulip::SlopeLimiter::limit(p_0.vz - p_m1.vz, p_p1.vz - p_0.vz, limiter);
  Real slope_pres = Tulip::SlopeLimiter::limit(p_0.pressure - p_m1.pressure,
                                                p_p1.pressure - p_0.pressure, limiter);

  face_left.rho = p_0.rho - 0.5 * slope_rho;
  face_right.rho = p_0.rho + 0.5 * slope_rho;
  face_left.vx = p_0.vx - 0.5 * slope_vx;
  face_right.vx = p_0.vx + 0.5 * slope_vx;
  face_left.vy = p_0.vy - 0.5 * slope_vy;
  face_right.vy = p_0.vy + 0.5 * slope_vy;
  face_left.vz = p_0.vz - 0.5 * slope_vz;
  face_right.vz = p_0.vz + 0.5 * slope_vz;
  face_left.pressure = p_0.pressure - 0.5 * slope_pres;
  face_right.pressure = p_0.pressure + 0.5 * slope_pres;

  bool fallback = false;
  if (face_left.rho <= 0.0 || face_left.pressure < 0.0) {
    face_left = p_0;
    fallback = true;
  }
  if (face_right.rho <= 0.0 || face_right.pressure < 0.0) {
    face_right = p_0;
    fallback = true;
  }
  if (fallback && fallback_counter) {
    amrex::HostDevice::Atomic::Add(fallback_counter, 1);
  }
}

// =============================================================================
// Boundary slopes (tulip.boundary_slopes): second-order reconstruction next to a reflective or zero-gradient domain boundary
// =============================================================================
// The ghost cells of a reflective wall mirror the boundary cell and those of a zero-gradient boundary copy it, so the limited
// slope of the boundary cell is zero: the cell is first order, and the face between it and the next cell carries a jump of about
// half the difference of the two cells. The HLL solver of each species turns that jump into a mass flux -1/2 c (rho_R - rho_L)
// per fluid, which diffuses the composition next to the boundary at a rate independent of the inter-species friction. With the
// option the boundary cell takes the one-sided slope of the interior (the virtual neighbour 2 p_0 - p_in in place of the ghost)
// at its interior face. At a reflective wall the face on the wall is solved between the boundary-side state and its mirror (the
// normal velocity reversed; the mass flux through the wall is exactly zero by symmetry). At a zero-gradient boundary the face on
// the boundary stays first order (the cell value against the ghost copy): with the extrapolated state and its copy the face has no
// dissipation, and a subsonic inflow through it then feeds itself (measured: the time step fell 100-fold in 5000 steps).
enum BoundarySlopeMode : int { kBoundarySlopeNone = 0, kBoundarySlopeReflect = 1, kBoundarySlopeCopy = 2 };

/// Normal velocity component of a primitive state along direction d
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE static Real &normalVelocity(Tulip::SpeciesPrimitiveState &p, int d) {
  return (d == 0) ? p.vx : ((d == 1) ? p.vy : p.vz);
}

/// The neighbour of a boundary cell p_0 on the side of the boundary: the linear extrapolation 2 p_0 - p_in of the interior (p_in:
/// the neighbour on the interior side); at a reflective wall the normal velocity keeps the mirrored ghost value (an odd function)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE static Tulip::SpeciesPrimitiveState
boundaryVirtualNeighbour(const Tulip::SpeciesPrimitiveState &p_0, const Tulip::SpeciesPrimitiveState &p_in,
                         const Tulip::SpeciesPrimitiveState &ghost, int mode, int d) {
  Tulip::SpeciesPrimitiveState v;
  v.rho = 2.0 * p_0.rho - p_in.rho;
  v.vx = 2.0 * p_0.vx - p_in.vx;
  v.vy = 2.0 * p_0.vy - p_in.vy;
  v.vz = 2.0 * p_0.vz - p_in.vz;
  v.pressure = 2.0 * p_0.pressure - p_in.pressure;
  if (mode == kBoundarySlopeReflect) {
    Tulip::SpeciesPrimitiveState g = ghost;
    normalVelocity(v, d) = normalVelocity(g, d);
  }
  return v;
}

/// The state on the ghost side of a boundary face: the mirror (reflective) or the copy (zero gradient) of the boundary-side state
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE static Tulip::SpeciesPrimitiveState
boundaryGhostFace(const Tulip::SpeciesPrimitiveState &inner, int mode, int d) {
  Tulip::SpeciesPrimitiveState g = inner;
  if (mode == kBoundarySlopeReflect) normalVelocity(g, d) = -normalVelocity(g, d);
  return g;
}

/// Face states (left = right face of cell 1, right = left face of cell 2) of the 4-cell stencil p[0..3] of the face with index
/// `f` along d (cells f-2 .. f+1), with the boundary slopes at the domain faces dlo (low boundary, face index dlo) and dhi + 1
/// (high boundary); mode_lo / mode_hi: BoundarySlopeMode of the two boundaries (kBoundarySlopeNone: the plain PLM)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE static void
boundaryAwareFaceStates(const Tulip::SpeciesPrimitiveState p[4], int f, int dlo, int dhi, int mode_lo, int mode_hi, int d,
                        Tulip::SpeciesPrimitiveState &face_L, Tulip::SpeciesPrimitiveState &face_R,
                        Tulip::LimiterType limiter, int *fallback_counter) {
  Tulip::SpeciesPrimitiveState q[4] = {p[0], p[1], p[2], p[3]};
  Tulip::SpeciesPrimitiveState dummy;
  const bool enough = (dhi - dlo) >= 1;   // at least two cells along d
  if (enough && mode_lo == kBoundarySlopeReflect && f == dlo) {
    // the low boundary face: cell 2 is the boundary cell, cell 1 a ghost
    q[1] = boundaryVirtualNeighbour(p[2], p[3], p[1], mode_lo, d);
    getCellFaceValues(q[1], q[2], q[3], face_R, dummy, limiter, fallback_counter);
    face_L = boundaryGhostFace(face_R, mode_lo, d);
    return;
  }
  if (enough && mode_hi == kBoundarySlopeReflect && f == dhi + 1) {
    // the high boundary face: cell 1 is the boundary cell, cell 2 a ghost
    q[2] = boundaryVirtualNeighbour(p[1], p[0], p[2], mode_hi, d);
    getCellFaceValues(q[0], q[1], q[2], dummy, face_L, limiter, fallback_counter);
    face_R = boundaryGhostFace(face_L, mode_hi, d);
    return;
  }
  if (enough && mode_lo != kBoundarySlopeNone && f == dlo + 1) q[0] = boundaryVirtualNeighbour(p[1], p[2], p[0], mode_lo, d);
  if (enough && mode_hi != kBoundarySlopeNone && f == dhi) q[3] = boundaryVirtualNeighbour(p[2], p[1], p[3], mode_hi, d);
  getCellFaceValues(q[0], q[1], q[2], dummy, face_L, limiter, fallback_counter);
  getCellFaceValues(q[1], q[2], q[3], face_R, dummy, limiter, fallback_counter);
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE static void getMagneticFaceValues(
    const Tulip::MagneticState &m_m1, const Tulip::MagneticState &m_0,
    const Tulip::MagneticState &m_p1, Tulip::MagneticState &face_left,
    Tulip::MagneticState &face_right,
    Tulip::LimiterType limiter = Tulip::LimiterType::VanLeer) {

  Real slope_Bx =
      Tulip::SlopeLimiter::limit(m_0.Bx - m_m1.Bx, m_p1.Bx - m_0.Bx, limiter);
  Real slope_By =
      Tulip::SlopeLimiter::limit(m_0.By - m_m1.By, m_p1.By - m_0.By, limiter);
  Real slope_Bz =
      Tulip::SlopeLimiter::limit(m_0.Bz - m_m1.Bz, m_p1.Bz - m_0.Bz, limiter);
  Real slope_psi =
      Tulip::SlopeLimiter::limit(m_0.psi - m_m1.psi, m_p1.psi - m_0.psi, limiter);

  face_left.Bx = m_0.Bx - 0.5 * slope_Bx;
  face_right.Bx = m_0.Bx + 0.5 * slope_Bx;
  face_left.By = m_0.By - 0.5 * slope_By;
  face_right.By = m_0.By + 0.5 * slope_By;
  face_left.Bz = m_0.Bz - 0.5 * slope_Bz;
  face_right.Bz = m_0.Bz + 0.5 * slope_Bz;
  face_left.psi = m_0.psi - 0.5 * slope_psi;
  face_right.psi = m_0.psi + 0.5 * slope_psi;
}

using SpeciesConsArrays = amrex::GpuArray<amrex::Array4<const Real>, kMaxSpecies>;
using SpeciesRhsArrays = amrex::GpuArray<amrex::Array4<Real>, kMaxSpecies>;
using FaceFluxArrays = amrex::GpuArray<amrex::Array4<const Real>, 3>;

/// Open-inflow boundary: true if the plasma of the (already filled) species ghost cell (i,j,k) flows into the domain across a face
/// normal to idim, i.e. if its ions carry a net electron number flux inward, sum_s (Z_s / m_s) (rho u_n)_s * inward > 0
/// (inward = +1 at a low face, -1 at a high face; qm[s] = Z_s / m_s, 0 for neutrals). The electrons and the frozen-in field move
/// with this flux, so it decides whether they are prescribed (inflow) or continued from the interior (outflow).
template <class ConsArrays>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE static bool
plasmaFlowsIn(const ConsArrays &cons, int num_sp, const amrex::GpuArray<Real, kMaxSpecies> &qm, int i, int j, int k, int idim,
              int inward) {
  Real flux = 0.0;
  for (int s = 0; s < num_sp; ++s) {
    if (qm[s] > 0.0 && cons[s](i, j, k, D_INDEX) > 0.0) flux += qm[s] * cons[s](i, j, k, MX_INDEX + idim);
  }
  return flux * inward > 0.0;
}

/// Divergence of the face flux stored in component `comp`: sum_d (F_d(i+e_d) - F_d(i)) / dx_d
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE static Real
fluxDivergence(const FaceFluxArrays &F, int comp, int i, int j, int k,
               const amrex::GpuArray<Real, AMREX_SPACEDIM> &dx) {
  Real div = (F[0](i + 1, j, k, comp) - F[0](i, j, k, comp)) / dx[0];
#if (AMREX_SPACEDIM >= 2)
  div += (F[1](i, j + 1, k, comp) - F[1](i, j, k, comp)) / dx[1];
#endif
#if (AMREX_SPACEDIM == 3)
  div += (F[2](i, j, k + 1, comp) - F[2](i, j, k, comp)) / dx[2];
#endif
  return div;
}

/// The same with the geometry of the level: on the spherical shell the stored fluxes contain the area of their face
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE static Real
fluxDivergence(const FaceFluxArrays &F, int comp, int i, int j, int k, const CellMetric &mt) {
#if (AMREX_SPACEDIM == 3)
  if (mt.on) {
    return ((F[0](i + 1, j, k, comp) - F[0](i, j, k, comp)) + (F[1](i, j + 1, k, comp) - F[1](i, j, k, comp)) +
            (F[2](i, j, k + 1, comp) - F[2](i, j, k, comp))) * mt.invVolume(i, j, k);
  }
#endif
  return fluxDivergence(F, comp, i, j, k, mt.dx);
}

/// Boundary slopes (above) at the radial boundaries of the shell, radial faces only: the ghost cell next to a boundary cell is
/// replaced by the linear extrapolation of the interior; at a reflective wall its radial velocity stays that of the ghost cell
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE static void
shellBoundaryStencil(Tulip::SpeciesPrimitiveState p[4], const FaceGeometry &fg, int i, const ShellRadialEdges &e) {
  auto extrapolate = [&](Tulip::SpeciesPrimitiveState &g, const Tulip::SpeciesPrimitiveState &q0, const Tulip::SpeciesPrimitiveState &qi,
                         Real w, bool wall) {
    Tulip::SpeciesPrimitiveState v;
    v.rho = q0.rho - w * (qi.rho - q0.rho);
    v.vx = q0.vx - w * (qi.vx - q0.vx);
    v.vy = q0.vy - w * (qi.vy - q0.vy);
    v.vz = q0.vz - w * (qi.vz - q0.vz);
    v.pressure = q0.pressure - w * (qi.pressure - q0.pressure);
    if (q0.rho > 0.0 && qi.rho > 0.0 && q0.pressure > 0.0 && qi.pressure > 0.0) {
      // stratified gas: ln(p) and p / rho are extrapolated (rho and p change by a large factor within a scale height); p / rho by a
      // factor 2 at most
      const Real t0 = q0.pressure / q0.rho, t = t0 - w * (qi.pressure / qi.rho - t0);
      v.pressure = q0.pressure * std::exp(-w * std::log(qi.pressure / q0.pressure));
      v.rho = v.pressure / amrex::max(Real(0.5) * t0, amrex::min(Real(2.0) * t0, t));
    }
    if (wall) {
      const Real d = (g.vx - v.vx) * fg.n.x + (g.vy - v.vy) * fg.n.y + (g.vz - v.vz) * fg.n.z;
      v.vx += d * fg.n.x; v.vy += d * fg.n.y; v.vz += d * fg.n.z;
    }
    g = v;
  };
  if (e.slope[0]) {
    if (i == 0 && e.wall[0]) extrapolate(p[1], p[2], p[3], fg.hm[1] / fg.hp[1], true);
    if (i == 1) extrapolate(p[0], p[1], p[2], fg.hm[0] / fg.hp[0], e.wall[0]);
  }
  if (e.slope[1]) {
    if (i == e.nr && e.wall[1]) extrapolate(p[2], p[1], p[0], fg.hp[0] / fg.hm[0], true);
    if (i == e.nr - 1) extrapolate(p[3], p[2], p[1], fg.hp[1] / fg.hm[1], e.wall[1]);
  }
}
/// Reflective radial wall: the state behind the wall is the mirror of the one in front (components in the frame of the face)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE static void
shellWallStates(Tulip::SpeciesPrimitiveState &L, Tulip::SpeciesPrimitiveState &R, int i, const ShellRadialEdges &e) {
  if (e.wall[0] && i == 0) { L = R; L.vx = -R.vx; }
  if (e.wall[1] && i == e.nr) { R = L; R.vx = -L.vx; }
}
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE static void
shellWallStates(Tulip::MagneticState &L, Tulip::MagneticState &R, int i, const ShellRadialEdges &e) {
  if (e.wall[0] && i == 0) { L = R; L.Bx = -R.Bx; }
  if (e.wall[1] && i == e.nr) { R = L; R.Bx = -L.Bx; }
}

/// Bulk plasma state of a cell: (rho_b, u_+x, u_+y, u_+z, p_b, gamma_b) with
/// rho_b = sum_s rho_s, p_b = sum_s p_s over the charged species,
/// u_+ = sum_s (q/m)_s rho_s u_s / sum_s (q/m)_s rho_s (charge-weighted velocity),
/// gamma_b = sum_s gamma_s p_s / p_b.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE static void
computeBulkState(const SpeciesConsArrays &cons,
                 const amrex::Array4<const Real> &mag_arr, int i, int j, int k,
                 int num_sp, const amrex::GpuArray<Real, kMaxSpecies> &gamma,
                 const amrex::GpuArray<Real, kMaxSpecies> &qm,
                 const amrex::GpuArray<int, kMaxSpecies> &charged,
                 Real out[6], Real dual_select = -1.0) {
  const Tulip::MagneticState mag = loadMagneticState(mag_arr, i, j, k);
  Real rho_b = 0.0, p_b = 0.0, gp = 0.0, w_tot = 0.0;
  Real mom[3] = {0.0, 0.0, 0.0};
  Real gamma_first = 5.0 / 3.0;
  bool first = true;
  for (int s = 0; s < num_sp; ++s) {
    if (!charged[s]) continue;
    if (first) {
      gamma_first = gamma[s];
      first = false;
    }
    const Tulip::SpeciesConservedState u = consAt(cons[s], i, j, k, dual_select);
    Tulip::IdealGasEOS eos(gamma[s]);
    Tulip::SpeciesPrimitiveState pr = Tulip::MultifluidState::conservedToPrimitive(u, eos);
    if (pr.rho <= 0.0) continue;
    const Real w = qm[s] * pr.rho;
    rho_b += pr.rho;
    p_b += pr.pressure;
    gp += gamma[s] * pr.pressure;
    w_tot += w;
    mom[0] += w * pr.vx;
    mom[1] += w * pr.vy;
    mom[2] += w * pr.vz;
  }
  out[0] = rho_b;
  const Real inv = (w_tot > 0.0) ? (1.0 / w_tot) : 0.0;
  out[1] = mom[0] * inv;
  out[2] = mom[1] * inv;
  out[3] = mom[2] * inv;
  out[4] = p_b;
  out[5] = (p_b > 0.0) ? (gp / p_b) : gamma_first;
}

// =============================================================================
// Lorentz split and ambipolar super time stepping: ion-neutral state of a cell
// =============================================================================

/// Ion-neutral state of one cell: densities, the mass-weighted velocity u_m = sum_s rho_s u_s / rho of all species, the
/// charge-weighted ion velocity u_+, sum_s gamma_s p_s of all species and of the ions, and the drag coefficient
/// K = sum_(ion s, neutral n) nu_sn rho_s rho_n / (rho_s + rho_n) of MultiFluidCollisionEngine (R = K (u_n - u_s) summed over the
/// pairs; nu_sn from ProblemCollisionRate at the relative speed of the engine, v_rel^2 = |u_n - u_s|^2 + (8 / pi)(T_s / m_s +
/// T_n / m_n)). Momentum exchange by reactions (charge exchange) is not included: K is a lower bound of the coupling.
struct IonNeutralCell {
  Real rho{0.0}, rho_i{0.0}, rho_n{0.0};
  Real u_m[3]{0.0, 0.0, 0.0};
  Real u_plus[3]{0.0, 0.0, 0.0};
  Real gp_all{0.0}, gp_i{0.0};
  Real K{0.0};
  /// Relaxation rate of the ion-neutral drift, nu_d = K (1 / rho_i + 1 / rho_n) (0 without ions or neutrals)
  AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real nuDrift() const {
    return (rho_i > 0.0 && rho_n > 0.0) ? K * (1.0 / rho_i + 1.0 / rho_n) : Real(0.0);
  }
};

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE IonNeutralCell
ionNeutralCell(const SpeciesConsArrays &cons, int i, int j, int k, const IonNeutralConsts &c, const ProblemParams &prm,
               Real dual_select = -1.0) {
  IonNeutralCell out;
  Real rho[kMaxSpecies], p[kMaxSpecies], u[kMaxSpecies][3];
  Real qsum = 0.0;
  for (int s = 0; s < c.num_sp; ++s) {
    rho[s] = 0.0;
    const Tulip::SpeciesConservedState q = consAt(cons[s], i, j, k, dual_select);
    if (!(q.rho > 0.0)) continue;
    const Tulip::SpeciesPrimitiveState pr = Tulip::MultifluidState::conservedToPrimitive(q, Tulip::IdealGasEOS(c.gam[s]));
    rho[s] = pr.rho;
    p[s] = pr.pressure;
    u[s][0] = pr.vx; u[s][1] = pr.vy; u[s][2] = pr.vz;
    out.rho += pr.rho;
    out.gp_all += c.gam[s] * pr.pressure;
    for (int d = 0; d < 3; ++d) out.u_m[d] += pr.rho * u[s][d];
    if (c.chg[s]) {
      out.rho_i += pr.rho;
      out.gp_i += c.gam[s] * pr.pressure;
      const Real w = c.qm[s] * pr.rho;
      qsum += w;
      for (int d = 0; d < 3; ++d) out.u_plus[d] += w * u[s][d];
    } else {
      out.rho_n += pr.rho;
    }
  }
  if (out.rho > 0.0) for (int d = 0; d < 3; ++d) out.u_m[d] /= out.rho;
  if (qsum > 0.0) for (int d = 0; d < 3; ++d) out.u_plus[d] /= qsum;
  if (!c.collisions || !(out.rho_i > 0.0) || !(out.rho_n > 0.0)) return out;
  for (int s1 = 0; s1 < c.num_sp; ++s1) {
    if (!(rho[s1] > 0.0)) continue;
    for (int s2 = s1 + 1; s2 < c.num_sp; ++s2) {
      if (!(rho[s2] > 0.0) || (c.chg[s1] == c.chg[s2])) continue;   // ion-neutral pairs only
      const Real du[3] = {u[s2][0] - u[s1][0], u[s2][1] - u[s1][1], u[s2][2] - u[s1][2]};
      const Real T1 = p[s1] * c.mass[s1] / (c.tp[s1] * rho[s1]), T2 = p[s2] * c.mass[s2] / (c.tp[s2] * rho[s2]);
      const Real v_rel = std::sqrt(du[0] * du[0] + du[1] * du[1] + du[2] * du[2] +
                                   (8.0 / M_PI) * (T1 / c.mass[s1] + T2 / c.mass[s2]));
      const Real nu = Tulip::ProblemCollisionRate(s1, s2, rho[s1], rho[s2], Tulip::Vector3{u[s1][0], u[s1][1], u[s1][2]},
                                                  Tulip::Vector3{u[s2][0], u[s2][1], u[s2][2]}, T1, T2, v_rel, prm);
      if (nu > 0.0) out.K += nu * rho[s1] * rho[s2] / (rho[s1] + rho[s2]);
    }
  }
  return out;
}

/// Momentum-exchange rate of every species with all the others, nu_s = sum_t nu_st rho_t / (rho_s + rho_t) (the friction of
/// MultiFluidCollisionEngine, R_s = sum_t nu_st mu_st (u_t - u_s), per unit mass of s; nu_st from ProblemCollisionRate at the relative
/// speed of the engine). Momentum exchange by reactions is not included: a lower bound of the coupling. 0 without collisions.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
speciesCouplingRates(const SpeciesConsArrays &cons, int i, int j, int k, const IonNeutralConsts &c, const ProblemParams &prm,
                     Real *nu, Real dual_select = -1.0) {
  Real rho[kMaxSpecies], T[kMaxSpecies], u[kMaxSpecies][3];
  for (int s = 0; s < c.num_sp; ++s) {
    nu[s] = 0.0;
    rho[s] = 0.0;
    const Tulip::SpeciesConservedState q = consAt(cons[s], i, j, k, dual_select);
    if (!(q.rho > 0.0)) continue;
    const Tulip::SpeciesPrimitiveState pr = Tulip::MultifluidState::conservedToPrimitive(q, Tulip::IdealGasEOS(c.gam[s]));
    rho[s] = pr.rho;
    T[s] = pr.pressure * c.mass[s] / (c.tp[s] * pr.rho);
    u[s][0] = pr.vx; u[s][1] = pr.vy; u[s][2] = pr.vz;
  }
  if (!c.collisions) return;
  for (int s1 = 0; s1 < c.num_sp; ++s1) {
    if (!(rho[s1] > 0.0)) continue;
    for (int s2 = s1 + 1; s2 < c.num_sp; ++s2) {
      if (!(rho[s2] > 0.0)) continue;
      const Real du[3] = {u[s2][0] - u[s1][0], u[s2][1] - u[s1][1], u[s2][2] - u[s1][2]};
      const Real v_rel = std::sqrt(du[0] * du[0] + du[1] * du[1] + du[2] * du[2] +
                                   (8.0 / M_PI) * (T[s1] / c.mass[s1] + T[s2] / c.mass[s2]));
      const Real n12 = Tulip::ProblemCollisionRate(s1, s2, rho[s1], rho[s2], Tulip::Vector3{u[s1][0], u[s1][1], u[s1][2]},
                                                   Tulip::Vector3{u[s2][0], u[s2][1], u[s2][2]}, T[s1], T[s2], v_rel, prm);
      if (!(n12 > 0.0)) continue;
      const Real inv = 1.0 / (rho[s1] + rho[s2]);
      nu[s1] += n12 * rho[s2] * inv;
      nu[s2] += n12 * rho[s1] * inv;
    }
  }
}

/// Fraction chi = (x / (1 + x))^2, x = nu_d dt, of the ion-neutral drift that the ambipolar super time stepping carries; the rest,
/// 1 - chi = (1 + 2 x) / (1 + x)^2, stays in the induction velocity of the hydrodynamic step. chi -> 1 where the drift relaxes to its
/// terminal value w_A within a step (x >> 1). Where it does not (x << 1) the actual drift is far below w_A ~ 1 / nu_d, and the super
/// time step carries chi w_A ~ nu_d dt^2 F / rho_i -> 0 (a first-order weight x / (1 + x) would leave dt F / rho_i, a numerical
/// viscosity dt v_A,i^2 of the decoupled ions). 1 - chi decreases monotonically with dt (time-step rule of lorentzSplitSpeeds).
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real ambipolarStsFraction(Real nu_d, Real dt) {
  const Real x = nu_d * dt;
  if (!(x > 0.0)) return 0.0;
  const Real q = x / (1.0 + x);
  return q * q;
}

} // namespace Tulip

#endif // TULIP_SOLVER_DETAIL_H
