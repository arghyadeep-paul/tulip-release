#ifndef TULIP_GYRO_COUPLING_H
#define TULIP_GYRO_COUPLING_H

#pragma once

/**
 * @file GyroCoupling.H
 * @brief Implicit gyro coupling of the ion species (split multi-fluid formulation).
 *
 * The exact momentum equation of ion species s with a massless electron fluid is
 *   rho_s du_s/dt = ... + f_s (J x B - grad p_e) + n_s q_s (u_s - u_+) x B,
 * with f_s = Z_s n_s / n_e and u_+ the charge-weighted ion velocity. The last term makes the
 * ion species gyrate relative to the plasma flow and keeps them locked together across B
 * (it vanishes for a single ion species). Its stiffness, Omega dt >> 1, is handled here
 * with an unconditionally stable backward-Euler step in closed form.
 *
 * References:
 *   Glocer, Toth, Ma, et al. (2009), J. Geophys. Res. 114, A12203; Toth, van der Holst, Sokolov, et al. (2012), J. Comput. Phys. 231, 870:
 *     the ion-ion coupling term n_s q_s (u_s - u_+) x B of multi-ion MHD.
 *   Hairer & Wanner (1996), Solving Ordinary Differential Equations II, 2nd ed., Springer: backward Euler for stiff systems.
 */

#include "src/Core/Types.H"
#include <cmath>

namespace Tulip {

/// Backward-Euler solution over `dt` of du_s/dt = kappa (q/m)_s (u_s - u_+) x B for the n charged
/// species of one cell, with u_+ = sum_s a_s u_s, a_s = (q/m)_s rho_s / sum_j (q/m)_j rho_j.
/// The motion along B is untouched. In the plane perpendicular to B (basis e1, e2 = b x e1)
/// u -> z = u.e1 + i u.e2 and the system is  z_s' = z_s - i tau_s (z_s' - Z'),
/// tau_s = kappa dt (q/m)_s |B|, whose closed-form solution is
///   Z' = [sum_s a_s z_s / (1 + i tau_s)] / [sum_s a_s / (1 + i tau_s)],
///   z_s' = (z_s + i tau_s Z') / (1 + i tau_s).
/// If `kappa_inf` (ion inertial length -> 0) every perpendicular velocity relaxes to the
/// mass-weighted mean (the limit tau -> infinity).
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE void
gyroBackwardEuler(int n, const Real *rho, const Real *qm, const Real (*u)[3],
                  const Real B[3], Real kappa_dt, bool kappa_inf, Real (*unew)[3]) {
  const Real Bmag = std::sqrt(B[0] * B[0] + B[1] * B[1] + B[2] * B[2]);
  for (int s = 0; s < n; ++s) {
    for (int c = 0; c < 3; ++c) unew[s][c] = u[s][c];
  }
  if (!(Bmag > 0.0) || n < 2) return;

  const Real bh[3] = {B[0] / Bmag, B[1] / Bmag, B[2] / Bmag};
  // reference axis least aligned with b
  int ax = 0;
  if (std::abs(bh[1]) < std::abs(bh[ax])) ax = 1;
  if (std::abs(bh[2]) < std::abs(bh[ax])) ax = 2;
  Real ref[3] = {0.0, 0.0, 0.0};
  ref[ax] = 1.0;
  Real e1[3] = {bh[1] * ref[2] - bh[2] * ref[1], bh[2] * ref[0] - bh[0] * ref[2],
                bh[0] * ref[1] - bh[1] * ref[0]};
  const Real e1n = std::sqrt(e1[0] * e1[0] + e1[1] * e1[1] + e1[2] * e1[2]);
  for (int c = 0; c < 3; ++c) e1[c] /= e1n;
  const Real e2[3] = {bh[1] * e1[2] - bh[2] * e1[1], bh[2] * e1[0] - bh[0] * e1[2],
                      bh[0] * e1[1] - bh[1] * e1[0]};

  Real zr[kMaxSpecies], zi[kMaxSpecies], upar[kMaxSpecies];
  Real qrho_sum = 0.0, rho_sum = 0.0;
  for (int s = 0; s < n; ++s) {
    zr[s] = u[s][0] * e1[0] + u[s][1] * e1[1] + u[s][2] * e1[2];
    zi[s] = u[s][0] * e2[0] + u[s][1] * e2[1] + u[s][2] * e2[2];
    upar[s] = u[s][0] * bh[0] + u[s][1] * bh[1] + u[s][2] * bh[2];
    qrho_sum += qm[s] * rho[s];
    rho_sum += rho[s];
  }

  Real znr[kMaxSpecies], zni[kMaxSpecies];
  if (kappa_inf) {
    Real Zr = 0.0, Zi = 0.0;
    for (int s = 0; s < n; ++s) { Zr += rho[s] * zr[s]; Zi += rho[s] * zi[s]; }
    Zr /= rho_sum; Zi /= rho_sum;
    for (int s = 0; s < n; ++s) { znr[s] = Zr; zni[s] = Zi; }
  } else {
    Real Nr = 0.0, Ni = 0.0, Dr = 0.0, Di = 0.0;
    for (int s = 0; s < n; ++s) {
      const Real a = qm[s] * rho[s] / qrho_sum;
      const Real tau = kappa_dt * qm[s] * Bmag;
      const Real inv = 1.0 / (1.0 + tau * tau);
      const Real pr = a * inv;          // Re[a / (1 + i tau)]
      const Real pi = -a * tau * inv;   // Im[a / (1 + i tau)]
      Nr += pr * zr[s] - pi * zi[s];
      Ni += pr * zi[s] + pi * zr[s];
      Dr += pr;
      Di += pi;
    }
    const Real den = Dr * Dr + Di * Di;
    const Real Zr = (Nr * Dr + Ni * Di) / den;
    const Real Zi = (Ni * Dr - Nr * Di) / den;
    for (int s = 0; s < n; ++s) {
      const Real tau = kappa_dt * qm[s] * Bmag;
      const Real inv = 1.0 / (1.0 + tau * tau);
      const Real wr = zr[s] - tau * Zi;  // z + i tau Z
      const Real wi = zi[s] + tau * Zr;
      znr[s] = (wr + tau * wi) * inv;    // times (1 - i tau) / (1 + tau^2)
      zni[s] = (wi - tau * wr) * inv;
    }
  }

  for (int s = 0; s < n; ++s) {
    for (int c = 0; c < 3; ++c) {
      unew[s][c] = upar[s] * bh[c] + znr[s] * e1[c] + zni[s] * e2[c];
    }
  }
}


} // namespace Tulip

#endif // TULIP_GYRO_COUPLING_H
