#ifndef TULIP_CHEMISTRY_LAWS_H
#define TULIP_CHEMISTRY_LAWS_H
#pragma once
/**
 * @file ChemistryLaws.H
 * @brief The rate laws of the TULIP chemistry file (user guide, chapter "The TULIP Chemistry File"): rate coefficients of reactions,
 *        cooling terms and electron collisions as functions of a temperature, and the momentum-transfer frequencies of the heavy
 *        fluids. Every law is evaluated in physical (CGS) units, the temperature in kelvin; ChemistryModel converts to code units.
 *
 * The laws are plain structs of numbers (and an amrex::ParserExecutor for PARSER), so that they can be copied to a GPU and
 * evaluated there. Adding a law: an enum value, its number of parameters in the reader (ChemistryFile.cpp, kLawTable), its
 * formula below, a row of the table of laws in the user guide, and a unit test (tests/test_chemistry_file.cpp).
 */
#include "src/Core/Types.H"
#include "src/Core/Units.H"
#include <AMReX_Parser.H>
#include <cmath>

namespace Tulip {
namespace Chem {

/// Physical constants of the laws (CGS; src/Core/Units.H, CODATA 2018)
struct Const {
    static constexpr Real pi = 3.14159265358979323846;
    static constexpr Real k_B = PhysicalConstants::k_B_cgs;                  ///< [erg/K]
    static constexpr Real eV = PhysicalConstants::eV_to_erg;                 ///< [erg]
    static constexpr Real k_B_eV = PhysicalConstants::k_B_cgs / PhysicalConstants::eV_to_erg;   ///< [eV/K]
    static constexpr Real m_u = PhysicalConstants::m_u_cgs;                  ///< [g]
    static constexpr Real m_p = PhysicalConstants::m_p_cgs;                  ///< [g]
    static constexpr Real m_e = PhysicalConstants::m_e_cgs;                  ///< [g]
    static constexpr Real q_e = PhysicalConstants::q_e_cgs;                  ///< [esu]
    static constexpr Real atm = 1.01325e6;                                   ///< standard atmosphere [dyn cm^-2]
};

// =============================================================================
// Rate laws k(T): reactions, cooling terms, electron collisions
// =============================================================================
enum class Law : int { None = 0, Const, Power, Kooij, HuiGnedin, Excitation, Dielectronic, KooijCen, Parser, OnSpot,
                       RrBadnell, DrBadnell, Voronov, KingdonFerland };

constexpr int kLawMaxParams = 18;  ///< DR_BADNELL: up to 9 pairs (c_i, E_i); EXCITATION: 9; KINGDON_FERLAND: 7
constexpr int kDrBadnellMaxTerms = kLawMaxParams / 2;
constexpr int kLawMaxTimes = 2;    ///< factors (times = ...) of one block

struct RateLaw {
    int id{0};
    Real p[kLawMaxParams]{};
    amrex::ParserExecutor<1> ex{};   ///< PARSER: the expression in T
};

/// A rate law and up to kLawMaxTimes factors (times = ...), with an optional clamp of the temperature
struct RateLawChain {
    RateLaw law[1 + kLawMaxTimes]{};
    int n{0};                        ///< number of laws used (>= 1)
    Real T_min{0.0}, T_max{0.0};     ///< clamp of T when T_max > T_min (clamp_T = Tmin Tmax)
};

/// x^b with the exact cheap forms of the exponents that rate laws use most (0, 1, +-1/2)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real powLaw(Real x, Real b) {
    if (b == 0.0) return 1.0;
    if (b == 1.0) return x;
    if (b == 0.5) return std::sqrt(x);
    if (b == -0.5) return 1.0 / std::sqrt(x);
    return std::pow(x, b);
}

/// Value of one law at the temperature T [K] (ONSPOT is not a function of T: it is resolved by ChemistryModel)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real evalLaw(const RateLaw& L, Real T) {
    const Real* p = L.p;
    switch (static_cast<Law>(L.id)) {
    case Law::Const:
        return p[0];
    case Law::Power:                                       // a (T/T0)^b
        return p[0] * powLaw(T / p[2], p[1]);
    case Law::Kooij:                                       // a (T/T0)^b exp(-c/T)
        return p[0] * powLaw(T / p[3], p[1]) * std::exp(-p[2] / T);
    case Law::KooijCen:                                    // KOOIJ / (1 + (T / 1e5 K)^1/2)
        return p[0] * powLaw(T / p[3], p[1]) * std::exp(-p[2] / T) / (1.0 + std::sqrt(T / 1.0e5));
    case Law::HuiGnedin: {                                 // a lam^b (1 + (lam/c)^d)^-e, lam = L/T
        const Real lam = p[5] / T;
        return p[0] * std::pow(lam, p[1]) / std::pow(1.0 + std::pow(lam / p[2], p[3]), p[4]);
    }
    case Law::Excitation: {                                // a (E_ref/kT)^1/2 exp(-dE/kT) Upsilon(T) / g
        const Real kT = Const::k_B_eV * T;
        const Real ups = (p[4] == 1.0) ? p[5] * std::exp(p[6] * T) + p[7] * std::exp(p[8] * T) : p[5];
        return p[0] * std::sqrt(p[1] / kT) * std::exp(-p[2] / kT) * ups / p[3];
    }
    case Law::Dielectronic:                                // a T^b exp(-c/T) (1 + d exp(-e/T))
        return p[0] * powLaw(T, p[1]) * std::exp(-p[2] / T) * (1.0 + p[3] * std::exp(-p[4] / T));
    case Law::RrBadnell: {                                 // A / [s0 (1+s0)^(1-B') (1+s1)^(1+B')], s = (T/T_i)^1/2, B' = B + C e^(-T2/T)
        const Real s0 = std::sqrt(T / p[2]), s1 = std::sqrt(T / p[3]);
        const Real B = p[1] + p[4] * std::exp(-p[5] / T);
        return p[0] / (s0 * std::pow(1.0 + s0, 1.0 - B) * std::pow(1.0 + s1, 1.0 + B));
    }
    case Law::DrBadnell: {                                 // T^-3/2 sum_i c_i e^(-E_i/T); unused pairs have c_i = 0
        Real sum = 0.0;
        for (int i = 0; i < kDrBadnellMaxTerms; ++i) {
            if (p[2 * i] != 0.0) sum += p[2 * i] * std::exp(-p[2 * i + 1] / T);
        }
        return sum / (T * std::sqrt(T));
    }
    case Law::Voronov: {                                   // A (1 + P U^1/2) U^K e^-U / (X + U), U = dE / kT
        const Real U = p[0] / (Const::k_B_eV * T);
        if (U > 700.0) return 0.0;                         // e^-U below the smallest double
        return p[2] * (1.0 + p[1] * std::sqrt(U)) * std::pow(U, p[4]) * std::exp(-U) / (p[3] + U);
    }
    case Law::KingdonFerland: {                            // a 1e-9 t^b (1 + c e^(d t)) e^(-e 1e4/T), t = clamp(T, T1, T2) / 1e4
        const Real Tc = (T < p[4]) ? p[4] : ((T > p[5]) ? p[5] : T);
        const Real t = Tc * 1.0e-4;
        return p[0] * 1.0e-9 * powLaw(t, p[1]) * (1.0 + p[2] * std::exp(p[3] * t)) * std::exp(-p[6] * 1.0e4 / T);
    }
    case Law::Parser:
        return L.ex(T);
    default:
        return 0.0;
    }
}

/// Value of a chain: the law times its factors, at the (clamped) temperature T [K]
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real evalChain(const RateLawChain& c, Real T) {
    if (c.T_max > c.T_min) T = (T < c.T_min) ? c.T_min : ((T > c.T_max) ? c.T_max : T);
    Real k = 1.0;
    for (int i = 0; i < c.n; ++i) k *= evalLaw(c.law[i], T);
    return k;
}

// =============================================================================
// Momentum-transfer frequencies of the heavy fluids (COLLISIONS block)
// =============================================================================
enum class CollLaw : int { None = 0, Coulomb, Langevin, Resonant, Diffusion, HardSphere, Parser };

constexpr int kCollMaxParams = 10;   ///< DIFFUSION: pD kind, A, s, phi0, S, S', scale, t_max, pD(t_max), slope at t_max

struct CollisionLaw {
    int id{0};
    Real p[kCollMaxParams]{};
    amrex::ParserExecutor<4> ex{};   ///< PARSER: the expression in n1, n2, T1, T2
};

/// Coulomb logarithm: the convergent form 1/2 ln(1 + Lambda^2) of a classical ln Lambda (Gericke, Murillo & Schlanges 2002)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real lnLambdaConvergent(Real lnL) {
    return (lnL > 20.0) ? lnL : 0.5 * std::log1p(std::exp(2.0 * lnL));
}

/// Mixed ion-ion Coulomb logarithm of the NRL Plasma Formulary (2019, p. 34), convergent form. Masses in units of m_p, T in K.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real lnLambdaIonIon(Real Z1, Real Z2, Real mu1, Real mu2, Real n1, Real n2, Real T1, Real T2) {
    const Real t1 = Const::k_B_eV * T1, t2 = Const::k_B_eV * T2;
    const Real arg = Z1 * Z2 * (mu1 + mu2) / (mu1 * t2 + mu2 * t1) * std::sqrt(n1 * Z1 * Z1 / t1 + n2 * Z2 * Z2 / t2);
    return lnLambdaConvergent(23.0 - std::log(arg));
}

/// Coulomb momentum-transfer frequency of species 1 on species 2 for Maxwellians at T1, T2 (Burgers 1969; Schunk & Nagy 2009):
///   nu_12 = (16 sqrt(pi)/3) n_2 m_2/(m_1+m_2) (2 k_B T_12/mu)^(-3/2) (Z_1 Z_2 e^2/mu)^2 lnL,  T_12 = (m_1 T_2 + m_2 T_1)/(m_1+m_2)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real nuCoulomb(Real m1, Real Z1, Real T1, Real m2, Real Z2, Real n2, Real T2, Real lnL) {
    if (!(lnL > 0.0) || !(n2 > 0.0)) return 0.0;
    const Real mu = m1 * m2 / (m1 + m2);
    const Real T12 = (m1 * T2 + m2 * T1) / (m1 + m2);
    if (!(T12 > 0.0)) return 0.0;
    const Real g = Z1 * Z2 * Const::q_e * Const::q_e / mu;
    return 16.0 * std::sqrt(Const::pi) / 3.0 * n2 * m2 / (m1 + m2) * std::pow(2.0 * Const::k_B * T12 / mu, -1.5) * g * g * lnL;
}

/// p D_12 [atm cm^2 s^-1] of a DIFFUSION law below its t_max: PD_POWER A T^s, or PD_MM A T^s / ln(phi0/T)^2 exp(-S/T - S'/T^2)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real pDBelow(const Real* p, Real T) {
    if (p[0] == 0.0) return p[1] * std::pow(T, p[2]);
    const Real L = std::log(p[3] / T);
    return p[1] * std::pow(T, p[2]) / (L * L) * std::exp(-p[4] / T - p[5] / (T * T));
}

/// p D_12 with scale and the continuation above t_max (power law with the logarithmic slope at t_max, precomputed in p[8], p[9])
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real pD(const Real* p, Real T) {
    const Real v = (p[7] > 0.0 && T > p[7]) ? p[8] * std::pow(T / p[7], p[9]) : pDBelow(p, T);
    return p[6] * v;
}

/// Data of the species that the collision laws need (CGS)
struct CollisionSpecies {
    Real m{0.0};       ///< mass [g]
    Real m_u{0.0};     ///< mass [u]
    Real Z{0.0};       ///< charge state
    Real alpha{0.0};   ///< polarizability [cm^3]
};

/// nu_12 [s^-1] of species 1 on species 2 for one law. n [cm^-3], T [K], v_rel [cm/s]. Laws defined for an ion-neutral pair
/// (LANGEVIN, RESONANT) give the frequency of the ion on the neutral; the caller converts (ChemistryModel::collisionFrequency).
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real evalCollision(const CollisionLaw& L, const CollisionSpecies& a, const CollisionSpecies& b,
                                                             Real n1, Real n2, Real T1, Real T2, Real v_rel) {
    const Real* p = L.p;
    switch (static_cast<CollLaw>(L.id)) {
    case CollLaw::Coulomb: {
        const Real lnL = lnLambdaIonIon(a.Z, b.Z, a.m / Const::m_p, b.m / Const::m_p, n1, n2, T1, T2);
        return nuCoulomb(a.m, a.Z, T1, b.m, b.Z, n2, T2, lnL);
    }
    case CollLaw::Langevin: {                              // ion a on neutral b: C pi n_n m_n/(m_i+m_n) (alpha Z^2 e^2/mu)^1/2
        const Real mu = a.m * b.m / (a.m + b.m);
        const Real Ze = a.Z * Const::q_e;
        return p[0] * Const::pi * n2 * b.m / (a.m + b.m) * std::sqrt(b.alpha * Ze * Ze / mu);
    }
    case CollLaw::Resonant: {                              // ion a on neutral b: a n_n T_r^1/2 (1 - b log10 T_r)^2
        const Real Tr = 0.5 * (T1 + T2);
        if (!(Tr > 0.0)) return 0.0;
        const Real f = 1.0 - p[1] * std::log10(Tr);
        return p[0] * n2 * std::sqrt(Tr) * f * f;
    }
    case CollLaw::Diffusion: {                             // n_2 k_B T_12 / (b m_1), b = pD atm / (k_B T_12)
        const Real T12 = (a.m_u * T2 + b.m_u * T1) / (a.m_u + b.m_u);
        if (!(T12 > 0.0)) return 0.0;
        const Real bb = pD(p, T12) * Const::atm / (Const::k_B * T12);
        if (!(bb > 0.0)) return 0.0;
        return n2 * Const::k_B * T12 / (bb * a.m);
    }
    case CollLaw::HardSphere:                              // sigma n_2 v_rel 2 m_2 / (m_1 + m_2): rho_1 nu_12 = rho_2 nu_21
        return p[0] * n2 * v_rel * 2.0 * b.m / (a.m + b.m);
    case CollLaw::Parser:
        return L.ex(n1, n2, T1, T2);
    default:
        return 0.0;
    }
}

/// Coulomb logarithm of electron-ion collisions (NRL Plasma Formulary 2019, p. 34; T_e in K, n_e in cm^-3), convergent form:
///   23 - ln(n_e^1/2 Z T_e^-3/2) for T_e < 10 Z^2 eV,   24 - ln(n_e^1/2 / T_e) above (T_e in eV)
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE Real lnLambdaElectronIon(Real n_e, Real T_e, Real Z) {
    const Real Te = Const::k_B_eV * T_e;
    const Real l = (Te < 10.0 * Z * Z) ? 23.0 - std::log(std::sqrt(n_e) * Z * std::pow(Te, -1.5)) : 24.0 - std::log(std::sqrt(n_e) / Te);
    return lnLambdaConvergent(l);
}

} // namespace Chem
} // namespace Tulip

#endif // TULIP_CHEMISTRY_LAWS_H
