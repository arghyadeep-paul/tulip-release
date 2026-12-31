#ifndef TULIP_PHOTOIONIZATION_ENGINE_H
#define TULIP_PHOTOIONIZATION_ENGINE_H

/**
 * @file PhotoionizationEngine.H
 * @brief Generic multi-frequency photoionization / photoheating source term (stiff, integrated by CVODE).
 *
 * The engine is problem independent. Everything problem specific is data in the PhotoChemistry object
 * (spectrum, channels, cross sections; all in code units) and two optional hooks (photoelectron outcome, inflow profile),
 * see PhotoHooks.H. The recipients of the photo-heating are chosen by the generic hook ProblemEnergyRouting
 * (channel PhotoHeating): by default the electrons if the electron model is `evolved`, otherwise all species by
 * heat capacity (one temperature rise).
 *
 * Per time step the engine
 *   1. assembles the transmission T_b = exp(-alpha_b dx) of every cell on every AMR level from the current
 *      densities (opaque in internal-boundary cells), and
 *   2. solves the photon transport along +x on the composite grid (RayTransportX), which gives the photon
 *      flux F_b entering every cell.
 * CVODE then integrates, cell by cell with F_b frozen over the (half) step,
 *
 *   alpha_b(y)      = sum_c n_parent(c) sigma_{c,b}                    (evolves with the cell state y)
 *   Ndot_{b,c}      = F_b alpha_{c,b} g(alpha_b dx),  g(x) = (1 - e^-x)/x   (absorbed photons per volume and time;
 *                      the total sum_c Ndot_{b,c} = F_b (1 - e^{-alpha_b dx}) / dx is exact for any optical depth)
 *   events of c     = Ndot_{b,c} (primary) + sum_c' Ndot_{b,c'} Y_c(E0)    (secondary ionizations, from the hook)
 *   each event      moves one parent particle (mass m, momentum and energy of the parent fluid) to the child fluid
 *   heat            Q = sum Ndot_{b,c} eta E0,   E0 = E_b - I_c   (energies per particle, code units)
 *
 * Mass, momentum and total energy are conserved by construction. The photon energy E_b splits into the
 * threshold energy I_c (potential energy of the ion), the heat eta E0 and the remainder (1 - eta) E0, which
 * pays for secondary ionizations (sum_c Y_c I_c) and is otherwise radiated away; yields that would
 * violate this are clipped and counted.
 *
 * Optional radiation pressure deposits the photon momentum Ndot E_b / c along +x on the absorber and the
 * work u.f on its energy.
 *
 * References:
 *   Abel, Norman & Madau (1999), ApJ 523, 66; Mellema, Iliev, Alvarez & Shapiro (2006), New Astron. 11, 374; Friedrich,
 *     Mellema, Iliev & Shapiro (2012), MNRAS 421, 2232: photon-conserving absorption rate F (1 - e^-alpha dx) / dx shared by
 *     the channels in proportion to their opacity.
 *   Shull & van Steenberg (1985), ApJ 298, 268; Gillet, Garcia Munoz & Strugarek (2023), A&A 680, A33: heating efficiency and
 *     secondary ionizations of the photoelectrons (supplied by the problem).
 */

#include "src/Physics/Sources/SourceTerm.H"
#include "src/Physics/Sources/EnergyRouting.H"
#include "src/Physics/Radiation/PhotoChemistry.H"
#include "src/Physics/Radiation/PhotoHooks.H"
#include "src/Physics/Radiation/RayTransportX.H"
#include "src/Core/MultifluidState.H"

#include <AMReX_iMultiFab.H>

#include <algorithm>
#include <cmath>
#include <functional>
#include <memory>
#include <vector>

namespace Tulip {

/// Rates of one cell for diagnostics (code units, per volume and time)
struct PhotoCellRates {
    Real absorbed{0.0};    ///< absorbed photons
    Real ionizations{0.0}; ///< ionization events, primary + secondary
    Real heating{0.0};     ///< heat deposited in the gas
    Real secondary_requested{0.0}; ///< secondary ionizations asked for by the photoelectron model
    Real secondary_kept{0.0};      ///< secondary ionizations after the energy-budget guard
};

/// Fraction of the cell density below which an absorber is inert (see PhotoionizationEngine::evaluate)
constexpr Real kInertFraction = 1.0e-100;

class PhotoionizationEngine : public SourceTerm {
public:
    PhotoionizationEngine(std::shared_ptr<PhotoChemistry> chem, const ProblemParams& params)
        : m_chem(std::move(chem)), m_params(params) {}

    bool isStiff() const override { return true; }
    std::string name() const override { return "PhotoionizationEngine"; }

    const PhotoChemistry& chemistry() const { return *m_chem; }
    const RayTransportX& transport() const { return m_transport; }
    /// Number of right-hand-side evaluations in which the secondary yields were reduced to respect the energy budget
    /// (cumulative; includes the evaluations of every CVODE iteration) and the largest fractional reduction of a single
    /// evaluation. The physically meaningful measure is the removed fraction of the secondary-ionization rate of the
    /// current state, PhotoCellRates::secondary_requested / secondary_kept.
    long energyClipCount() const { return m_clip_count; }
    Real energyClipMaxFraction() const { return m_clip_max_frac; }

    void setCellFlags(const amrex::Vector<amrex::iMultiFab>* flags) override { m_flags = flags; }

    // Spherical shell (SolverShell.cpp). On the shell a cell is not crossed along a grid direction: the solver of the shell computes
    // the fluxes, the length of the path in every cell and its position. On the Cartesian grid the transmission of the cells that
    // belong to the shell follows from the densities of the shell.
    /// flux: flux entering the cells, one component per bin; path: PathComp::count components
    struct PathComp { enum : int { length = 0, x, y, z, count }; };
    using FluxSolver = std::function<void(const MultifluidState& state, Real time, amrex::MultiFab& flux, amrex::MultiFab& path)>;
    void setFluxSolver(FluxSolver f) { m_flux_solver = std::move(f); }
    using TransmissionHook = std::function<void(int lev, Real time, amrex::MultiFab& tr)>;
    void setTransmissionHook(TransmissionHook f) { m_transmission_hook = std::move(f); }
    /// Path data of the cells (nullptr on the Cartesian grid)
    const amrex::MultiFab* paths() const { return m_flux_solver ? &m_path : nullptr; }

    /**
     * @brief Assembles the transmissions of levels 0..finest_level and solves the photon transport.
     */
    void prepareHierarchy(const MultifluidState& state, const amrex::Vector<amrex::Geometry>& geom,
                          int finest_level, Real time, Real dt) override
    {
        amrex::ignore_unused(dt);
        solveRays(state, nullptr, geom, finest_level, time);
    }

    /// Subcycling: the densities each level shows at `time` are given explicitly
    void prepareComposite(const MultifluidState& state,
                          const amrex::Vector<amrex::Vector<const amrex::MultiFab*>>& rho,
                          const amrex::Vector<amrex::Geometry>& geom, int finest_level, Real time, Real dt) override
    {
        amrex::ignore_unused(dt);
        solveRays(state, &rho, geom, finest_level, time);
    }

    /// Level-local preparation: only records the cell size; the rays come from prepareHierarchy
    void prepareStep(const MultifluidState& state, int lev, const amrex::Geometry& geom, Real time, Real dt) override {
        amrex::ignore_unused(state, time, dt);
        storeGeometry(lev, geom);
    }

    /// Transmissions + transport on levels 0..finest_level at time `time`. `rho_override` (optional) gives, per level
    /// and species, the density MultiFab to use instead of the state's (levels at different times).
    void solveRays(const MultifluidState& state,
                   const amrex::Vector<amrex::Vector<const amrex::MultiFab*>>* rho_override,
                   const amrex::Vector<amrex::Geometry>& geom, int finest_level, Real time) {
        const int nlev = finest_level + 1;
        const int nb = m_chem->numBins();
        if (m_flux_solver) {
            const auto& mag = state.magneticField(0);
            amrex::MultiFab& flux = m_transport.defineFluxOnly(mag.boxArray(), mag.DistributionMap(), nb);
            if (m_path.empty() || m_path.boxArray() != mag.boxArray() || m_path.DistributionMap() != mag.DistributionMap())
                m_path.define(mag.boxArray(), mag.DistributionMap(), PathComp::count, 0);
            m_flux_solver(state, time, flux, m_path);
            m_have_rays = true;
            m_ray_levels = 1;
            return;
        }
        amrex::Vector<amrex::Geometry> g(nlev);
        amrex::Vector<amrex::BoxArray> ba(nlev);
        amrex::Vector<amrex::DistributionMapping> dm(nlev);
        for (int lev = 0; lev < nlev; ++lev) {
            g[lev] = geom[lev];
            ba[lev] = state.magneticField(lev).boxArray();
            dm[lev] = state.magneticField(lev).DistributionMap();
            storeGeometry(lev, geom[lev]);
        }
        m_transport.define(g, ba, dm, nb);

        const int num_sp = state.registry().numSpecies();
        for (int lev = 0; lev < nlev; ++lev) {
            amrex::Vector<const amrex::MultiFab*> rho(num_sp);
            for (int s = 0; s < num_sp; ++s) {
                rho[s] = (rho_override && lev < static_cast<int>(rho_override->size()) && !(*rho_override)[lev].empty())
                             ? (*rho_override)[lev][s]
                             : &state.speciesConserved(lev, s);
            }
            const amrex::iMultiFab* flags =
                (m_flags && lev < static_cast<int>(m_flags->size()) && (*m_flags)[lev].size() > 0) ? &(*m_flags)[lev] : nullptr;
            m_chem->computeTransmission(g[lev], rho, flags, m_transport.level(lev).tr);
            if (m_transmission_hook) m_transmission_hook(lev, time, m_transport.level(lev).tr);
        }

        const ProblemParams prob = m_params;
        auto inflow = [=] AMREX_GPU_HOST_DEVICE(int b, Real y, Real z, Real t, Real f0) {
            return ProblemPhotoInflowFlux(b, y, z, t, f0, prob);
        };
        m_transport.solve(g, m_chem->incidentFluxes(), time, inflow);
        m_have_rays = true;
        m_ray_levels = nlev;
    }

    /// Photon budget of the last transport solve
    PhotonBudget photonBudget(const amrex::Vector<amrex::Geometry>& geom) const {
        amrex::Vector<amrex::Geometry> g(m_transport.numLevels());
        for (int lev = 0; lev < m_transport.numLevels(); ++lev) g[lev] = geom[lev];
        return m_transport.budget(g);
    }

    // ---------------------------------------------------------------------------------------
    // CVODE interface
    // ---------------------------------------------------------------------------------------
    void setFabContext(const amrex::MFIter& mfi, int lev) override {
        m_has_flux = m_have_rays && lev < m_ray_levels && m_transport.hasLevel(lev);
        if (m_has_flux) m_flux_arr = m_transport.fluxIn(lev).const_array(mfi);
        m_has_path = m_has_flux && m_flux_solver;
        if (m_has_path) m_path_arr = m_path.const_array(mfi);
    }

    void setCellContext(int i, int j, int k, int lev) override {
        m_ci = i; m_cj = j; m_ck = k; m_cl = lev;
        const int nb = m_chem->numBins();
        m_flux.resize(nb);
        for (int b = 0; b < nb; ++b) m_flux[b] = m_has_flux ? m_flux_arr(i, j, k, b) : Real(0.0);
        if (m_has_path) for (int c = 0; c < PathComp::count; ++c) m_cell_path[c] = m_path_arr(i, j, k, c);
    }

    bool isActive(const SpeciesRegistry& registry, const Real* y) const override {
        StateVectorView state(y, registry.numSpecies());
        const int nb = m_chem->numBins();
        for (int c = 0; c < m_chem->numChannels(); ++c) {
            const auto& ch = m_chem->channel(c);
            if (!(state.getSpeciesConserved(ch.i_parent).rho > 0.0)) continue;
            for (int b = 0; b < nb; ++b) {
                if (m_flux[b] > 0.0 && ch.sigma[b] > 0.0) return true;
            }
        }
        return false;
    }

    void computeRHS(const SpeciesRegistry& registry, const Real* y, Real* dydt, Real time) const override {
        amrex::ignore_unused(time);
        evaluate(registry, y, m_flux.data(), m_ci, m_cj, m_ck, m_cl, dydt, nullptr, m_has_path ? m_cell_path : nullptr);
    }

    /// Direct injection of the incident photon fluxes of the current cell (one value per spectral bin). Used by
    /// tests and by drivers that integrate a single cell without a transport solve.
    void setCellFlux(const Real* flux) {
        const int nb = m_chem->numBins();
        m_flux.assign(flux, flux + nb);
    }

    /// Cell size and origin of level `lev` (used for the optical depth of a cell and for the hook positions)
    void setLevelGeometry(int lev, const amrex::Geometry& geom) { storeGeometry(lev, geom); }

    /// Full evaluation for a given incident flux: ODE right-hand side (dydt may be nullptr) and diagnostics
    void evaluateWithFlux(const SpeciesRegistry& registry, const Real* y, const Real* flux, int i, int j, int k,
                          int lev, Real* dydt, PhotoCellRates* diag = nullptr) const {
        evaluate(registry, y, flux, i, j, k, lev, dydt, diag);
    }

    /// Diagnostic rates of a cell for a given incident flux vector (no ODE contribution); path: PathComp values on the shell
    PhotoCellRates cellRates(const SpeciesRegistry& registry, const Real* y, const Real* flux,
                             int i, int j, int k, int lev, const Real* path = nullptr) const {
        PhotoCellRates r;
        evaluate(registry, y, flux, i, j, k, lev, nullptr, &r, path);
        return r;
    }

private:
    void storeGeometry(int lev, const amrex::Geometry& geom) {
        if (static_cast<int>(m_dx.size()) <= lev) {
            m_dx.resize(lev + 1);
            m_prob_lo.resize(lev + 1);
        }
        m_dx[lev] = geom.CellSizeArray();
        m_prob_lo[lev] = geom.ProbLoArray();
    }

    /// Core evaluation shared by the ODE right-hand side and the diagnostics
    void evaluate(const SpeciesRegistry& registry, const Real* y, const Real* flux,
                  int ci, int cj, int ck, int clev, Real* dydt, PhotoCellRates* diag, const Real* path = nullptr) const
    {
        const int num_sp = registry.numSpecies();
        const int nb = m_chem->numBins();
        const int nc = m_chem->numChannels();
        StateVectorView state(y, num_sp);

        PhotoCellState cell;
        cell.num_species = num_sp;
        cell.lev = clev;
        Real n_heavy = 0.0, rho_total = 0.0;
        for (int s = 0; s < num_sp; ++s) {
            const Real rho_raw = state.getSpeciesConserved(s).rho;
            const Real rho = (rho_raw > 0.0) ? rho_raw : Real(0.0); // a non-positive density is a vacuum
            cell.n[s] = rho / registry.getSpecies(s).mass;
            n_heavy += cell.n[s];
            rho_total += rho;
        }
        if (!(n_heavy > 0.0)) return;
        // A fluid whose density is below kInertFraction of the cell density is inert: its specific momentum and energy (m / rho, E / rho)
        // are meaningless and overflow in the difference-quotient Jacobian of CVODE (a change of its momentum by dm gives |u| = dm / rho,
        // and the square of that overflows for rho < 1e-176 rho_total or so). It neither absorbs nor is converted.
        bool inert[kMaxSpecies];
        for (int s = 0; s < num_sp; ++s) {
            inert[s] = !(cell.n[s] * registry.getSpecies(s).mass > kInertFraction * rho_total);
            if (inert[s]) cell.n[s] = 0.0;
        }
        cell.n_heavy = n_heavy;
        cell.n_e = state.getElectronDensity(registry);
        cell.x_e = cell.n_e / n_heavy;
        if (path) {
            cell.x = path[PathComp::x];
            cell.y = path[PathComp::y];
#if (AMREX_SPACEDIM == 3)
            cell.z = path[PathComp::z];
#endif
        } else if (clev < static_cast<int>(m_dx.size())) {
            cell.x = m_prob_lo[clev][0] + (ci + 0.5) * m_dx[clev][0];
            cell.y = m_prob_lo[clev][1] + (cj + 0.5) * m_dx[clev][1];
#if (AMREX_SPACEDIM == 3)
            cell.z = m_prob_lo[clev][2] + (ck + 0.5) * m_dx[clev][2];
#endif
        }
        const Real dx = path ? path[PathComp::length] : (clev < static_cast<int>(m_dx.size())) ? m_dx[clev][0] : Real(1.0);
        const bool rad_pressure = m_chem->radiationPressure();
        const Real c_code = m_chem->speedOfLight();
        const Real sec_floor = m_chem->secondaryFloor();

        Real k_rate[kMaxPhotoChannels];   // events per parent particle and time (primary + secondary)
        Real force[kMaxPhotoChannels];    // radiation force density along +x deposited on the absorber of channel c
        for (int c = 0; c < nc; ++c) { k_rate[c] = 0.0; force[c] = 0.0; }
        Real heat = 0.0, absorbed = 0.0, events = 0.0, sec_req = 0.0, sec_kept = 0.0;

        for (int b = 0; b < nb; ++b) {
            const Real F = flux[b];
            if (!(F > 0.0)) continue;
            Real a_c[kMaxPhotoChannels];
            Real alpha = 0.0;
            for (int c = 0; c < nc; ++c) {
                const auto& ch = m_chem->channel(c);
                a_c[c] = (ch.sigma[b] > 0.0) ? cell.n[ch.i_parent] * ch.sigma[b] : 0.0;
                alpha += a_c[c];
            }
            if (!(alpha > 0.0)) continue;
            const Real xo = alpha * dx;
            const Real g = -std::expm1(-xo) / xo; // (1 - e^-xo) / xo, accurate for all xo > 0
            const Real Fg = F * g;
            const Real E_b = m_chem->energy(b);

            for (int c = 0; c < nc; ++c) {
                if (!(a_c[c] > 0.0)) continue;
                const auto& ch = m_chem->channel(c);
                const Real Nc = Fg * a_c[c];                       // photons absorbed by channel c in bin b
                k_rate[c] += Fg * ch.sigma[b];
                absorbed += Nc;
                events += Nc;
                const Real E0 = std::max(Real(0.0), E_b - ch.threshold);

                PhotoQuery q;
                q.channel = c; q.bin = b; q.photon_energy = E_b; q.excess_energy = E0;
                PhotoOutcome out;
                ProblemPhotoelectronOutcome(q, cell, out, m_params);
                // The heating efficiency is a fraction of the photoelectron energy: a hook that returns a value outside
                // [0, 1] is a bug of the problem, not a state to be repaired
                if (!(out.eta >= 0.0 && out.eta <= 1.0)) {
                    amrex::Abort("ProblemPhotoelectronOutcome returned a heating efficiency outside [0, 1]: eta = " + std::to_string(out.eta));
                }
                const Real eta = out.eta;

                // Secondary ionizations are paid from the non-heating part of E0
                Real used = 0.0;
                for (int c2 = 0; c2 < nc; ++c2) {
                    if (out.yield[c2] > 0.0) used += out.yield[c2] * m_chem->channel(c2).threshold;
                }
                Real scale = 1.0;
                const Real avail = (1.0 - eta) * E0;
                if (m_chem->enforceEnergyBudget() && used > avail * (1.0 + 1.0e-12)) {
                    scale = (avail > 0.0) ? avail / used : 0.0;
                    ++m_clip_count;
                    m_clip_max_frac = std::max(m_clip_max_frac, 1.0 - scale);
                }
                for (int c2 = 0; c2 < nc; ++c2) {
                    const Real Y = out.yield[c2] * scale;
                    if (out.yield[c2] > 0.0) {
                        const Real n_p2 = cell.n[m_chem->channel(c2).i_parent];
                        const Real sat = n_p2 / (n_p2 + sec_floor * n_heavy);
                        k_rate[c2] += Nc * Y / (n_p2 + sec_floor * n_heavy);
                        events += Nc * Y * sat;
                        sec_req += Nc * out.yield[c2] * sat;
                        sec_kept += Nc * Y * sat;
                    }
                }
                heat += Nc * eta * E0;
                if (rad_pressure) force[c] += Nc * E_b / c_code;
            }
        }

        if (diag) {
            diag->absorbed = absorbed;
            diag->ionizations = events;
            diag->heating = heat;
            diag->secondary_requested = sec_req;
            diag->secondary_kept = sec_kept;
        }
        if (!dydt) return;

        // Particle conversions: parent -> child carrying the parent's specific momentum and energy (equal_e_i_temp: the electrons
        // of the parent stay behind, the child gets its own electrons from the common pool, see parcelEnergy)
        Real pool = 0.0;
        for (int c = 0; c < nc; ++c) {
            const auto& ch = m_chem->channel(c);
            const SpeciesConservedState p = state.getSpeciesConserved(ch.i_parent);
            if (!(p.rho > 0.0) || inert[ch.i_parent]) continue;
            if (ch.i_child >= 0 && k_rate[c] > 0.0) {
                const Real rate = k_rate[c];
                const Real mass_rate = rate * p.rho;
                addRate(dydt, EquationTarget{TargetType::SpeciesMass, ch.i_parent}, num_sp, -mass_rate);
                addRate(dydt, EquationTarget{TargetType::SpeciesMass, ch.i_child}, num_sp, +mass_rate);
                const Real mom[3] = {rate * p.mx, rate * p.my, rate * p.mz};
                const TargetType mt[3] = {TargetType::SpeciesMomentumX, TargetType::SpeciesMomentumY, TargetType::SpeciesMomentumZ};
                for (int d = 0; d < 3; ++d) {
                    addRate(dydt, EquationTarget{mt[d], ch.i_parent}, num_sp, -mom[d]);
                    addRate(dydt, EquationTarget{mt[d], ch.i_child}, num_sp, +mom[d]);
                }
                const Real e_matter = p.energy; // thermal + kinetic energy density of the parent
                const ParcelEnergy pe = parcelEnergy(state, registry, ch.i_parent, mass_rate);
                addRate(dydt, EquationTarget{TargetType::SpeciesEnergy, ch.i_parent}, num_sp, -rate * e_matter);
                const bool plain = (registry.getSpecies(ch.i_parent).thermal_particles == 1.0 &&
                                    registry.getSpecies(ch.i_child).thermal_particles == 1.0);
                addRate(dydt, EquationTarget{TargetType::SpeciesEnergy, ch.i_child}, num_sp,
                        plain ? rate * e_matter : productEnergy(registry, ch.i_child, 1.0, pe.moved, pe.heavy));
                pool += pe.electrons - (registry.getSpecies(ch.i_child).thermal_particles - 1.0) * pe.heavy;
            }
            if (rad_pressure && force[c] > 0.0) {
                addRate(dydt, EquationTarget{TargetType::SpeciesMomentumX, ch.i_parent}, num_sp, force[c]);
                addRate(dydt, EquationTarget{TargetType::SpeciesEnergy, ch.i_parent}, num_sp, force[c] * p.mx / p.rho);
            }
        }
        if (pool != 0.0) routeEnergy(dydt, EnergyChannel::ElectronLoss, makeElectronCellState(state, registry), m_params, pool);

        // Heat: deposited on the recipients of the channel PhotoHeating (electrons if evolved, else species by heat capacity)
        if (heat > 0.0) {
            const ElectronCellState ecell = makeElectronCellState(state, registry);
            routeEnergy(dydt, EnergyChannel::PhotoHeating, ecell, m_params, heat);
        }
    }

    std::shared_ptr<PhotoChemistry> m_chem;
    ProblemParams m_params;
    const amrex::Vector<amrex::iMultiFab>* m_flags{nullptr};

    RayTransportX m_transport;
    bool m_have_rays{false};
    int m_ray_levels{0};
    FluxSolver m_flux_solver;
    TransmissionHook m_transmission_hook;
    amrex::MultiFab m_path;

    std::vector<amrex::GpuArray<Real, AMREX_SPACEDIM>> m_dx;
    std::vector<amrex::GpuArray<Real, AMREX_SPACEDIM>> m_prob_lo;

    // Cell / FAB context for the ODE callbacks
    bool m_has_flux{false};
    amrex::Array4<const Real> m_flux_arr;
    bool m_has_path{false};
    amrex::Array4<const Real> m_path_arr;
    Real m_cell_path[PathComp::count]{};
    std::vector<Real> m_flux;
    int m_ci{0}, m_cj{0}, m_ck{0}, m_cl{0};

    mutable long m_clip_count{0};
    mutable Real m_clip_max_frac{0.0};
};

} // namespace Tulip

#endif // TULIP_PHOTOIONIZATION_ENGINE_H
