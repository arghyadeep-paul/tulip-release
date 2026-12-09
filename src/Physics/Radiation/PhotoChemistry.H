#ifndef TULIP_PHOTO_CHEMISTRY_H
#define TULIP_PHOTO_CHEMISTRY_H

/**
 * @file PhotoChemistry.H
 * @brief Generic description of a photo-chemical problem: incident spectrum and absorption channels.
 *
 * Tulip owns everything that is the same for every problem (ray transport on the AMR grid,
 * opacity assembly, conservative bookkeeping of mass, momentum and energy, CVODE integration).
 * The problem owns everything that is physics of the problem and fills a `PhotoChemistry` object in
 * `ProblemSetupPhotoionization` (physics.cpp):
 *
 *  - the incident spectrum: N bins (photon energy, photon flux), defined entirely by the problem;
 *  - the absorption channels: absorbing species, product species (or none), threshold energy and the
 *    cross section in every spectral bin. Chains of charge states (H -> H+, He -> He+ -> He++, ...) are
 *    simply several channels. A channel without product species is a pure absorber (heat only).
 *
 * EVERYTHING IS IN CODE UNITS: photon energies and thresholds are energies per particle in the code energy unit (the
 * unit of pressure / number density, e.g. CodeUnits::energyEV(1.0) for 1 eV), fluxes are photons per code area and code time,
 * cross sections are code areas times the number density of the code (optical depth = n sigma L). The conversion from
 * physical units is the problem's job; the optional helper CodeUnits (src/Core/Units.H) does it.
 *
 * The photoelectron outcome (heating efficiency, secondary ionizations), the heat recipients and the
 * inflow profile are optional problem hooks (see ProblemInterface.H).
 *
 * References:
 *   Verner, Ferland, Korista & Yakovlev (1996), ApJ 465, 487: analytic photoionization cross sections (as used by the problems).
 *   Abel, Norman & Madau (1999), ApJ 523, 66; Mellema et al. (2006), New Astron. 11, 374; Friedrich, Mellema, Iliev & Shapiro
 *     (2012), MNRAS 421, 2232: photon-conserving sharing of the absorbed photons among the channels.
 */

#include "src/Core/Types.H"
#include "src/Core/SpeciesRegistry.H"

#include <AMReX_MultiFab.H>
#include <AMReX_iMultiFab.H>
#include <AMReX_Geometry.H>
#include <AMReX_GpuContainers.H>
#include <AMReX_Gpu.H>

#include <cmath>
#include <functional>
#include <string>
#include <vector>

namespace Tulip {

/// Maximum number of absorption channels (fixed so that hook arguments are trivially copyable). A compile-time option of the
/// problem: MAX_PHOTO_CHANNELS in its GNUmakefile or on the make command line (default 32); make/Tulip.mak passes it to every file
/// of the build as TULIP_MAX_PHOTO_CHANNELS. The number of spectral bins is not limited.
#ifndef TULIP_MAX_PHOTO_CHANNELS
#define TULIP_MAX_PHOTO_CHANNELS 32
#endif
constexpr int kMaxPhotoChannels = TULIP_MAX_PHOTO_CHANNELS;
static_assert(kMaxPhotoChannels >= 1, "TULIP_MAX_PHOTO_CHANNELS must be at least 1");

/**
 * @struct PhotoCellState
 * @brief Local gas state handed to the photoelectron hooks (all densities in code units).
 */
struct PhotoCellState {
    int num_species{0};
    int lev{0};
    Real n[kMaxSpecies]{};   ///< heavy-particle number density of every species, n_s = rho_s / m_s
    Real n_heavy{0.0};       ///< sum_s n_s
    Real n_e{0.0};           ///< electron number density, sum over charged species of Z_s n_s
    Real x_e{0.0};           ///< n_e / n_heavy (not clamped)
    Real x{0.0}, y{0.0}, z{0.0}; ///< cell centre
};

/// Query describing one photoionization event passed to ProblemPhotoelectronOutcome
struct PhotoQuery {
    int channel{0};          ///< absorption channel that absorbed the photon
    int bin{0};              ///< spectral bin of the photon
    Real photon_energy{0.0}; ///< photon energy E_b (code energy per particle)
    Real excess_energy{0.0}; ///< photoelectron energy E0 = E_b - threshold (code energy per particle)
};

/**
 * @struct PhotoOutcome
 * @brief What the problem says happens to the photoelectron energy of one absorbed photon.
 *
 *  eta       fraction of E0 that heats the gas (default 1)
 *  yield[c]  number of secondary ionizations of channel c per primary event (default 0)
 *
 * Energy conservation requires  eta*E0 + sum_c yield[c]*threshold[c] <= E0 (code energies); the engine clips the
 * yields if a hook violates this and counts the violations.
 */
struct PhotoOutcome {
    Real eta{1.0};
    Real yield[kMaxPhotoChannels]{};
};

/// Trivially copyable view of the channel tables for device kernels
struct PhotoDeviceView {
    int nchan{0};
    int nbins{0};
    int parent[kMaxPhotoChannels]{};
    Real inv_mass[kMaxPhotoChannels]{};
    const Real* sigma{nullptr};   ///< sigma[c * nbins + b] in code units
};

/**
 * @class PhotoChemistry
 * @brief Units, spectrum and absorption channels of a problem. Filled by ProblemSetupPhotoionization.
 */
class PhotoChemistry {
public:
    struct Channel {
        std::string parent;        ///< absorbing species
        std::string child;         ///< product species; empty for a pure absorber
        Real threshold{0.0};       ///< ionization (or dissociation) threshold I_c (code energy per particle)
        std::vector<Real> sigma;   ///< cross section in code units, one entry per spectral bin
        int i_parent{-1};
        int i_child{-1};
    };

    // ---------------------------------------------------------------------------------------
    // Problem-facing API
    // ---------------------------------------------------------------------------------------

    /// Defines the incident spectrum: photon energies and incident photon fluxes, one per bin (code units)
    void setSpectrum(const std::vector<Real>& energy_code, const std::vector<Real>& flux_code) {
        if (energy_code.size() != flux_code.size() || energy_code.empty()) {
            amrex::Abort("PhotoChemistry::setSpectrum: energy and flux arrays must be non-empty and of equal length");
        }
        for (size_t b = 0; b < energy_code.size(); ++b) {
            if (!(energy_code[b] > 0.0) || !(flux_code[b] >= 0.0)) {
                amrex::Abort("PhotoChemistry::setSpectrum: photon energies must be > 0 and fluxes >= 0 (bin " +
                             std::to_string(b) + ")");
            }
        }
        m_energy = energy_code;
        m_flux = flux_code;
        for (auto& ch : m_channels) ch.sigma.clear();
    }

    /// Evaluates a cross section given as a function of the photon energy at every spectral bin and returns the table
    /// (the function takes the code energy of the bin and returns the cross section in code units)
    std::vector<Real> sigmaTable(const std::function<Real(Real)>& sigma_code_of_energy) const {
        requireSpectrum("sigmaTable");
        std::vector<Real> out(m_energy.size());
        for (size_t b = 0; b < m_energy.size(); ++b) out[b] = sigma_code_of_energy(m_energy[b]);
        return out;
    }

    /// Adds a photoionization channel parent + photon -> child + e-; sigma_code has one entry per bin
    int addChannel(const std::string& parent, const std::string& child, Real threshold,
                   const std::vector<Real>& sigma_code) {
        return addChannelImpl(parent, child, threshold, sigma_code);
    }

    /// Adds a pure absorber (no species change, absorbed energy above the threshold becomes heat)
    int addAbsorber(const std::string& species, Real threshold, const std::vector<Real>& sigma_code) {
        return addChannelImpl(species, std::string(), threshold, sigma_code);
    }

    /// Speed of light in code units; required when the radiation pressure is on
    void setSpeedOfLight(Real c_code) { m_c_code = c_code; }
    Real speedOfLight() const { return m_c_code; }

    /// Radiation pressure on the absorbers (default off); needs setSpeedOfLight
    void enableRadiationPressure(bool on) { m_radiation_pressure = on; }
    bool radiationPressure() const { return m_radiation_pressure; }

    /// Energy-budget guard (default on): the secondary ionizations returned by ProblemPhotoelectronOutcome are reduced
    /// so that sum_c yield_c * threshold_c <= (1 - eta) * E0. With the guard off the hook values are used as given
    /// (energy is then not conserved if the hook violates the budget).
    void setEnforceEnergyBudget(bool on) { m_enforce_budget = on; }
    bool enforceEnergyBudget() const { return m_enforce_budget; }

    /// Secondary ionizations of channel c are scaled by n_c / (n_c + f * n_heavy) so that they vanish
    /// smoothly when the absorber is exhausted (default f = 1e-6)
    void setSecondaryFloor(Real f) { m_secondary_floor = f; }
    Real secondaryFloor() const { return m_secondary_floor; }

    // ---------------------------------------------------------------------------------------
    // Read access
    // ---------------------------------------------------------------------------------------
    int numBins() const { return static_cast<int>(m_energy.size()); }
    int numChannels() const { return static_cast<int>(m_channels.size()); }
    Real energy(int b) const { return m_energy[b]; }   ///< photon energy of bin b (code units)
    const std::vector<Real>& incidentFluxes() const { return m_flux; }
    const Channel& channel(int c) const { return m_channels[c]; }

    // ---------------------------------------------------------------------------------------
    // Finalization: resolve names, validate physics, build device tables
    // ---------------------------------------------------------------------------------------
    void finalize(const SpeciesRegistry& registry) {
        requireSpectrum("finalize");
        if (m_radiation_pressure && !(m_c_code > 0.0)) {
            amrex::Abort("PhotoChemistry: the radiation pressure is on but the speed of light was not given (setSpeedOfLight, code units)");
        }
        if (m_channels.empty()) {
            amrex::Abort("PhotoChemistry: no absorption channel defined (ProblemSetupPhotoionization)");
        }
        if (static_cast<int>(m_channels.size()) > kMaxPhotoChannels) {
            amrex::Abort("PhotoChemistry: " + std::to_string(m_channels.size()) + " absorption channels, more than the compile-time limit "
                         + std::to_string(kMaxPhotoChannels) + ": set MAX_PHOTO_CHANNELS = " + std::to_string(m_channels.size())
                         + " (or more) in the GNUmakefile of the problem and rebuild");
        }
        const int nb = numBins();
        for (size_t c = 0; c < m_channels.size(); ++c) {
            auto& ch = m_channels[c];
            const std::string tag = "channel " + std::to_string(c) + " (" + ch.parent +
                                    (ch.child.empty() ? " absorber" : " -> " + ch.child) + ")";
            ch.i_parent = registry.findSpeciesIndex(ch.parent);
            if (ch.i_parent < 0) amrex::Abort("PhotoChemistry: " + tag + ": unknown absorbing species '" + ch.parent + "'");
            ch.i_child = -1;
            if (!ch.child.empty()) {
                ch.i_child = registry.findSpeciesIndex(ch.child);
                if (ch.i_child < 0) amrex::Abort("PhotoChemistry: " + tag + ": unknown product species '" + ch.child + "'");
                if (ch.i_child == ch.i_parent) amrex::Abort("PhotoChemistry: " + tag + ": parent equals child");
                const auto& sp_p = registry.getSpecies(ch.i_parent);
                const auto& sp_c = registry.getSpecies(ch.i_child);
                // The electron mass is neglected: ions and their parents carry the same mass
                if (std::abs(sp_p.mass - sp_c.mass) > 1.0e-3 * sp_p.mass) {
                    amrex::Abort("PhotoChemistry: " + tag + ": parent and child must have the same mass (the electron "
                                 "mass is neglected); got " + std::to_string(sp_p.mass) + " and " + std::to_string(sp_c.mass));
                }
                if (!(sp_c.charge_state > sp_p.charge_state)) {
                    amrex::Abort("PhotoChemistry: " + tag + ": the product must have a higher charge state than the absorber");
                }
            }
            if (ch.threshold < 0.0) amrex::Abort("PhotoChemistry: " + tag + ": negative threshold");
            if (static_cast<int>(ch.sigma.size()) != nb) {
                amrex::Abort("PhotoChemistry: " + tag + ": cross-section table has " + std::to_string(ch.sigma.size()) +
                             " entries but the spectrum has " + std::to_string(nb) + " bins");
            }
            for (int b = 0; b < nb; ++b) {
                if (!(ch.sigma[b] >= 0.0)) amrex::Abort("PhotoChemistry: " + tag + ": negative or NaN cross section in bin " + std::to_string(b));
                if (ch.sigma[b] > 0.0 && m_energy[b] < ch.threshold) {
                    amrex::Abort("PhotoChemistry: " + tag + ": non-zero cross section in bin " + std::to_string(b) +
                                 " below the threshold (photon energy " + std::to_string(m_energy[b]) + " < threshold " +
                                 std::to_string(ch.threshold) + ", code energy units)");
                }
            }
        }

        // Host tables -> device
        const int nc = numChannels();
        std::vector<Real> sig(static_cast<size_t>(nc) * nb);
        for (int c = 0; c < nc; ++c) {
            for (int b = 0; b < nb; ++b) sig[static_cast<size_t>(c) * nb + b] = m_channels[c].sigma[b];
        }
        m_sigma_dev.resize(sig.size());
        amrex::Gpu::copyAsync(amrex::Gpu::hostToDevice, sig.begin(), sig.end(), m_sigma_dev.begin());
        amrex::Gpu::streamSynchronize();

        m_view = PhotoDeviceView();
        m_view.nchan = nc;
        m_view.nbins = nb;
        m_view.sigma = m_sigma_dev.data();
        for (int c = 0; c < nc; ++c) {
            m_view.parent[c] = m_channels[c].i_parent;
            m_view.inv_mass[c] = 1.0 / registry.getSpecies(m_channels[c].i_parent).mass;
        }
    }

    /**
     * @brief Transmission T_b = exp(-alpha_b dx) of every cell for every bin, T = 0 in internal-boundary cells.
     *
     * alpha_b = sum_c n_parent(c) sigma_c,b is the volumetric opacity of the gas in the cell
     * (n = rho / m). Cells flagged CellFlags::InternalBoundary are opaque, so the shadow of an immersed
     * body is produced on every level.
     *
     * @param rho One density MultiFab per species (conserved state component D_INDEX)
     * @param flags Optional cell flags of this level (may be nullptr)
     */
    void computeTransmission(const amrex::Geometry& geom,
                             const amrex::Vector<const amrex::MultiFab*>& rho,
                             const amrex::iMultiFab* flags,
                             amrex::MultiFab& tr) const
    {
        const PhotoDeviceView v = m_view;
        const Real dx = geom.CellSize(0);
        const int num_sp = static_cast<int>(rho.size());
        const uint32_t ib_flag = CellFlags::InternalBoundary;

        for (amrex::MFIter mfi(tr); mfi.isValid(); ++mfi) {
            const amrex::Box& bx = mfi.validbox();
            amrex::GpuArray<amrex::Array4<const Real>, kMaxSpecies> rho_arr;
            for (int s = 0; s < num_sp && s < kMaxSpecies; ++s) rho_arr[s] = rho[s]->const_array(mfi);
            const bool has_flags = (flags != nullptr);
            amrex::Array4<const int> flag_arr = has_flags ? flags->const_array(mfi) : amrex::Array4<const int>{};
            auto tr_arr = tr.array(mfi);
            amrex::ParallelFor(bx, v.nbins, [=] AMREX_GPU_DEVICE(int i, int j, int k, int b) {
                if (has_flags && (static_cast<uint32_t>(flag_arr(i, j, k)) & ib_flag)) {
                    tr_arr(i, j, k, b) = 0.0;
                    return;
                }
                Real alpha = 0.0;
                for (int c = 0; c < v.nchan; ++c) {
                    const Real r = rho_arr[v.parent[c]](i, j, k, D_INDEX);
                    if (r > 0.0) alpha += r * v.inv_mass[c] * v.sigma[c * v.nbins + b];
                }
                tr_arr(i, j, k, b) = std::exp(-alpha * dx); // underflows gracefully to 0 for large optical depth
            });
        }
    }

private:
    int addChannelImpl(const std::string& parent, const std::string& child, Real threshold,
                       const std::vector<Real>& sigma_code) {
        requireSpectrum("addChannel");
        Channel ch;
        ch.parent = parent;
        ch.child = child;
        ch.threshold = threshold;
        ch.sigma = sigma_code;
        m_channels.push_back(std::move(ch));
        return static_cast<int>(m_channels.size()) - 1;
    }

    void requireSpectrum(const char* where) const {
        if (m_energy.empty()) {
            amrex::Abort(std::string("PhotoChemistry::") + where + ": define the spectrum (setSpectrum) first");
        }
    }

    std::vector<Real> m_energy;
    std::vector<Real> m_flux;
    std::vector<Channel> m_channels;
    bool m_radiation_pressure{false};
    Real m_c_code{-1.0};
    Real m_secondary_floor{1.0e-6};
    bool m_enforce_budget{true};

    amrex::Gpu::DeviceVector<Real> m_sigma_dev;
    PhotoDeviceView m_view;
};

} // namespace Tulip

#endif // TULIP_PHOTO_CHEMISTRY_H
