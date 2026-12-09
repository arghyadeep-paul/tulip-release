#ifndef TULIP_REACTION_NETWORK_H
#define TULIP_REACTION_NETWORK_H

#pragma once

/**
 * @file ReactionNetwork.H
 * @brief Stoichiometric reactions between the fluid species and the conservative transfer of mass, momentum and energy.
 *
 * A reaction r is  sum_s nu'_{r,s} X_s  ->  sum_s nu''_{r,s} X_s  and proceeds with the rate R_r (events per volume and time)
 * returned by the problem hook ProblemReactionRate. Electrons are the implicit, massless partner: they appear and disappear
 * without being listed, and their number follows from the species densities (n_e = sum_s Z_s n_s); the energy they carry is
 * handled by ElectronBookkeeping (destroyed electrons) or by the field `electron_energy` of the reaction (created electrons).
 *
 * The transfer rules (applyReaction, ReactionTransfer.H) conserve mass, momentum and energy exactly:
 *   mass       d rho_s/dt = m_s (nu''_s - nu'_s) R. The network requires the reaction to be mass balanced,
 *              sum nu' m = sum nu'' m (relative tolerance 1e-3, the electron mass m_e/m_p = 5.4e-4 being neglected);
 *   momentum   every reactant loses its own specific momentum times the consumed mass. A product listed in `inherit` is
 *              made of the particles of one reactant and receives exactly their momentum (charge transfer, Penning
 *              ionization: only electrons change hands, the nuclei keep their velocities). The other products receive the
 *              total of the other reactants in proportion to their produced mass (centre-of-mass rule);
 *   energy     likewise for the total (kinetic + thermal) energy. Under the centre-of-mass rule the mixing of the
 *              reactants into the product fluids appears automatically as thermal energy of the products (the kinetic
 *              energy of the relative motion is thermalized); an inheriting product keeps the energy of its particles.
 *              The centre-of-mass rule follows from conservation alone when one reactant species or one product species
 *              takes part; where two or more reactant species meet two or more product species it is a choice, and the
 *              reaction must state it (inherit, or centre_of_mass = true); the network refuses it otherwise;
 *   heat       `heat` is the energy released per event (positive: exothermic) beyond the conserved energy above, deposited
 *              on the recipients of the channel `ReactionHeat` (default: a gain by heat capacity, a debit by thermal energy, over all components);
 *   electrons  `electron_energy` is added per event to the electron thermal energy (may be negative: ionization potential
 *              taken from the impacting electron): to e_e with evolved electrons, to the common pool of the electrons where the
 *              charged fluids carry them (equal_e_i_temp, or a fluid of 1 + Z thermal particles; channel ElectronLoss); it is
 *              ignored where the model has no electron thermal energy (electron model none, every fluid of one thermal
 *              particle), and the energy of an electron-impact process must then be in `heat` or in the cooling.
 * These rules are what a future chemical network needs: a problem lists its reactions (ProblemSetupReactions) and rates
 * (ProblemReactionRate), the engine MultiFluidReactionEngine integrates them stiffly with CVODE.
 *
 * References:
 *   Draine (1986), MNRAS 220, 133; Pauls, Zank & Williams (1995), J. Geophys. Res. 100, 21595; Meier & Shumlak (2012),
 *     Phys. Plasmas 19, 072508: transfer rules of reacting and charge-exchanging fluids.
 */

#include "src/Core/Types.H"
#include "src/Core/SpeciesRegistry.H"

#include <AMReX_Print.H>
#include <AMReX_Utility.H>

#include <algorithm>
#include <cctype>
#include <string>
#include <utility>
#include <vector>

namespace Tulip {

/// One reaction of a network; species are given by their registry index
struct Reaction {
    std::string name;                                 ///< label used in diagnostics
    std::vector<std::pair<int, int>> reactants;       ///< (species index, stoichiometric coefficient nu' > 0)
    std::vector<std::pair<int, int>> products;        ///< (species index, stoichiometric coefficient nu'' > 0)
    Real heat{0.0};                                   ///< energy released per event (code units), > 0 exothermic
    Real electron_energy{0.0};                        ///< energy added to the electrons per event (code units; see the header)
    /// (reactant, product) pairs of species indices: the product is made of the particles of that reactant, which keep their
    /// velocity and thermal energy (charge transfer, Penning ionization). A pair needs nu' m of the reactant = nu'' m of the
    /// product; each species appears at most once. The reactants and products not listed share by the centre-of-mass rule.
    std::vector<std::pair<int, int>> inherit;
    /// The reactants and products not in `inherit` share their momentum and energy by the centre-of-mass rule. Must be set
    /// where two or more of these reactant species meet two or more of these product species: there the rule is a choice
    /// (a rearrangement whose products leave isotropically in the centre-of-mass frame), and validate() refuses the reaction
    /// unless it is stated.
    bool centre_of_mass{false};
    /// Recipients of `heat` (species indices), in proportion to their thermal energy p_s / (gamma_s - 1); empty: the recipients
    /// of the channel ReactionHeat (ProblemEnergyRouting / defaults). Set by the chemistry file (heat = ..., heat_to = ...).
    std::vector<int> heat_to;
};

/**
 * @brief Turns the text of a reaction into a Reaction. THIS IS ONLY A TEXT PARSER: it holds no list of reactions, no rate
 *        and no chemistry. The problem writes every reaction and supplies every rate; any number of arbitrary reactions works.
 *
 * Syntax: "A + B -> C + D"; terms are separated by " + " (a space, a plus, a space: species names may contain '+', as in "He++"),
 * a stoichiometric coefficient is an integer followed by a space ("2 H -> H2"). The names are the names of the species that the
 * problem registered (SpeciesRegistry); an unknown name stops the run and lists the known ones.
 * Electrons: "e-" (or "e") may be written; they are not fluids (see the top of this file) and are not stored. If electrons are
 * written, the charge of the reaction must balance (counting them as -1), otherwise the text has a mistake and the run stops.
 * A reaction without any electron is not checked for charge: the electrons appear and disappear implicitly.
 * "photon" (or "hv") is accepted and ignored the same way.
 * `heat` and `electron_energy` (code units) are the fields of Reaction of the same name; `inherit` lists (reactant, product)
 * pairs by species name, e.g. {{"H+", "H"}, {"He", "He+"}} for "H+ + He -> H + He+" (Reaction::inherit).
 */
inline Reaction parseReaction(const std::string& text, const SpeciesRegistry& registry, Real heat = 0.0, Real electron_energy = 0.0,
                              const std::vector<std::pair<std::string, std::string>>& inherit = {}) {
    auto fail = [&](const std::string& why) {
        std::string known;
        for (int s = 0; s < registry.numSpecies(); ++s) known += " " + registry.getSpecies(s).name;
        amrex::Abort("parseReaction(\"" + text + "\"): " + why + ". Registered species:" + known);
    };
    // collapse white space
    std::string t;
    for (char c : text) {
        if (std::isspace(static_cast<unsigned char>(c))) { if (!t.empty() && t.back() != ' ') t += ' '; }
        else t += c;
    }
    while (!t.empty() && t.back() == ' ') t.pop_back();
    const auto arrow = t.find("->");
    if (arrow == std::string::npos || t.find("->", arrow + 2) != std::string::npos) fail("needs exactly one '->'");
    auto side = [&](std::string s, std::vector<std::pair<int, int>>& list, int& electrons, Real& charge) {
        while (!s.empty() && s.front() == ' ') s.erase(s.begin());
        while (!s.empty() && s.back() == ' ') s.pop_back();
        if (s.empty()) return;
        std::vector<std::string> terms;
        size_t start = 0;
        for (size_t i = 0; i + 2 < s.size() + 1; ++i) {
            if (i + 3 <= s.size() && s.compare(i, 3, " + ") == 0) { terms.push_back(s.substr(start, i - start)); start = i + 3; i += 2; }
        }
        terms.push_back(s.substr(start));
        for (std::string term : terms) {
            int coef = 1;
            const auto sp = term.find(' ');
            if (sp != std::string::npos) {
                const std::string first = term.substr(0, sp);
                if (first.find_first_not_of("0123456789") != std::string::npos) fail("cannot read the term '" + term + "' (a coefficient is an integer followed by a space)");
                coef = std::stoi(first);
                term = term.substr(sp + 1);
                if (coef < 1) fail("the coefficient of '" + term + "' must be >= 1");
            }
            if (term.empty()) fail("empty term");
            const int idx = registry.findSpeciesIndex(term);
            if (idx >= 0) {
                charge += coef * registry.getSpecies(idx).charge_state;
                auto it = std::find_if(list.begin(), list.end(), [&](const std::pair<int, int>& p) { return p.first == idx; });
                if (it != list.end()) it->second += coef; else list.emplace_back(idx, coef);
            } else if (term == "e-" || term == "e") {
                electrons += coef; charge -= coef;
            } else if (term == "photon" || term == "hv") {
                // implicit
            } else {
                fail("unknown species '" + term + "'" + (std::isdigit(static_cast<unsigned char>(term[0])) ? " (a coefficient is written with a space: '2 H')" : ""));
            }
        }
    };
    Reaction r;
    r.name = text;
    r.heat = heat;
    r.electron_energy = electron_energy;
    int e_in = 0, e_out = 0;
    Real q_in = 0.0, q_out = 0.0;
    side(t.substr(0, arrow), r.reactants, e_in, q_in);
    side(t.substr(arrow + 2), r.products, e_out, q_out);
    if ((e_in + e_out) > 0 && std::abs(q_in - q_out) > 1.0e-9) {
        fail("the charge does not balance (" + std::to_string(q_in) + " -> " + std::to_string(q_out) + ", electrons counted as -1)");
    }
    if (r.reactants.empty() && r.products.empty()) fail("has neither reactants nor products");
    for (const auto& [from, to] : inherit) {
        const int a = registry.findSpeciesIndex(from), b = registry.findSpeciesIndex(to);
        if (a < 0 || b < 0) fail("inherit: unknown species '" + (a < 0 ? from : to) + "'");
        r.inherit.emplace_back(a, b);
    }
    return r;
}

/// Ordered list of reactions with start-up validation
class ReactionNetwork {
public:
    /// Adds a reaction and returns its index (the `rxn_id` of ProblemReactionRate)
    int add(Reaction r) {
        m_reactions.push_back(std::move(r));
        return static_cast<int>(m_reactions.size()) - 1;
    }

    /// Adds a reaction written as text (parseReaction: only a parser, the network holds the reactions the problem adds)
    int add(const std::string& text, const SpeciesRegistry& registry, Real heat = 0.0, Real electron_energy = 0.0,
            const std::vector<std::pair<std::string, std::string>>& inherit = {}) {
        return add(parseReaction(text, registry, heat, electron_energy, inherit));
    }

    int size() const { return static_cast<int>(m_reactions.size()); }
    const Reaction& reaction(int i) const { return m_reactions[i]; }

    /// Checks species indices, coefficients, mass balance and the transfer rule (inherit, centre_of_mass) of every reaction;
    /// aborts with a message otherwise
    void validate(const SpeciesRegistry& registry) const {
        const int ns = registry.numSpecies();
        for (int i = 0; i < size(); ++i) {
            const Reaction& r = m_reactions[i];
            const std::string tag = "reaction " + std::to_string(i) + " '" + r.name + "': ";
            if (r.reactants.empty() && r.products.empty()) amrex::Abort(tag + "has neither reactants nor products");
            Real m_in = 0.0, m_out = 0.0;
            for (const auto& [s, nu] : r.reactants) {
                if (s < 0 || s >= ns || nu <= 0) amrex::Abort(tag + "invalid reactant (species index or coefficient)");
                m_in += nu * registry.getSpecies(s).mass;
            }
            for (const auto& [s, nu] : r.products) {
                if (s < 0 || s >= ns || nu <= 0) amrex::Abort(tag + "invalid product (species index or coefficient)");
                m_out += nu * registry.getSpecies(s).mass;
            }
            if (!r.reactants.empty() && !(m_out > 0.0)) {
                amrex::Abort(tag + "the reactants carry momentum and energy but there is no heavy product to receive them");
            }
            if (!r.reactants.empty() && !r.products.empty() &&
                std::abs(m_in - m_out) > 1.0e-3 * m_in) {
                amrex::Abort(tag + "is not mass balanced: sum nu' m = " + std::to_string(m_in) +
                             ", sum nu'' m = " + std::to_string(m_out));
            }
            // inherit: a reactant and a product of the same mass per event; each species at most once
            auto coefficient = [](const std::vector<std::pair<int, int>>& list, int s) {
                for (const auto& [i, nu] : list) { if (i == s) return nu; }
                return 0;
            };
            auto name = [&](int s) { return (s >= 0 && s < ns) ? "'" + registry.getSpecies(s).name + "'" : std::to_string(s); };
            for (size_t k = 0; k < r.inherit.size(); ++k) {
                const auto [a, b] = r.inherit[k];
                const int nu_a = coefficient(r.reactants, a), nu_b = coefficient(r.products, b);
                if (nu_a == 0 || nu_b == 0) {
                    amrex::Abort(tag + "inherit (" + name(a) + ", " + name(b) + "): the first must be a reactant, the second a product");
                }
                for (size_t l = 0; l < k; ++l) {
                    if (r.inherit[l].first == a || r.inherit[l].second == b) {
                        amrex::Abort(tag + "inherit: a reactant or a product appears in two pairs");
                    }
                }
                const Real m_a = nu_a * registry.getSpecies(a).mass, m_b = nu_b * registry.getSpecies(b).mass;
                if (std::abs(m_a - m_b) > 1.0e-3 * m_a) {
                    amrex::Abort(tag + "inherit (" + name(a) + ", " + name(b) + "): the product cannot be made of the particles of the reactant (nu' m = " +
                                 std::to_string(m_a) + ", nu'' m = " + std::to_string(m_b) + ")");
                }
            }
            // the others share by the centre-of-mass rule, which is a choice where two or more reactant species meet two or more
            // product species
            auto inherits = [&](int s, bool reactant) {
                for (const auto& [a, b] : r.inherit) { if ((reactant ? a : b) == s) return true; }
                return false;
            };
            int n_in = 0, n_out = 0;
            Real rest_in = 0.0, rest_out = 0.0;
            for (const auto& [s, nu] : r.reactants) {
                if (!inherits(s, true)) { ++n_in; rest_in += nu * registry.getSpecies(s).mass; }
            }
            for (const auto& [s, nu] : r.products) {
                if (!inherits(s, false)) { ++n_out; rest_out += nu * registry.getSpecies(s).mass; }
            }
            if (rest_in > 0.0 && !(rest_out > 0.0)) {
                amrex::Abort(tag + "the reactants not in inherit carry momentum and energy but no other product receives them");
            }
            if (n_in >= 2 && n_out >= 2 && !r.centre_of_mass) {
                amrex::Abort(tag + "two or more reactant species meet two or more product species, so the transfer of momentum and "
                             "energy is not fixed by conservation and must be stated: list which reactant each product is made of "
                             "(inherit, e.g. {{\"H+\", \"H\"}, {\"H\", \"H+\"}} for charge exchange, whose nuclei keep their velocities "
                             "and temperatures), or set centre_of_mass = true for a rearrangement whose products share the momentum "
                             "and energy of the reactants (ReactionNetwork.H)");
            }
        }
    }

private:
    std::vector<Reaction> m_reactions;
};

} // namespace Tulip

#endif // TULIP_REACTION_NETWORK_H
