/**
 * @file test_reaction_parser.cpp
 * @brief parseReaction (ReactionNetwork.H): the text of a reaction becomes a Reaction. The parser holds no reactions.
 *
 *  1. Reactants, products, coefficients and repeated species; species names that contain '+'.
 *  2. Electrons and photons are accepted and not stored; a listed electron must balance the charge.
 *  3. Heat and electron energy are passed on; the network gives the index; a network of parsed and hand-made reactions validates.
 *  4. The transfer rule: inherit pairs by name, the centre-of-mass rule stated for a rearrangement.
 * The rejections (unknown species, no arrow, bad coefficient, charge imbalance; a reaction whose transfer is not fixed by
 * conservation and not stated; inherit with an unknown species, the wrong side, unequal masses or a species twice) end in
 * amrex::Abort and are exercised with `test_reaction_parser --reject <case>` by tests/run_unit_tests.sh.
 */

#include <AMReX.H>

#include "src/Core/SpeciesRegistry.H"
#include "src/Physics/EOS/IdealGasEOS.H"
#include "src/Physics/Sources/ReactionNetwork.H"

#include <iostream>

using namespace Tulip;

static int g_failed = 0;
#define CHECK(cond, msg) do { if (!(cond)) { std::cerr << "  [FAIL] " << msg << " (line " << __LINE__ << ")\n"; ++g_failed; } } while (0)

static SpeciesRegistry makeRegistry() {
    SpeciesRegistry reg;
    auto eos = std::make_shared<IdealGasEOS>(5.0 / 3.0);
    reg.addSpecies(Species(0, "H+",   1.0, 1.0, true,  eos));
    reg.addSpecies(Species(1, "H",    1.0, 0.0, false, eos));
    reg.addSpecies(Species(2, "He",   4.0, 0.0, false, eos));
    reg.addSpecies(Species(3, "He+",  4.0, 1.0, true,  eos));
    reg.addSpecies(Species(4, "He++", 4.0, 2.0, true,  eos));
    reg.addSpecies(Species(5, "H2",   2.0, 0.0, false, eos));
    return reg;
}

int main(int argc, char* argv[]) {
    amrex::Initialize(argc, argv);
    const SpeciesRegistry reg = makeRegistry();
    if (argc > 2 && std::string(argv[1]) == "--reject") {
        const std::string c = argv[2];
        if (c == "unknown") parseReaction("H + Xe -> H+", reg);
        if (c == "arrow") parseReaction("H + He", reg);
        if (c == "coefficient") parseReaction("0 H -> H2", reg);
        if (c == "charge") parseReaction("He+ + e- -> He++", reg);
        if (c == "term") parseReaction("2H -> H2", reg);
        ReactionNetwork net;
        if (c == "ambiguous") net.add("He+ + H -> He + H+", reg);
        if (c == "inherit_unknown") parseReaction("He+ + H -> He + H+", reg, 0.0, 0.0, {{"He+", "Xe"}});
        if (c == "inherit_side") net.add("He+ + H -> He + H+", reg, 0.0, 0.0, {{"He", "He+"}, {"H", "H+"}});
        if (c == "inherit_mass") net.add("He+ + H -> He + H+", reg, 0.0, 0.0, {{"He+", "H+"}, {"H", "He"}});
        if (c == "inherit_twice") net.add("He+ + H -> He + H+", reg, 0.0, 0.0, {{"He+", "He"}, {"He+", "He"}});
        net.validate(reg);
        std::cout << "NOT REJECTED\n";
        amrex::Finalize();
        return 0;
    }
    {
        // 1. charge exchange: names with '+', no electrons
        Reaction r = parseReaction("He+ + H -> He + H+", reg);
        CHECK(r.reactants.size() == 2 && r.reactants[0] == std::make_pair(3, 1) && r.reactants[1] == std::make_pair(1, 1), "reactants of charge exchange");
        CHECK(r.products.size() == 2 && r.products[0] == std::make_pair(2, 1) && r.products[1] == std::make_pair(0, 1), "products of charge exchange");

        // coefficients and repeated species; extra white space
        r = parseReaction("  2 H   ->  H2 ", reg);
        CHECK(r.reactants.size() == 1 && r.reactants[0] == std::make_pair(1, 2) && r.products.size() == 1 && r.products[0] == std::make_pair(5, 1), "2 H -> H2");
        r = parseReaction("H + H -> H2", reg);
        CHECK(r.reactants.size() == 1 && r.reactants[0] == std::make_pair(1, 2), "a repeated species is merged");

        // 2. electrons: recombination, ionization (impact), implicit electron
        r = parseReaction("H+ + e- -> H", reg);
        CHECK(r.reactants.size() == 1 && r.reactants[0].first == 0 && r.products.size() == 1 && r.products[0].first == 1, "recombination: the electron is not stored");
        r = parseReaction("H + e -> H+ + 2 e-", reg);
        CHECK(r.reactants.size() == 1 && r.products.size() == 1 && r.products[0].first == 0, "impact ionization");
        r = parseReaction("H -> H+", reg);
        CHECK(r.reactants.size() == 1 && r.products.size() == 1, "implicit electron: no charge check");
        r = parseReaction("He+ + e- -> He + photon", reg);
        CHECK(r.products.size() == 1 && r.products[0].first == 2, "photon is ignored");

        // 3. heat, electron energy, the network
        ReactionNetwork net;
        const int a = net.add("He+ + H -> He + H+", reg, 0.25, -0.5, {{"He+", "He"}, {"H", "H+"}});
        Reaction manual;
        manual.name = "H + H -> H2 (by hand)";
        manual.reactants = {{1, 2}};
        manual.products = {{5, 1}};
        const int b = net.add(manual);
        const int c = net.add("H+ + e- -> H", reg);
        CHECK(a == 0 && b == 1 && c == 2 && net.size() == 3, "indices follow the order of add");
        CHECK(net.reaction(0).heat == 0.25 && net.reaction(0).electron_energy == -0.5, "heat and electron energy are kept");
        CHECK(net.reaction(0).name == "He+ + H -> He + H+", "the text is the name");
        net.validate(reg);   // mass balance and transfer rule of the parsed reactions (aborts otherwise)

        // 4. transfer rule: inherit by name (charge transfer: He+ becomes He, H becomes H+); the centre-of-mass rule stated
        CHECK(net.reaction(0).inherit.size() == 2 && net.reaction(0).inherit[0] == std::make_pair(3, 2) &&
              net.reaction(0).inherit[1] == std::make_pair(1, 0) && !net.reaction(0).centre_of_mass, "inherit pairs by species index");
        CHECK(net.reaction(1).inherit.empty() && net.reaction(2).inherit.empty(), "one reactant or one product species: no rule needed");
        Reaction rearrange = parseReaction("H2 + H+ -> 2 H + H+", reg);
        rearrange.centre_of_mass = true;
        net.add(rearrange);
        net.add("H2 + H+ -> 2 H + H+", reg, 0.0, 0.0, {{"H2", "H"}, {"H+", "H+"}});   // 2 H from H2, the proton unchanged
        net.validate(reg);
        CHECK(net.size() == 5 && net.reaction(4).inherit[0] == std::make_pair(5, 1), "a pair of unequal coefficients and equal mass (H2 -> 2 H)");
    }
    amrex::Finalize();
    if (g_failed == 0) std::cout << "test_reaction_parser: all checks passed\n";
    return g_failed == 0 ? 0 : 1;
}
