#ifndef TULIP_CHEMISTRY_FILE_H
#define TULIP_CHEMISTRY_FILE_H
#pragma once
/**
 * @file ChemistryFile.H
 * @brief Reader of the TULIP chemistry file, format 2 (user guide, chapter "The TULIP Chemistry File"). The reader turns the text
 *        into the tables below, in PHYSICAL units (u, eV, K, CGS), with every record's reference and line number; it checks the
 *        syntax, the names, the balance of every reaction and the presence of the references. ChemistryModel converts the tables
 *        to code units and evaluates them.
 */
#include "src/Physics/Chemistry/ChemistryLaws.H"
#include <array>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace Tulip {
struct ProblemParams;

namespace Chem {

/// A law as read from the file (physical units), before it is turned into a RateLaw / CollisionLaw
struct LawText {
    std::string name;                       ///< law name as written (upper case)
    std::vector<double> p;                  ///< parameters
    std::string expr;                       ///< PARSER: expression; ONSPOT: parent reaction; BINNED (cross_section = TABLE): column
};

struct SpeciesData {
    std::string name;
    double mass_u{0.0}, Z{0.0}, gamma{0.0};
    std::map<std::string, int> elements;    ///< composition, e.g. {H: 1}
    double level_eV{0.0};
    double alpha{0.0};                      ///< polarizability [cm^3]
    double thermal{1.0};                    ///< thermal particles per heavy particle
    std::string trace;                      ///< name of the parent fluid if the species is a trace of it (key `trace`); empty: a full fluid
    std::string ref;
    int line{0};
};

enum class TempMode : int { Te = 0, Pair, Mix, Species, None };

struct ReactionData {
    std::string name, equation;             ///< equation with "->" (the syntax of parseReaction)
    std::vector<std::pair<int, int>> reactants, products;   ///< (species index, coefficient)
    int electrons_in{0}, electrons_out{0};
    LawText law;
    std::vector<LawText> times;
    double clamp_min{0.0}, clamp_max{0.0};
    double upsilon[5]{0.0, 0.0, 0.0, 0.0, 0.0};   ///< EXCITATION: kind (0 const, 1 biexp), parameters
    TempMode temp{TempMode::Te};
    int temp_species{-1};
    double heat_eV{0.0};
    std::vector<int> heat_to;
    bool has_eenergy{false};
    double eenergy_eV{0.0};
    std::vector<std::pair<std::string, std::string>> inherit;
    bool centre_of_mass{false};
    bool has_photon{false};
    double photon_eV{0.0};
    int onspot_parent{-1};                  ///< ONSPOT: index of the parent reaction
    double onspot_sigma{0.0};               ///< ONSPOT: cross section of the absorber at the energy of the parent's photon [cm^2]
    std::string ref;
    int line{0};
};

struct BinData { std::string name; double E_eV{0.0}; double flux{0.0}; std::string ref; int line{0}; };   ///< flux [erg cm^-2 s^-1] at the planet

struct AbsorberData {
    int parent{-1}, child{-1};
    double threshold_eV{0.0};
    LawText law;
    std::vector<double> sigma;              ///< [cm^2] per bin (filled after the spectrum is known)
    std::string ref;
    int line{0};
};

struct PhotoelectronData {
    bool table{false};                      ///< MODEL TABLE (false: MODEL NONE)
    std::vector<std::array<double, 4>> eta; ///< a1..a4 per bin
    std::vector<std::array<double, 4>> phi; ///< b1..b4 per bin
    double xe_min{0.0}, xe_max{1.0};
    double eta_min{0.0}, eta_max{1.0};
    double fully_ionized{2.0};              ///< x_e >= this: eta = 1, Phi = 0 (2: never)
    bool energy_budget{true};
    std::string ref;
};

struct CoolingTermData {
    std::string name;
    LawText law;
    std::vector<LawText> times;
    double clamp_min{0.0}, clamp_max{0.0};
    TempMode temp{TempMode::Te};
    int temp_species{-1};
    std::vector<std::vector<std::pair<int, double>>> factors;   ///< each factor: sum of coef * n (index -1: electrons)
    double kt_factor{0.0};                  ///< KT /f/: multiplies by f k_B T (0: none)
    std::string ref;
    int line{0};
};

struct CollisionPairData { int s1{-1}, s2{-1}; LawText law; double scale{1.0}, tmax{0.0}; std::string ref; int line{0}; };

struct CollisionData {
    LawText def_ii, def_in, def_nn;         ///< DEFAULT laws (name empty: NONE)
    double scale_ii{1.0}, scale_in{1.0}, scale_nn{1.0}, tmax_ii{0.0}, tmax_in{0.0}, tmax_nn{0.0};
    std::vector<CollisionPairData> pairs;
    double tmin{0.0};
};

struct ElectronCollisionData {
    LawText def_ion;                        ///< DEFAULT ION law (COULOMB or empty)
    std::vector<std::pair<int, LawText>> species;
    std::vector<std::string> refs;
};

struct TableData {
    std::string name, ref;
    std::vector<std::string> columns;
    std::vector<std::vector<double>> rows;
    int line{0};
};

/// Everything a chemistry file holds, in physical units
struct ChemistryData {
    std::string path, title, source;
    int format{0};
    std::map<std::string, double> constants;
    std::vector<SpeciesData> species;
    std::vector<ReactionData> reactions;
    double distance{0.0};
    std::vector<BinData> bins;
    std::vector<AbsorberData> absorbers;
    PhotoelectronData photoelectrons;
    std::vector<CoolingTermData> cooling;
    CollisionData collisions;
    ElectronCollisionData electron_collisions;
    std::vector<TableData> tables;
    std::map<std::string, int> block_line;  ///< blocks present (upper-case keyword) and their line

    bool has(const std::string& block) const { return block_line.count(block) > 0; }
    int speciesIndex(const std::string& name) const;
    const TableData* table(const std::string& name) const;
};

/// The predefined constants of a chemistry file (CGS)
const std::map<std::string, double>& predefinedConstants();

/// Reads and checks a chemistry file. `params`: the problem parameters (expressions may use problem.<key>). Stops the run with
/// the file name and the line on any error.
ChemistryData readChemistryFile(const std::string& path, const ProblemParams& params);

} // namespace Chem
} // namespace Tulip

#endif // TULIP_CHEMISTRY_FILE_H
