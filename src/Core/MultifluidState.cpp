/**
 * @file MultifluidState.cpp
 * @brief Implementation of MultifluidState level allocation and conserved/primitive state transformations.
 */

#include "src/Core/MultifluidState.H"
#include "src/Core/ProblemInterface.H"

namespace Tulip {

void MultifluidState::init(const SpeciesRegistry& registry, int max_level) {
    m_registry = registry;
    resizeLevels(max_level + 1);
}

void MultifluidState::resizeLevels(int num_levels) {
    m_species_cons.resize(num_levels);
    m_mag_field.resize(num_levels);
    m_electron_entropy.resize(num_levels);
}

void MultifluidState::allocateLevelData(int lev, const amrex::BoxArray& ba, const amrex::DistributionMapping& dm, int nghost) {
    int num_sp = m_registry.numSpecies();
    m_species_cons[lev].resize(num_sp);

    // Allocate 6-component MultiFabs (\rho, \rho u_x, \rho u_y, \rho u_z, E, e) for each species
    for (int s = 0; s < num_sp; ++s) {
        m_species_cons[lev][s].define(ba, dm, NUM_FLUID_VARS, nghost);
        m_species_cons[lev][s].setVal(0.0);
    }

    // Allocate 4-component MultiFab (Bx, By, Bz, \psi) for Dedner GLM magnetic field
    m_mag_field[lev].define(ba, dm, NUM_MAG_VARS, nghost);
    m_mag_field[lev].setVal(0.0);

    // Allocate the 1-component MultiFab (S_e) of the electron entropy density if the electron model is `evolved`
    if (m_has_electrons) {
        m_electron_entropy[lev].define(ba, dm, 1, nghost);
        m_electron_entropy[lev].setVal(0.0);
    }
}

void MultifluidState::clearLevelData(int lev) {
    if (lev < static_cast<int>(m_species_cons.size())) {
        for (auto& mf : m_species_cons[lev]) {
            mf.clear();
        }
        m_species_cons[lev].clear();
        m_mag_field[lev].clear();
        if (m_has_electrons && lev < static_cast<int>(m_electron_entropy.size())) {
            m_electron_entropy[lev].clear();
        }
    }
}

AMREX_GPU_HOST_DEVICE
SpeciesPrimitiveState MultifluidState::conservedToPrimitive(
    const SpeciesConservedState& cons,
    const EquationOfState& eos) {
    
    SpeciesPrimitiveState prim;
    
    // 1. If species is absent (zero or negative density), set zero state without division by zero
    if (cons.rho <= 0.0) {
        prim.rho = 0.0;
        prim.vx = 0.0;
        prim.vy = 0.0;
        prim.vz = 0.0;
        prim.pressure = 0.0;
        return prim;
    }

    // Set primitive mass density directly from conserved density
    prim.rho = cons.rho;

    Real inv_rho = 1.0 / prim.rho;

    // Fluid velocity components u = m / rho
    prim.vx = cons.mx * inv_rho;
    prim.vy = cons.my * inv_rho;
    prim.vz = cons.mz * inv_rho;
    // Kinetic energy density E_kin = 0.5 * rho * u^2
    Real kinetic_energy = 0.5 * prim.rho * (prim.vx * prim.vx + prim.vy * prim.vy + prim.vz * prim.vz);
    
    // Subtract the kinetic energy density from the species energy E to isolate the thermal internal energy e (dual energy: the
    // advanced internal energy where E - rho u^2 / 2 is round-off, thermalEnergy in Floors.H)
    Real internal_energy = thermalEnergy(cons.energy, kinetic_energy, cons.eint, cons.dual_select);

    // Compute pressure p from internal energy density using species Equation of State
    prim.pressure = eos.pressure(prim.rho, internal_energy);
    
    // Positivity repair of the inversion (see Floors.H): a non-positive pressure of a cell with
    // positive density is replaced by the global positivity floor
    prim.pressure = repairPressure(prim.pressure);

    return prim;
}

AMREX_GPU_HOST_DEVICE
SpeciesConservedState MultifluidState::primitiveToConserved(
    const SpeciesPrimitiveState& prim,
    const EquationOfState& eos) {
    
    SpeciesConservedState cons;
    
    // 1. Handle absent species (zero density)
    if (prim.rho <= 0.0) {
        cons.rho = 0.0;
        cons.mx = 0.0;
        cons.my = 0.0;
        cons.mz = 0.0;
        cons.energy = 0.0;
        cons.eint = 0.0;
        return cons;
    }

    // 2. Copy density
    cons.rho = prim.rho;
    
    // Momentum densities m = rho * u
    cons.mx = prim.rho * prim.vx;
    cons.my = prim.rho * prim.vy;
    cons.mz = prim.rho * prim.vz;
    // Physical fluid kinetic energy density
    Real kinetic_energy = 0.5 * prim.rho * (prim.vx * prim.vx + prim.vy * prim.vy + prim.vz * prim.vz);

    // Calculate internal energy density from pressure using EOS
    Real internal_energy = eos.internalEnergyDensity(prim.rho, prim.pressure);

    // Total species energy: E = e_int + E_kin
    cons.energy = internal_energy + kinetic_energy;
    cons.eint = internal_energy;

    return cons;
}

} // namespace Tulip

