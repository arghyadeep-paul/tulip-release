hydrogen_escape_2D_ambipolar
============================

hydrogen_escape_2D (Gillet, Strugarek & Garcia Munoz 2025, case M0.05, 2D rotating frame) with the electrons evolved and the
ambipolar force -grad p_e on. Same planet base, star, wind, photochemistry, grid and refinement as hydrogen_escape_2D; only the
electron treatment differs.

The microphysics (species, reactions, the 20-bin spectrum, photoionization, photoelectrons, cooling, collisions and electron
collisions, each with its reference) is in the chemistry file hydrogen_ambipolar.chem (the user guide, chapter "The TULIP Chemistry
File"), named by the [chemistry] section of the decks; physics.cpp holds the switches, the code units (ProblemCodeUnits)
and the forces of the rotating frame.

                                     hydrogen_escape_2D                      hydrogen_escape_2D_ambipolar
-----------------------------------  --------------------------------------  -----------------------------------------------------------------------------------------------
config.electron_model                None (one gas, one T)                   Evolved, gamma_e = 5/3 (physics.cpp)
H+ thermal particles                 2 (proton + its electron, p = 2 n k T)  1 (ion pressure p_i = n_i k T_i; p_e = n_e k T_e added by the code)
wind pressure                        wind_pressure_factor * rho T_w on H+    same total, split equally: p_i = p_e = (factor/2) rho T_w (T_e = T_i)
temperature of kinetics and cooling  gas T                                   electron temperature T_e (TEMP /TE/ of the reactions and cooling terms)
photo-heating, cooling               gas                                     electrons (default routing for evolved electrons)
electron - heavy heat exchange       none                                    e-H+ Coulomb, e-H elastic ([electron_collisions], [electron_collision H] of hydrogen_ambipolar.chem, sources cited there)
ambipolar force                      none                                    on, automatically (evolved electrons and >= 2 species: AmbipolarSplitSource)
planet interior                      neutral, 1100 K                         neutral, 1100 K, electrons at 1100 K (obs.has_T_e)

The initial state and the boundaries give the electrons the temperature of the ions (defaults of ProblemInitElectronTemperature
and ProblemUserBoundaryElectronTemperature). Build and run as hydrogen_escape_2D: make -j6, mpirun -np N ./tulip2d.llvm.MPI.ex tulip.params.

Decks: tulip.params (wind_pressure_factor 2, stop 120; compare with ../hydrogen_escape_2D/tulip.params) and
tulip_wind_pluto_pressure.params (factor 1, stop 250; compare with ../hydrogen_escape_2D/tulip_wind_pluto_pressure.params).

Domain and resolution of the PLUTO run (pluto_match = 1, icbc.cpp): [-20, 20]^2, base cell 0.03125 (1280^2), max_level = 3
(finest 0.0039; PLUTO's 0.002 near the planet would need a 4th level), every cell refined to the power of 2 nearest PLUTO's cell
on the axis at its radius (pluto_match_tol = 1.41): 0.0039 up to r = 3.7 Rp, 0.0078 up to 8.0, 0.0156 up to 16. The photon
transport is solved at every coarse step (radiation_once_per_step = 1). level_schedule = 0 0 15 1 35 2 42 3 switches the levels
on in time and stop_time = 50. hydrogen_escape_2D has the same. Compiles; not run at this resolution.

Local copies of seven core files (main.cpp, which must be copied because it finds the core header of the solver class first, and
six more; tulip_overrides.txt; same set as ../hydrogen_escape_2D) add the deck keys radiation_once_per_step, radiation_interval,
and level_schedule.

Tests: run to t = 44 t0 with the constant H+ - H cross section of the code paper (4e-15 cm^2). Averaged over t = 36-44 t0 the
mass-loss rate through the annulus is 4.42e10 g/s against 4.44e10 g/s for hydrogen_escape_2D, and the mass of the atmosphere is the
same to 0.03 %. The shocked stellar wind has T_e = 1.7e6 K and T_i = 2.9e6 K (2.3e6 K for the one temperature of
hydrogen_escape_2D); the bow shock lies 4 % farther out at the sub-stellar point (9.04 against 8.68 R_p) and the tail holds 16 % less
mass. CFL 0.4, as in hydrogen_escape_2D; lower it if trace ions meet a strong ambipolar field (see the user guide, chapter "The Physical Model", section "Electrons").

References
----------

Every work cited in this README and in the source files of the problem (physics, set-up, tools).

- Black, J. H. 1981, Monthly Notices of the Royal Astronomical Society, 197, 553. doi:10.1093/mnras/197.3.553
- Burgers, J. M. 1969, Flow Equations for Composite Gases (Academic Press)
- Draine, B. T., Roberge, W. G., & Dalgarno, A. 1983, The Astrophysical Journal, 264, 485. doi:10.1086/160617
- Gericke, D. O., Murillo, M. S., & Schlanges, M. 2002, Physical Review E, 65, 036418. doi:10.1103/physreve.65.036418
- Gillet, A., Garcia Munoz, A., & Strugarek, A. 2023, Astronomy & Astrophysics, 680, A33. doi:10.1051/0004-6361/202347066
- Gillet, A., Strugarek, A., & Garcia Munoz, A. 2025, Astronomy & Astrophysics, 696, A64. doi:10.1051/0004-6361/202452559
- Meyer, C. D., Balsara, D. S., & Aslam, T. D. 2014, Journal of Computational Physics, 257, 594. doi:10.1016/j.jcp.2013.08.021
- Mignone, A., et al. 2007, The Astrophysical Journal Supplement Series, 170, 228. doi:10.1086/513316
- Pinto, C., & Galli, D. 2008, Astronomy & Astrophysics, 484, 17. doi:10.1051/0004-6361:20078819
- Richardson, A. S. 2019, 2019 NRL Plasma Formulary (Naval Research Laboratory)
- Schunk, R. W., & Nagy, A. F. 2009, Ionospheres: Physics, Plasma Physics, and Chemistry, 2nd edn. (Cambridge University Press)
- Tricco, T. S., Price, D. J., & Bate, M. R. 2016, Journal of Computational Physics, 322, 326. doi:10.1016/j.jcp.2016.06.053
