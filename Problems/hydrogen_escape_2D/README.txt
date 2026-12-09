hydrogen_escape_2D
==================

Case M0.05 of Gillet, Strugarek & Garcia Munoz (2025, A&A 696, A64) in 2D: a hot Jupiter of 0.05 M_J and 0.55 R_J at 0.045 AU,
whose hydrogen atmosphere is heated and ionized by the XUV radiation of a young Sun-like star and interacts with the stellar
wind, in the frame that corotates with the orbit.

The microphysics is in the chemistry file hydrogen.chem (the user guide, chapter "The TULIP Chemistry File"), named by the
[chemistry] section of the decks: the two species, collisional ionization and recombination, the 20-bin spectrum scaled to the
orbit of the deck (problem.orbit_AU), the H cross sections, the photoelectron fits, the cooling and the H+ - H collisions,
each with its reference. physics.cpp holds the switches of these processes, the code units (ProblemCodeUnits) and the forces
of the rotating frame; HydrogenSetup.H computes the code units, the planet and the wind from the physical keys of the deck.
To switch the secondary ionizations off, use model = none in the [photoelectrons] block; Ly-alpha cooling is a commented-out
[cooling lya] block.

fluids      H+ and H, each with its own velocity, coupled by resonant charge exchange (Schunk & Nagy 2009); the code paper used sigma = 4e-15 cm^2 instead (commented in hydrogen.chem)
----------  -----------------------------------------------------------------------------------------------------------------------------------------------------------
electrons   no electron fluid: the H+ fluid carries its electron (2 thermal particles per proton, p = 2 n k T), one temperature
radiation   20-bin SOLID spectrum of Gillet et al. (2023) entering at x_min; photoelectron heating efficiency and secondary ionizations from their fits (hydrogen.chem)
kinetics    collisional ionization and radiative recombination ([reaction] blocks of hydrogen.chem), with their cooling ([cooling] blocks)
forces      planet (softened point mass), star, centrifugal and Coriolis forces of the rotating frame
planet      immersed body r <= R_p, reset every step: neutral, 1100 K, rho = 0.15 rho0 exp[20 (R_p/r - 1)]
boundaries  stellar wind enters at x = -20 R_p (userdef); the other faces are diode
mesh        [-20, 20]^2 R_p, 1280^2 base cells, levels switched on in time (level_schedule)

Code units: L0 = R_p = 3.85e9 cm, rho0 = 1.326e-10 g cm^-3, v0 = sqrt(G M_p / R_p) = 12.83 km/s, t0 = 3001.5 s
(HydrogenSetup.H, printed at start-up).

Decks: tulip.params (wind pressure 2 n k T_w, max_level = 3) and tulip_wind_pluto_pressure.params (wind pressure n k T_w as
in the PLUTO data of Gillet et al. 2025, max_level = 4). A production run needs a cluster (the run to t = 44 t0 took about
1.6e5 steps); ./tulip --help-params lists every key of the problem.

calculate_mass_loss.py computes the mass-loss rate through circles around the planet (Gillet et al. 2025, Sect. 3.3) from the
plotfiles. hydrogen_escape_2D_ambipolar is the same problem with an evolved electron fluid.

The problem overrides seven solver files (tulip_overrides.txt) to add the deck keys radiation_once_per_step,
radiation_interval and level_schedule.

References
----------

Every work cited in this README and in the source files of the problem (physics, set-up, tools).

- Black, J. H. 1981, Monthly Notices of the Royal Astronomical Society, 197, 553. doi:10.1093/mnras/197.3.553
- Gillet, A., Garcia Munoz, A., & Strugarek, A. 2023, Astronomy & Astrophysics, 680, A33. doi:10.1051/0004-6361/202347066
- Gillet, A., Strugarek, A., & Garcia Munoz, A. 2025, Astronomy & Astrophysics, 696, A64. doi:10.1051/0004-6361/202452559
- Meyer, C. D., Balsara, D. S., & Aslam, T. D. 2014, Journal of Computational Physics, 257, 594. doi:10.1016/j.jcp.2013.08.021
- Mignone, A., et al. 2007, The Astrophysical Journal Supplement Series, 170, 228. doi:10.1086/513316
- Schunk, R. W., & Nagy, A. F. 2009, Ionospheres: Physics, Plasma Physics, and Chemistry, 2nd edn. (Cambridge University Press)
- Tricco, T. S., Price, D. J., & Bate, M. R. 2016, Journal of Computational Physics, 322, 326. doi:10.1016/j.jcp.2016.06.053
