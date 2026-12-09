chemistry_slab: a chemistry file in the solver
==============================================

A closed box of gas at rest, irradiated from x = 0 by the star of a chemistry file. Every process comes from the file: any network
of chemistry/ (or any file with the four kinds of blocks and atomic species) runs here unchanged. It checks that a network
integrates in the solver (CVODE, photon transport, collisions, cooling, the hydrodynamics of the heated gas) and that every
element is conserved, and it shows the ionization of the gas behind a growing column.

The set-up
----------

    box                2D, 1 x 10^10 cm along the rays (x) x 6.25 x 10^8 cm (y), 32 x 4 cells; walls at x = 0 and x = L, periodic in y: closed
    gas                at rest, uniform: n_H = 10^8 cm^-3, T = 8000 K; every element in its neutral ground state at the abundances of the deck (abund_<element>, defaults: README of chemistry/), a seed of 10^-8 of it in each other species (NUMERICAL)
    star               the spectrum of the chemistry file at orbit_au = 0.05 au, entering at x = 0
    column of the box  10^18 cm^-2 of H: optically thin near x = 0, thick at x = L for the photons just above 13.6 eV
    electrons          EqualTemperature (the charged fluids carry them), as the templates
    code units         length 10^10 cm, density n_H m_u, velocity 10 km/s (time 10^4 s, temperature 12027 K)
    run                to t = 2 x 10^5 s (code time 20), a plotfile every 2 x 10^4 s

The species, their masses and their elements come from the file (physics.cpp, SlabSetup.H); a deck key abund_<element> is
needed for every element of the file other than H.

Running
-------

    make -j8
    ./tulip --check tulip.params                          # reads the deck and the file, builds the physics
    mpirun -np 2 ./tulip2d.llvm.MPI.ex tulip.params       # the file named in [chemistry] (default: hhe_magnesium_calcium.chem)
    python3 tools/slab_check.py . ../../chemistry/hhe_magnesium_calcium.chem

tools/slab_check.py prints the number of atoms of every element in the box at the first and the last plotfile, and the
fraction of every element in each of its species and the temperature in the first, middle and last cell. With a third argument it
writes the state of the first cell (densities, temperature, column of each species between the cell centre and x = 0) for a
photochemical-equilibrium calculation of the same cell (ChemistryModel::photochemicalEquilibrium).

Results with the three templates (2026-11-20)
---------------------------------------------

Deck as distributed (MC limiter, boundary_slopes = 1; the pressure split and the coupled dissipation on, as by default). Each
file ran to 2 x 10^5 s (about 5200 steps at CFL 0.4, 0.02-0.09 s per step on 2 ranks of a laptop) without a failure, a floor or a
repair. "Run / equilibrium" compares a cell at the end of the run with the photochemical equilibrium of the same cell (its density,
temperature and the column of every species between it and x = 0) computed by ChemistryModel::photochemicalEquilibrium; fractions
of the element.

                                                hhe_deuterium       hhe_carbon_oxygen                       hhe_magnesium_calcium
    ------------------------------------------  ------------------  --------------------------------------  ----------------------------------------
    largest relative change of an element       3 x 10^-14          2 x 10^-14                              1.0 x 10^-14
    temperature of the first cell               9352 K              9366 K                                  8632 K (Mg II, Ca II line cooling)
    H+, first cell: run / equilibrium           0.6964 / 0.6969     0.6968 / 0.6974                         0.6832 / 0.6837
    H+, middle cell (16)                        0.5508 / 0.5509     0.5513 / 0.5514                         0.5375 / 0.5375
    H+, last cell (31)                          0.3713 / 0.3752     0.3717 / 0.3756                         0.3648 / 0.3683
    added elements, first cell                  D+ 0.6983 / 0.6988  C+ 0.8066 / 0.8067; O+ 0.6436 / 0.6442  Mg+ 0.8042 / 0.8043; Ca+ 0.8413 / 0.8414

Every ionization stage that holds at least 10^-3 of its element agrees with its local equilibrium within 0.3 % in the lit half of
the box (cells 0 to 16), the wall cell included. Deeper, the deviation grows smoothly with depth to its largest value at the dark
wall: about 1 % for H+, D+, O+, C2+, Mg2+, Ca2+, 2.2 % for He+ and 4.8 % for the rare He2+. The same runs at
CFL 0.1 give every one of these numbers within 0.01 % (no dependence on the time step), and the deuterium file on 64 cells gives
the same deviation over the same depth: a property of the converged solution in the dark, optically thick half (slowly reacting
and rare stages away from local equilibrium; not a wall layer).

hhe_wasp107b.chem (the H/He network alone with the spectrum of WASP-107, deck key orbit_au = 0.0566) keeps the box hotter
(11 940 K in the first cell) and more ionized: every stage is within 0.02 % of its equilibrium in every cell, both walls
included, and H and He are conserved to 6 x 10^-14.

Wall layers of the earlier runs
-------------------------------

Runs of 2026-11-19 (before the pressure split, without boundary slopes) showed thin layers next to both walls, from -1.8 % in the
first cell to +6.8 % in the last. They had two numerical causes, both now removed:

- Splitting of the pressure forces from the friction. Each species felt its own partial-pressure gradient explicitly in the
  fluid step and the friction with the other species only in the stiff step, so coupled species drifted apart by about nu Deltat / 2
  times their physical drift. The layer at the dark wall was proportional to the time step (+5.0, +2.6, +0.9 % at CFL 0.4, 0.2,
  0.1) and did not change with ten times stronger friction. The pressure split (tulip.pressure_split, on by default) gives every
  species its mass share of the total pressure force in the fluid step and the remainder together with the friction in the stiff
  step: the wall cells are now the same at CFL 0.4, 0.2 and 0.1 within 0.01 %, equal to the limit Deltat -> 0 of the unsplit scheme.
- First-order reconstruction of the wall cell. At a reflecting wall the limiter gave the wall cell a zero slope, so the face
  between it and its neighbour carried a first-order jump of every species density, and the species HLL fluxes interdiffused the
  species there at an acoustic rate. boundary_slopes = 1 (in this deck) gives the wall cell its one-sided slope; without it the
  lit wall cell deviates by -0.3 %.

Both are described in the documentation, chapter "Collisionally Coupled Species".
