# TULIP

Multi-fluid magnetohydrodynamics engine to model atmospheric escape in exoplanets.

TULIP is a finite-volume code for neutral and/or partially ionized gases made of several species. Each species (a neutral atom, or an ion of
any mass and charge, or in a crude way, even molecules) is its own fluid, with its own density, velocity and temperature. All ions share one magnetic field, and
the fluids can exchange mass, momentum and energy through collisions, chemical reactions and radiation. With a single charged fluid
TULIP condenses an ideal MHD code; with neutral fluids only, it solves the Euler equations (HD).

The code is built on [AMReX](https://amrex-codes.github.io) for the adaptive mesh support and the parallelism, and on
[SUNDIALS](https://computing.llnl.gov/projects/sundials) for the stiff local processes. The code is built upon AMReX, which provides adaptive mesh refinement and parallel computing capabilities, and SUNDIALS, which is used to handle stiff local processes. I designed and developed the code from the ground up, largely with the primary goal of modelling atmospheric escape from magnetised and non-magnetised exoplanets in mind. However, the underlying solver is designed to be generic and modular, allowing it to be adapted and extended to other applications, potentially serving as a general-purpose multi-fluid framework.

## What the code does in a nutshell

**Fluids and field.** Up to 16 fluids by default (more with the build option `MAX_SPECIES`). Every fluid evolves its density,
momentum and hydrodynamic energy:

$$\partial_t \rho_s + \nabla\cdot(\rho_s \mathbf u_s) = S_{\rho,s}$$

$$\partial_t (\rho_s \mathbf u_s) + \nabla\cdot(\rho_s \mathbf u_s \mathbf u_s + p_s \mathbf I) = f_s\,\mathbf J\times\mathbf B + \mathbf S_{m,s}$$

$$\partial_t E_s + \nabla\cdot[(E_s + p_s)\mathbf u_s] = f_s\,\mathbf u_s\cdot(\mathbf J\times\mathbf B) + S_{E,s}$$

where $f_s = Z_s n_s / n_e$ is the share of the Lorentz force that ion species $s$ receives ($f_s = 0$ for neutrals). The field
follows the ideal induction equation with the charge-averaged ion velocity. Ions of different charge-to-mass ratio are tied
together across the field by an implicit gyro coupling step. Divergence errors are cleaned with the GLM method of Dedner et al., and
a static background field can be split off ($\mathbf B = \mathbf B_0 + \mathbf B_1$) for strongly magnetized problems (e.g.,
planetary dipoles).

**Electrons.** Electrons are not a "true" fluid of their own i.e., their density follows from quasi-neutrality, however, their internal-energy can be evolved self consistently. A problem picks one of three electron models: no electron pressure, electrons at the temperature of the ions, or an evolved electron entropy that interacts with the
ions through the ambipolar force.

**Local processes.** These are stiff processes integrated implicitly with CVODE, cell by cell:

- collisions between the fluids (Coulomb, induced dipole, resonant charge exchange, diffusion data, or your own law);
- chemical reaction networks, conserving mass, momentum and energy, with a stated rule for how products share the momentum and
  heat of the reactants;
- photoionization and photoheating by a binned, frequency-dependent stellar spectrum, with photon-conserving ray transport through the adaptive mesh
  and shadows behind immersed bodies;
- optically thin radiative cooling;
- heat exchange between the electrons and the other fluids;
- source terms you write yourself.

**Collisionally coupled fluids.** Fluids that the collisions hold together (a trace ion in a dense gas, the isotopes and the heavy
elements of an escaping atmosphere) drift apart at the rate their friction allows, whatever the time step: the pressure forces and
the source forces of the fluid step act on all fluids of a cell by mass, and the rest of each fluid's force is integrated implicitly
together with the collisions (on by default; user guide, chapter "Collisionally Coupled Species").

**Minor species and cold flows.** Species that are a tiny part of the gas, everywhere (trace species of a parent fluid) or only in
some cells (traces of the cell), move with the gas they belong to, conservatively; a dual-energy scheme keeps the temperature of
cold, hypersonic gas (both optional; user guide, chapter "Trace Species and Dual Energy").

**Geometry.** Gravity and other body forces (rotating frames, with a core Coriolis source), absorbing layers at the domain edges, and immersed bodies of any
shape or size, such as a planet.

**The chemistry file.** The species, reactions, stellar spectrum, cross sections, photoelectron model, cooling and collision laws
of a problem can be written in a plain text file instead of C++. It is a plain text input file and can be used interchangeably between problems.

## Numerical method

- Second-order unsplit Godunov scheme: piecewise-linear reconstruction (van Leer - medium diffusive, minmod - most diffusive or MC - least diffusive limiters), HLL fluxes, SSP-RK2 time stepping.
- Each grid face solves one HLL problem for the plasma as a whole (field, Maxwell stress, magnetic energy) and then another per fluid.
- Stiff sources are Strang split around the hyperbolic step. A conservative total-energy correction keeps the total energy
  exact where it matters (at shocks by default, everywhere with `tulip.energy_correction = all`).
- 1D, 2D and 3D builds. Adaptive mesh refinement, with time subcycling and conservative refluxing (Berger and Colella), or one common
  time step for all levels (`tulip.subcycling = 0`).
- Positivity: the only repair of the state is that of a negative density or a non-positive pressure, after which the species
  receives the temperature of the other species of its cell; nothing is capped.
- MPI parallelism. Optional GPU builds go through AMReX (CUDA, HIP, SYCL); see the user guide for what currently runs on GPUs. This will be extended later.

## Installation

You need a C++20 compiler, gfortran, GNU make, MPI, the AMReX source tree and an installed SUNDIALS (version 6 or 7). CMake is
only needed to build SUNDIALS from source.

Inside the TULIP directory, get AMReX and create a symlink to the sundials library:

```bash
git clone --branch 26.08 https://github.com/AMReX-Codes/amrex.git amrex
ln -s /path/to/sundials/installation sundials     # or: export SUNDIALS_ROOT=/path/to/sundials/installation
```

If you don't have SUNDIALS yet, a package manager works (`brew install sundials` on macOS and then point the symlink to those libs), or you can build it:

```bash
git clone --branch v7.1.1 https://github.com/LLNL/sundials.git sundials-src
cmake -S sundials-src -B sundials-build -DCMAKE_INSTALL_PREFIX=$PWD/sundials \
      -DCMAKE_BUILD_TYPE=Release -DEXAMPLES_ENABLE_C=OFF
cmake --build sundials-build -j 8 && cmake --install sundials-build
```

These are the only two dependencies TULIP has for CPU builds. At compile time, each problem compiles the code together with its required library files that you just installed/pointed to above.

## First test run

```bash
cd Problems/sod
make -j 8
mpirun -np 2 ./tulip tulip.params
```

`./tulip --check tulip.params` reads a deck and builds the physics without running it, and `./tulip --help-params` lists every
run-time key with its default. Unknown keys in a deck will stop the run, so typos don't go unnoticed.

The output is a series of AMReX plotfiles. `postprocessing/tupy.py` is a single Python file (it only needs NumPy) that reads them
at a specified refinement level and over a specified part of the domain:

```python
import glob, tupy
pf = tupy.load(sorted(glob.glob("plt_sod*"))[-1])               # the last plotfile
rho = pf.get("plasma_rho")                                       # finest level, whole domain, as a NumPy array
sub = pf.get("By", level=0, region=[(0.3, 0.7), None])           # part of the domain at the resolution of level 0
```

## Writing your own problem

Copy the template, or let `tools/tulip-new` write one:

```bash
cp -r Problems/template_problem Problems/my_problem
# or
tools/tulip-new my_problem --dim 2 --species H+:1:1,H:1:0
```

A problem in TULIP is a small directory:

- `GNUmakefile`: dimension and build options;
- `physics.cpp`: the species, the processes that are switched on, the electron model, the `[problem]` keys of the deck and the
  physics hooks;
- `icbc.cpp`: initial state, boundaries, immersed bodies and refinement criteria;
- `tulip.params`: the input deck;
- optionally a chemistry file, `Config.H`, and any additional `.cpp` or `.H` files that the user needs, which are compiled automatically.

Every existing process has to be switched on explicitly in `physics.cpp`. If a process is on and its hook is missing, the run stops at
start-up and prints the signature you need to write. `tools/tulip-new` writes every optional feature as commented blocks
(collisions, cooling, reactions, photoionization, the electron models, bodies, body forces, custom sources and engines) for now; you
uncomment the ones you need.

To change a core file for one problem only, `tools/tulip-override <core file> <problem directory>` copies it into the problem and
records its version; every build lists the overrides and warns if the original has changed since.

## Tests

- `tests/run_unit_tests.sh` builds and runs the unit tests (state conversions, the split formulation against a single-fluid
  HLL solver, ray transport on AMR hierarchies, the photoionization engine, the electron models, the chemistry file, the hook
  checks and the parameter handling). This is useful to check when adding new functionalities to the code.
- `tests/check_decks.sh` reads every deck of every included problem with `tulip --check`.
- `tests/regression/run_regression.sh` runs short versions of eight 2D problems with two versions of the code and compares the
  plotfiles byte for byte (with the pressure split and the coupled dissipation switched off, as when its references were made).
  This is useful for example when changing the core source files.
- `tests/scaffold/run_scaffold_tests.sh` builds and runs the problems that `tools/tulip-new` generates, one feature at a time.
- `tests/verify_electron_model.py` checks the electron models against their expected physical behaviour, using
  `Problems/electron_test`.

## Documentation

The user guide, [`docs/tulip_user_guide.pdf`](docs/tulip_user_guide.pdf), covers installation, a quick start, setting up a
problem and the hook interface, the run-time parameters, the physical model, the physics modules, the chemistry file, the
numerical methods, the output, the example problems and the tests. To rebuild it: `cd docs && latexmk -pdf tulip_user_guide.tex`.

## Repository layout

```
src/              the solver (Core, Numerics, Physics)
Problems/         example problems, research set-ups and template_problem
make/             build system (Tulip.mak)
tools/            tulip-new, tulip-override
tests/            unit, deck, regression and scaffold tests
postprocessing/   tupy.py
docs/             user guide (LaTeX sources and PDF)
main.cpp          program entry point
```

## References

The methods above and their sources. `src/REFERENCES.txt` gives the full list with the file that implements each method, and
the user guide cites every source where it is used for an interested reader to dive deeper.

- AMR framework, parallelism, I/O (AMReX): Zhang et al. 2019; Zhang et al. 2021
- Stiff integration (SUNDIALS CVODE): Hindmarsh et al. 2005; Gardner et al. 2022
- Adaptive mesh refinement, subcycling, refluxing: Berger & Oliger 1984; Berger & Colella 1989
- HLL fluxes and their signal speeds: Harten et al. 1983; Davis 1988; Einfeldt et al. 1991
- Piecewise-linear reconstruction and limiters: van Leer 1974, 1977, 1979; Roe 1986
- SSP-RK2 time integration: Shu & Osher 1988; Gottlieb et al. 2001
- Strang splitting of the stiff sources: Strang 1968
- GLM divergence cleaning: Dedner et al. 2002; Mignone & Tzeferacos 2010
- Background field splitting: Tanaka 1994; Powell et al. 1999
- Multi-ion MHD with massless electrons: Glocer et al. 2009; Tóth et al. 2012
- Collisions between drifting Maxwellians: Burgers 1969; Schunk & Nagy 2009
- Electron entropy: Ressler et al. 2015
- Photon-conserving radiative transfer: Abel et al. 1999; Mellema et al. 2006
- Immersed bodies: Mittal & Iaccarino 2005
- Absorbing layers: Israeli & Orszag 1981; Colonius 2004
- RKL2 super time stepping: Meyer et al. 2014

<details>
<summary>Full references</summary>

- Abel, T., Norman, M. L., & Madau, P. 1999, The Astrophysical Journal, 523, 66. [doi:10.1086/307739](https://doi.org/10.1086/307739)
- Berger, M. J., & Oliger, J. 1984, Journal of Computational Physics, 53, 484. [doi:10.1016/0021-9991(84)90073-1](https://doi.org/10.1016/0021-9991(84)90073-1)
- Berger, M. J., & Colella, P. 1989, Journal of Computational Physics, 82, 64. [doi:10.1016/0021-9991(89)90035-1](https://doi.org/10.1016/0021-9991(89)90035-1)
- Burgers, J. M. 1969, Flow Equations for Composite Gases (Academic Press)
- Colonius, T. 2004, Annual Review of Fluid Mechanics, 36, 315. [doi:10.1146/annurev.fluid.36.050802.121930](https://doi.org/10.1146/annurev.fluid.36.050802.121930)
- Davis, S. F. 1988, SIAM Journal on Scientific and Statistical Computing, 9, 445. [doi:10.1137/0909030](https://doi.org/10.1137/0909030)
- Dedner, A., et al. 2002, Journal of Computational Physics, 175, 645. [doi:10.1006/jcph.2001.6961](https://doi.org/10.1006/jcph.2001.6961)
- Einfeldt, B., et al. 1991, Journal of Computational Physics, 92, 273. [doi:10.1016/0021-9991(91)90211-3](https://doi.org/10.1016/0021-9991(91)90211-3)
- Gardner, D. J., et al. 2022, ACM Transactions on Mathematical Software, 48, 31. [doi:10.1145/3539801](https://doi.org/10.1145/3539801)
- Glocer, A., et al. 2009, Journal of Geophysical Research, 114, A12203. [doi:10.1029/2009JA014418](https://doi.org/10.1029/2009JA014418)
- Gottlieb, S., Shu, C., & Tadmor, E. 2001, SIAM Review, 43, 89. [doi:10.1137/s003614450036757x](https://doi.org/10.1137/s003614450036757x)
- Harten, A., Lax, P. D., & van Leer, B. 1983, SIAM Review, 25, 35. [doi:10.1137/1025002](https://doi.org/10.1137/1025002)
- Hindmarsh, A. C., et al. 2005, ACM Transactions on Mathematical Software, 31, 363. [doi:10.1145/1089014.1089020](https://doi.org/10.1145/1089014.1089020)
- Israeli, M., & Orszag, S. A. 1981, Journal of Computational Physics, 41, 115. [doi:10.1016/0021-9991(81)90082-6](https://doi.org/10.1016/0021-9991(81)90082-6)
- Mellema, G., et al. 2006, New Astronomy, 11, 374. [doi:10.1016/j.newast.2005.09.004](https://doi.org/10.1016/j.newast.2005.09.004)
- Meyer, C. D., Balsara, D. S., & Aslam, T. D. 2014, Journal of Computational Physics, 257, 594. [doi:10.1016/j.jcp.2013.08.021](https://doi.org/10.1016/j.jcp.2013.08.021)
- Mignone, A., & Tzeferacos, P. 2010, Journal of Computational Physics, 229, 2117. [doi:10.1016/j.jcp.2009.11.026](https://doi.org/10.1016/j.jcp.2009.11.026)
- Mittal, R., & Iaccarino, G. 2005, Annual Review of Fluid Mechanics, 37, 239. [doi:10.1146/annurev.fluid.37.061903.175743](https://doi.org/10.1146/annurev.fluid.37.061903.175743)
- Powell, K. G., et al. 1999, Journal of Computational Physics, 154, 284. [doi:10.1006/jcph.1999.6299](https://doi.org/10.1006/jcph.1999.6299)
- Ressler, S. M., et al. 2015, Monthly Notices of the Royal Astronomical Society, 454, 1848. [doi:10.1093/mnras/stv2084](https://doi.org/10.1093/mnras/stv2084)
- Roe, P. L. 1986, Annual Review of Fluid Mechanics, 18, 337. [doi:10.1146/annurev.fl.18.010186.002005](https://doi.org/10.1146/annurev.fl.18.010186.002005)
- Schunk, R. W., & Nagy, A. F. 2009, Ionospheres: Physics, Plasma Physics, and Chemistry, 2nd edn. (Cambridge University Press)
- Shu, C., & Osher, S. 1988, Journal of Computational Physics, 77, 439. [doi:10.1016/0021-9991(88)90177-5](https://doi.org/10.1016/0021-9991(88)90177-5)
- Strang, G. 1968, SIAM Journal on Numerical Analysis, 5, 506. [doi:10.1137/0705041](https://doi.org/10.1137/0705041)
- Tanaka, T. 1994, Journal of Computational Physics, 111, 381. [doi:10.1006/jcph.1994.1071](https://doi.org/10.1006/jcph.1994.1071)
- Tóth, G., et al. 2012, Journal of Computational Physics, 231, 870. [doi:10.1016/j.jcp.2011.02.006](https://doi.org/10.1016/j.jcp.2011.02.006)
- van Leer, B. 1974, Journal of Computational Physics, 14, 361. [doi:10.1016/0021-9991(74)90019-9](https://doi.org/10.1016/0021-9991(74)90019-9)
- van Leer, B. 1977, Journal of Computational Physics, 23, 276. [doi:10.1016/0021-9991(77)90095-x](https://doi.org/10.1016/0021-9991(77)90095-x)
- van Leer, B. 1979, Journal of Computational Physics, 32, 101. [doi:10.1016/0021-9991(79)90145-1](https://doi.org/10.1016/0021-9991(79)90145-1)
- Zhang, W., et al. 2019, Journal of Open Source Software, 4, 1370. [doi:10.21105/joss.01370](https://doi.org/10.21105/joss.01370)
- Zhang, W., et al. 2021, International Journal of High Performance Computing Applications, 35, 508. [doi:10.1177/10943420211022811](https://doi.org/10.1177/10943420211022811)

</details>

## Citing

If TULIP is useful for your work, please cite the code paper (see `CITATION.cff`, at the initial release, this will probably be incomplete as the paper will be under review), as well as AMReX and SUNDIALS.

## License

BSD 3-Clause, see `LICENSE`.
