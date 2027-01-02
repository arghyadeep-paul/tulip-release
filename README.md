# TULIP

Multi-fluid magnetohydrodynamics engine to model atmospheric escape in exoplanets.

TULIP is a finite-volume code for neutral and/or partially ionized gases made of several species. Each species (a neutral atom, or an ion of
any mass and charge, or in some cases, even molecules) is its own fluid, with its own density, velocity and temperature. All ions share one magnetic field, and
the fluids can exchange mass, momentum and energy through collisions, chemical reactions and radiation. With a single charged fluid
TULIP condenses to an ideal MHD code; with neutral fluids only, it solves the Euler equations (HD).

The code is built on [AMReX](https://amrex-codes.github.io), which provides adaptive mesh refinement and parallel computing
capabilities, and on [SUNDIALS](https://computing.llnl.gov/projects/sundials), which handles the stiff local processes. I designed and developed the code from the ground up, largely with the primary goal of modelling atmospheric escape from magnetised and non-magnetised exoplanets in mind. However, the underlying solver is designed to be generic and modular, allowing it to be adapted and extended to other applications, potentially serving as a general-purpose multi-fluid framework.

**Contents:** [What the code does](#what-the-code-does-in-a-nutshell) · [Examples](#examples) ·
[Numerical method](#numerical-method) · [Installation](#installation) · [First test run](#first-test-run) ·
[Running TULIP](#running-tulip) · [Writing your own problem](#writing-your-own-problem) ·
[Tests](#tests) · [Documentation](#documentation) · [Citing](#citing)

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

## Examples

These are two of the applications of the code paper. Both follow an atmosphere that is heated and ionized by its star, escapes,
and runs into the stellar wind.

### Hydrogen escaping from a hot planet (2D)

A planet of 0.05 Jupiter masses and 0.55 Jupiter radii orbits a young Sun-like star at 0.045 au. The X-ray and extreme
ultraviolet (XUV) light of the star heats and ionizes the hydrogen atmosphere, which flows out, meets the stellar wind and is
swept into a tail. The set-up is case M0.05 of Gillet et al. (2025), in the orbital plane and in the frame
that rotates with the orbit.

TULIP treats the neutral atoms (H) and the protons (H<sup>+</sup>) as two fluids, each with its own density, velocity and
temperature. They exchange momentum and heat through collisions, and turn into each other through ionization and recombination.
The radiation is followed in 20 wavelength bins, and the planet casts a shadow. The mesh has cells of 0.002 planetary radii
($R_p$) at the base of the atmosphere, growing to 0.03 $R_p$ far from the planet.

![Density, temperature and neutral hydrogen around the escaping atmosphere](docs/images/hydrogen_escape_maps.png)

*The planet is the white circle and the star is to the left. Rows, from the top: hydrogen nuclei (neutral and ionized), gas
temperature, neutral hydrogen. Left column: electrons at the temperature of the protons. Right column: electrons with a temperature
of their own. Times are in units of 50 minutes.*

The curved edge on the left is the bow shock, where the stellar wind is slowed and heated by the obstacle in its way. Inside it, the
cooler and denser planetary gas is bent into a tail, whose edges roll up where it rubs against the wind. The planet loses about
$4.4\times10^{10}$ g of hydrogen per second, with either treatment of the electrons.

The two columns show what a separate electron temperature changes. In the dense planetary gas, collisions keep the electrons and the
ions at the same temperature, and the escape hardly changes. The thin shocked wind is different: the shock heats mostly the ions, and
collisions are too rare to share that heat, so the electrons stay at about 0.58 of the ion temperature. The pressure of the shocked
wind rises, and the bow shock moves 4 % further out. The tails look different
too, but they are still changing with time in both runs, so that difference cannot be put down to the electrons alone.

**Run it yourself.** The set-ups are [`Problems/hydrogen_escape_2D`](Problems/hydrogen_escape_2D) and
[`Problems/hydrogen_escape_2D_ambipolar`](Problems/hydrogen_escape_2D_ambipolar) (separate electrons). The deck
`tulip_wind_pluto_pressure.params` has the wind pressure and the resolution of the runs shown here. A full run needs a cluster. The
released set-ups use a temperature-dependent law for the collisions between H and H<sup>+</sup>; the runs shown used a constant
cross section, which is in the chemistry file as a comment.

### Hydrogen and helium escaping into a magnetized stellar wind (3D)

Helium atoms in the metastable state He(2<sup>3</sup>S) absorb infrared light at 10830 Å, which makes them one of the best tracers
of escaping atmospheres. This example follows how these atoms form in an outflow and predicts the signal seen during a transit. The
system is hypothetical: a planet of 2.54 Earth masses and 0.55 Jupiter radii close to a star of 0.08 solar masses, chosen so that a
3D run from the base of the atmosphere to the stellar wind is affordable.

There are six species (H, H<sup>+</sup>, He, He(2<sup>3</sup>S), He<sup>+</sup> and He<sup>2+</sup>), 19 reactions and four bands of
stellar radiation. The two rarest species, He(2<sup>3</sup>S) and He<sup>2+</sup>, are carried along as trace species of He and
H<sup>+</sup>. The run first develops without a magnetic field, and then the wind brings in the spiral field of the star.

![Volume rendering of metastable helium and neutral hydrogen, with magnetic field lines](docs/images/helium_3d.png)

*Number density of (a) metastable helium and (b) neutral hydrogen, seen from the side of the star, with magnetic field lines. The
sphere is the planet.*

Neutral hydrogen surrounds the planet, while metastable helium fills the ionized outflow and the tail. The magnetic field reacts
differently to the two regions. Near the planet, where the gas is almost entirely neutral, it passes through nearly undisturbed.
Further out, where the gas is ionized, it drapes around the outflow and bends back along the tail.

![Predicted helium absorption at 10830 Å during the transit](docs/images/helium_spectra.png)

*Predicted excess absorption in the helium line. (a) 0.75 h before mid-transit, at mid-transit and 0.75 h after, with the stellar wind magnetic
field. (b) Mid-transit, with and without the field. The grey lines mark the wavelengths of the three lines of the triplet for helium
at rest; negative velocities are towards the observer.*

The line is slightly shifted to the blue because the gas flows towards the observer. The absorption is stronger after
mid-transit than before, because the tail follows the planet across the star.

This set-up is not in the repository yet; it will be released shortly.

## Numerical method

- Second-order unsplit Godunov scheme: piecewise-linear reconstruction (van Leer - medium diffusive, minmod - most diffusive or MC - least diffusive limiters), HLL fluxes, SSP-RK2 time stepping.
- Each grid face solves one HLL problem for the plasma as a whole (field, Maxwell stress, magnetic energy) and then another per fluid.
- Stiff sources are Strang split around the hyperbolic step. A conservative total-energy correction keeps the total energy
  exact where it matters (at shocks by default, everywhere with `tulip.energy_correction = all`).
- 1D, 2D and 3D builds. Adaptive mesh refinement, with time subcycling and conservative refluxing (Berger and Colella), or one common
  time step for all levels (`tulip.subcycling = 0`).
- Spherical shell (3D, optional): the thin base of an atmosphere is solved on a cubed-sphere grid with fine radial and wide angular
  cells, coupled in both directions to the Cartesian grid above it, radiation included ([see below](#the-spherical-shell)).
- Positivity: nothing is capped. A negative density left by the refluxing at the edge of a refinement level is refilled from the
  neighbouring cells, which conserves every species. Any other negative density, and any non-positive pressure, is repaired: the
  species receives the temperature of the other species of its cell.
- MPI parallelism. Optional GPU builds go through AMReX (CUDA, HIP, SYCL); see the user guide for what currently runs on GPUs. This will be extended later.

### The spherical shell

Close to the planet, the density of an atmosphere drops very quickly with height, often within a hundredth of the planet's radius or
less. A simulation needs very small cells to follow this. On a Cartesian grid, cells that are small in height are also small along
latitude and longitude, so it takes a huge number of them to cover the whole planet, and a 3D run can spend most of its time on this
thin layer. Along latitude and longitude, though, the atmosphere changes slowly, and such small cells are not needed. TULIP can
therefore use a separate spherical grid close to the planet, coupled directly to the adaptive (AMR) Cartesian grid around it. Its
cells are thin in height and wide along latitude and longitude. The Cartesian grid takes over higher up, where larger cells are good
enough.

![The spherical shell inside the adaptive Cartesian grid, in four panels that zoom in on the base](docs/images/spherical_shell_grid.png)

*Schematic of the two grids around a planet, in a plane through its centre. (a) The adaptive Cartesian grid (blue) and the shell
(orange) around the planet. (b) One quarter of the shell. (c) The region where the grids overlap. (d) The base of the atmosphere,
where the scale height is 1/238 of the planetary radius ($R_p$): the smallest Cartesian cell would span seven scale heights.*

The two grids meet at the interface, the black line in (c). The Cartesian cells below it (light blue) take the solution of the shell,
and the outermost cells of the shell (light orange) take the Cartesian solution, so information passes in both directions. Mass,
momentum and energy are conserved across the interface. The shell is a cubed sphere, made of six equal panels, and has no poles where
the cells would become narrow. It runs the same physics as the Cartesian grid: all species, collisions, chemistry, radiation and the
magnetic field.

The interface can lie at any radius inside the domain. It belongs where the Cartesian cells resolve the gas, with about four cells
per scale height, and below structures such as a bow shock, which the adaptive grid follows better.

To use the shell, add a `[shell]` section to the deck; the problem files stay as they are. The example
[`Problems/shell_wind`](Problems/shell_wind) is the magnetized wind of a planet. The user guide explains how to choose the grid
(chapter "The Spherical Shell").

## Installation

| You need | Notes |
| --- | --- |
| C++20 compiler and `gfortran` | tested with Apple clang 17, GCC 12 and 16; AMReX compiles a few Fortran files |
| GNU make | 3.81 or later |
| MPI | Open MPI, MPICH, Intel MPI, ...; not needed for a serial build (`make USE_MPI=FALSE`) |
| AMReX | source tree, tested with release 26.08 |
| SUNDIALS | version 6 or 7, tested with 7.1 and 7.8 |
| CMake | 3.18 or later, only to build SUNDIALS from source |
| Python 3 with NumPy | only to read the output with `tupy.py` |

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

Besides the compilers and MPI, these are the only two dependencies TULIP has for CPU builds. At compile time, each problem compiles the code together with its required library files that you just installed/pointed to above.

## First test run

This is the magnetized shock tube of Brio and Wu, a standard test of MHD codes:

```bash
cd Problems/sod
make -j 8                              # the first build takes a few minutes, since it also compiles AMReX
mpirun -np 2 ./tulip tulip.params
```

The run takes a few seconds and prints one line per step:

```
Step   452 | t = 9.9999e-02 | dt = 2.195e-04 | 100.0% | ref 0 | wall 0.00182 s
Step   453 | t = 1.0000e-01 | dt = 7.229e-07 | 100.0% | ref 0 | wall 0.00181 s
Tulip simulation completed successfully.
```

`./tulip --check tulip.params` reads a deck and builds the physics without running it, and `./tulip --help-params` lists every
run-time key with its default and its range (`./tulip --help` lists the options). Unknown keys in a deck and values out of range
will stop the run, so typos don't go unnoticed.

The output is a series of AMReX plotfiles, which VisIt, ParaView and yt open directly. `postprocessing/tupy.py` is a single Python file (it only needs NumPy) that reads them
at a specified refinement level and over a specified part of the domain:

```python
import glob, tupy
pf = tupy.load(sorted(glob.glob("plt_sod*"))[-1])               # the last plotfile
rho = pf.get("plasma_rho")                                       # finest level, whole domain, as a NumPy array
sub = pf.get("By", level=0, region=[(0.3, 0.7), None])           # part of the domain at the resolution of level 0
```

## Running TULIP

Everything about a run that does not need recompiling is set in its input deck, `tulip.params`: the domain, the mesh and its
refinement, the numerical options, the boundaries, the output and the parameters of the problem. Any key can also be changed on
the command line:

```bash
mpirun -np 2 ./tulip tulip.params amr.n_cell="800 16 1" tulip.limiter=mc stop_time=0.05
```

A few useful things to know:

- **Restarts.** Every plotfile is also a restart file: add `restart=plt00040` (or `restart=last`) to continue a run.
- **Record of the run.** `tulip_used.inputs` is written in the directory of the run, with every key and the value it had.
- **Clusters.** Start the same executable with `srun` or `mpirun` on any number of ranks. `./tulip tulip.params --grid-layout N`
  shows how the grid would be shared among N ranks, without running.
- **Build options.** `make DIM=3` changes the number of dimensions, `make DEBUG=TRUE` switches on the run-time checks of AMReX, and
  `make USE_CUDA=TRUE` (or `USE_HIP`, `USE_SYCL`) builds for GPUs. The stiff processes still run on the CPU, so for now it is
  mainly hydrodynamic and MHD problems that gain from a GPU.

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
chemistry/        ready-made hydrogen-helium chemistry files, some with heavier elements
make/             build system (Tulip.mak)
tools/            tulip-new, tulip-override
tests/            unit, deck, regression and scaffold tests
postprocessing/   tupy.py
docs/             user guide (LaTeX sources and PDF) and the images of this page
main.cpp          program entry point
```

## Citing

If TULIP is useful for your work, please cite the code paper (see `CITATION.cff`, at the initial release, this will probably be incomplete as the paper will be under review), as well as AMReX and SUNDIALS.

## License

BSD 3-Clause, see `LICENSE`.
