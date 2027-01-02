Template chemistry files
========================

Reaction networks for planetary atmospheric escape, ready to use with TULIP. Each template is the hydrogen-helium network of
Falorca & Vidotto 2026 (H, H+, He(1^1S), He(2^3S), He+, He++ and their 19 processes, block for block as in hhe_wasp107b.chem)
with the processes of one more group of elements and the quiet-Sun spectrum below;
hhe_wasp107b.chem is that hydrogen-helium network alone with the measured spectrum of the star WASP-107. The format is
described in the user guide, chapter "The TULIP Chemistry File"; Sect. "Template chemistry files" there summarises this directory, and the chapter "The Chemistry Networks in Full" reproduces every block of every file with its reference and the comments of the file.

    File                        Fluids added to H/He          Fluids  Reactions  Absorbers  Cooling terms  Collision pairs  For
    --------------------------  ----------------------------  ------  ---------  ---------  -------------  ---------------  ---------------------------------------------------------------
    hhe_deuterium.chem          D, D+                         8       27         5          10             8                the fractionation of D/H in escaping atmospheres
    hhe_carbon_oxygen.chem      C, C+, C2+, O, O+, O2+        12      42         8          8              12               the C II 1335 A and O I 1304 A transits
    hhe_magnesium_calcium.chem  Mg, Mg+, Mg2+, Ca, Ca+, Ca2+  12      39         8          13             12               Mg II and Ca II of hot Jupiters whose thermosphere H and He set
    hhe_wasp107b.chem           (none: the H/He network)      6       19         4          8              5                He I 10830 A of WASP-107b

(Reactions include the on-the-spot absorptions of the He recombination photons; the spectrum has 15 bins in every template and
4 channels in hhe_wasp107b.chem.)

Using a template
----------------

1. Deck (tulip.params): [chemistry] file = ../../chemistry/hhe_magnesium_calcium.chem (the path is relative to the directory where
   the run starts), or copy the file into the problem directory. The [problem] section must declare orbit_au, the distance
   from the star in au: the spectrum is read at that distance.
2. physics.cpp: switch on the four kinds of physics of the file and the electron model of the networks:
    config.electron_model = ElectronModel::EqualTemperature;   // the charged fluids carry their electrons
    config.enable_chemical_reactions   = true;
    config.enable_photoionization      = true;
    config.enable_radiative_cooling    = true;
    config.enable_collisional_coupling = true;
   and define ProblemCodeUnits (user guide, "Code units"). The species, their order and their masses come from the file
   (ChemistryModel::get()->data().species in the problem's own code).
3. GNUmakefile: MAX_SPECIES at least the number of fluids of the file (12 for hhe_carbon_oxygen.chem and
   hhe_magnesium_calcium.chem; the default is 16); MAX_PHOTO_CHANNELS at least its number of
   absorbers (default 32).
4. Initial state (icbc.cpp): the abundances below. Problems/chemistry_slab is a complete problem that reads any of the
   files and sets the initial state from the species of the file.

tulip --check tulip.params reads the deck and the file and builds the physics; the key table of the [chemistry] section
writes every rate coefficient (10-10^8 K), cooling coefficient and cross section (per bin) for checking.

Abundances (relative to H, by number)
-------------------------------------

    Element  Value         Source
    -------  ------------  ------------------------------------------------------------------------------
    He       0.0851        Asplund et al. (2009), as the H/He network (Asplund et al. 2021: 0.0820)
    D        2.0 x 10^-5   protosolar, Geiss & Gloeckler (1998)
    C        2.88 x 10^-4  Asplund et al. (2021), log eps = 8.46
    O        4.90 x 10^-4  Asplund et al. (2021), 8.69
    Mg       3.55 x 10^-5  Asplund et al. (2021), 7.55
    Ca       2.00 x 10^-6  Asplund et al. (2021), 6.30

These are the defaults of Problems/chemistry_slab. A planet's atmosphere may be enriched or depleted (condensation of Mg, Ca,
Fe in cooler atmospheres; Huang et al. 2023): set them for the planet.

The spectrum
------------

The templates share one spectrum (hhe_wasp107b.chem has its own, below): the quiet Sun of the 2008 Whole Heliosphere Interval (Woods et al. 2009, 10-16 April 2008,
near solar minimum; 0.1-2400 nm, measured), at 1 au, scaled to orbit_au. It is cut into 15 bands whose edges are the
ionization thresholds of the species of the templates, so that no band is partly above and partly below a threshold:

    Band [A]    2593-2028  2028-1622  1622-1569  1569-1101  1101-1044  1044-912  912-825         825-765  765-630  630-504  504-353      353-228  228-100  100-50  50-1
    ----------  ---------  ---------  ---------  ---------  ---------  --------  --------------  -------  -------  -------  -----------  -------  -------  ------  -----
    upper edge  He(2^3S)   Ca I       Mg I       Fe I       C I        Ca II     H I (D I, O I)  Mg II    Fe II    split    He I (C II)  O II     He II    split   split

Each band is one bin with the band's energy flux and its photon number (photon energy = the band's mean), so that heating and
ionization rates are both kept. The optically thin H photoionization rate at 1 au from these bins is 1.05 x 10^-7 s^-1, between
the quiet-Sun (7.26 x 10^-8) and active-Sun (1.72 x 10^-7) values of Huebner & Mukherjee (2015).

Another star. Replace the rows of [table solar] by the band fluxes of your star at 1 au (or set flux_at to the distance of
your fluxes), in the same bands. tools/solar_spectrum.py computes the rows (mean photon energy and energy flux per band) from a
spectrum in the format of the WHI file (wavelength [nm], irradiance [W m^-2 nm^-1]); for a star whose EUV is only known as band
luminosities, split them with a model spectrum and state it in the ref of the table.

What each template contains
---------------------------

Every block carries its reference; the start-up report of TULIP prints them. In short:

Common to all (the H/He network): case-B recombination of H, He; collisional ionization (Black 1981; Cen 1992);
He(2^3S) population (Benjamin et al. 1999; Bray et al. 2000; Roberge & Dalgarno 1982; Drake 1971); H-He charge transfer
(Koskinen et al. 2013a); photoionization of H, He, He(2^3S), He+ (Verner et al. 1996; Norcross 1971 as in ATES); recombination,
excitation and free-free cooling (Black 1981; Allan et al. 2024); collision laws of H, He (Schunk & Nagy 2009; Marrero & Mason 1972).

Deuterium (hhe_deuterium.chem)
- Recombination, collisional ionization, photoionization, Ly-alpha and recombination cooling: the laws of H, with D's own ionization
  energy (NIST) and mass (CODATA 2018). A hydrogenic rate or cross section scales with the reduced mass of the atom, which
  differs by 2.7 x 10^-4 between D and H.
- D + H+ <-> D+ + H: Savin (2002), Table 2 fits (within 6 % and 4 % of his rates for 2.7 K - 2 x 10^5 K; held at the ends of that
  range: the fit of D + H+ turns negative near 2 x 10^6 K). The 3.7 meV (43 K) defect is the heat of the reactions.
- D with He+, D+ with He, Penning ionization of D by He(2^3S): no D-specific rate is published; the rates of H are used.
- Collisions: D-H with the binary diffusion coefficient of Genda & Ikoma (2008), b = 7.183 x 10^17 T^0.728 cm^-1 s^-1 (the value
  of the D/H fractionation studies of Gu & Chen 2023 and Cherubim et al. 2024); D-He from the measured H-He law (Marrero &
  Mason 1972) with the isotope mass scaling of their Sect. 2. The mass fractionation itself is not a rate: it follows from these
  collision laws and the multi-fluid equations.

Carbon and oxygen (hhe_carbon_oxygen.chem)
- Photoionization: VERNER_TOTAL (all shells; Verner et al. 1996; Verner & Yakovlev 1995).
- Recombination: radiative and dielectronic from the ground level, Badnell (2006) and the Badnell DR database (Badnell et al.
  2003), tables of May 2023.
- Electron-impact ionization: Voronov (1997).
- Charge transfer: O+ + H <-> O + H+ with the fits of Stancil et al. (1999) as printed by Huang et al. (2023, Table 4), whose
  table exchanges the two reactant labels (the endothermic factor e^(-227/T) belongs to O + H+; Cloudy's fits to the same
  tables agree, see "Checks"); C + H+ <-> C+ + H (Stancil et al. 1998); C2+ + H, O2+ + H (Kingdon & Ferland 1996);
  C + He+, O + He+ (Glover & Jappsen 2007; Zhao et al. 2004). The fits to C+ + H, C + He+ and O + He+ grow without limit above
  the temperatures of the calculations behind them, so their temperature is clamped: at 10^7, 10^5 and 2 x 10^6 K.
- Collisions: O-H with b = 4.8 x 10^17 T^0.75 (Zahnle & Kasting 1986); the other neutral pairs with the hard-sphere estimate of
  Banks & Kockarts (1973), as Koskinen et al. (2013b); ions with neutrals by the polarization (Langevin) law, polarizabilities
  of Schwerdtfeger & Nagle (2019).

Magnesium and calcium (hhe_magnesium_calcium.chem), after the WASP-121b model of Huang et al. (2023) without its iron
- Photoionization: VERNER_TOTAL.
- Recombination: Badnell for Mg+, Mg2+, Ca2+; Shull & van Steenberg (1982) and Mazzotta et al. (1998) for Ca+.
- Electron-impact ionization: Voronov (1997).
- Charge transfer: Mg with H, H+ (Kingdon & Ferland 1996, and the reverse of Mg + H+ by microscopic balance of Huang et al.
  2023). No charge transfer of Ca with H or H+ is published for these stages.
- Line cooling: Mg II h & k, Ca II H & K, Mg I 2852 A, two-level atoms in the low-density limit (critical densities ~10^15 cm^-3)
  as Huang et al. (2017, 2023), with power-law fits to the effective collision strengths of CHIANTI 11.0.2 (Dere et al. 1997;
  Del Zanna et al. 2021) over 3000-30 000 K (tools/chianti_upsilon.py; within 2.6 % for Mg II, 4.2 % for Ca II, 4.6 % for Mg I).
- Collisions: hard-sphere estimate for every neutral pair; Langevin for ions with neutrals.
- Mg2+ (neon-like) and Ca2+ (argon-like) are closed shells, ionized further only at 80.1 and 50.9 eV, so ending the network at
  these stages is a property of the ions; Mg II and Ca II have a single ground level and radiate almost all their collisional
  excitation in one resonance doublet, the case of the two-level cooling (the metastable 3d levels of Ca II and their 729 nm
  lines are not included; calcium is a trace, 2 x 10^-6 of H).
- Without iron the network suits planets whose thermosphere is set by H and He, with Mg and Ca as tracers; for ultra-hot
  Jupiters, whose temperature Fe I and Fe II set (Fossati et al. 2021), it is uncertain.

The star of hhe_wasp107b.chem
-----------------------------

The H/He network represents the spectrum by four channels with one photon energy each (Falorca & Vidotto 2026, Sect. 2.3):
mUV 7 eV, sEUV 20 eV, hEUV 40 eV, X-ray 248 eV. For WASP-107 (K6 V; orbit of WASP-107b 0.0566 au, Piaulet et al. 2021) each
channel is a band of the spectrum, filled from published measurements; tools/wasp107_spectrum.py recomputes every number.

    channel, band    flux at the planet [erg cm^-2 s^-1]  source
    ---------------  -----------------------------------  -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
    X-ray, 5-100 A   519                                  log L_X = 27.67 (XMM-Newton, 2018), Sanz-Forcada et al. (2025), Table C.3
    hEUV, 100-504 A  1929                                 log L_EUV,He = 28.24, same table
    sEUV, 504-920 A  6112                                 L_EUV,H - L_EUV,He (log L_EUV,H = 28.86), same table
    mUV, 912-2593 A  6578                                 the MUSCLES spectrum of HD 85512 (France et al. 2016; Loyd et al. 2016) at its Gaia DR3 distance (Gaia Collaboration 2023), scaled by 1/0.7 to the Swift UVOT uvm2 photometry of WASP-107 (Dyrek et al. 2024)

The X-ray, hEUV and sEUV channels carry the energy flux of their band. Only He(2^3S) absorbs the mUV channel (threshold 4.77 eV),
so it is given the flux that reproduces the optically thin photoionization rate of He(2^3S) of the whole band,
2.09 x 10^-3 s^-1; the band's own energy flux (6511) and mean photon energy (7.04 eV) are close to it. The MUSCLES spectrum
(hlsp_muscles_multi_multi_hd85512_broadband_v22_adapt-const-res-sed.fits, MAST) is needed for the mUV channel only.

What is not included
--------------------

- The next ionization stage. C2+, O2+, Mg2+, Ca2+ are the highest stages; their photoionization (47.9, 54.9, 80.1,
  50.9 eV) is not followed (as Koskinen et al. 2013a and Huang et al. 2023). For Mg2+ and Ca2+, closed shells, this is a
  property of the ions; for C2+ and O2+, in a model where they hold much of their element, add the next stage.
- Line cooling of C and O. At solar abundance it is ~10^-3 of the Ly-alpha cooling of H, and Huang et al. (2017, Table 5) found
  it minor in the thermosphere of HD 189733b.
- Iron. Fe I and Fe II heat and cool the gas through hundreds of levels out of LTE, pumped by the stellar near-UV; Fe II
  heats rather than cools the thermosphere of KELT-9b (Fossati et al. 2021). A cooling law of the local temperature and density
  cannot represent it, so no template includes iron.
- Excited hydrogen H(n = 2), the absorber of Balmer-driven escape around hot stars (Garcia Munoz & Schneider 2019); it needs
  the Ly-alpha radiation field.
- Optical depth of the cooling lines: the lines are taken optically thin (as Huang et al. 2017, 2023).
- Secondary ionization by photoelectrons: [photoelectrons] model = none (the excess energy heats the gas), as in the
  H/He network.
- Metastable levels of the metal ions: recombination from the ground level only.
- Charge transfer between metals (e.g. Mg + Ca+) and the reverse of the charge transfers with He+ (e^(-DeltaE/kT) < 3 x 10^-6
  below 10^4 K).
- Energy of exothermic charge transfer. The energy goes where the product state sends it: the excitation energy of an
  excited product leaves as radiation (the gas is taken optically thin to it) and only the remaining energy defect heats the gas.
  Where Kingdon & Ferland (1996) give the energy deficit of their channel, that is the heat. C + He+: the direct transfer into
  C+(2s2p2 2D) dominates at thermospheric temperatures (Kimura et al. 1993; Babb & McLaughlin 2017), so 4.04 eV heats and the
  9.29 eV of the 2D level leaves as C II 1335 A. O + He+: radiative charge transfer into ground-state O+ dominates (Zhao et al.
  2004), so the photon of the transfer carries the energy and nothing heats.

Checks
------

tools/check_templates.py recomputes every rate coefficient, cross section and cooling coefficient of TULIP's rate tables of the
files from the original data files (never from the numbers of the .chem files): 62 checks, all passing.

    What                                                                                        Result
    ------------------------------------------------------------------------------------------  -----------------------------------------------------------------
    H/He columns of every template against hhe_wasp107b.chem (the H/He network alone)           identical (22 columns each)
    Badnell RR and DR, Voronov, Kingdon & Ferland, Ca+ fits against their source tables         < 10^-7
    D-H charge transfer against Savin (2002), Table 1 (his computed rates, 10-2 x 10^5 K)       5.0 % (D + H+), 3.5 % (D+ + H): the accuracy of his fits
    O+ + H against Cloudy's fit to the tables of Stancil et al. (1999)                          2 % (200-30 000 K)
    O + H+, same                                                                                5 % above 3000 K; the two fits differ by up to 10 % at 500-1000 K
    C + He+, O + He+ against the fits printed by Glover & Jappsen (2007), Table 1               0.12 % (rounding of the printed coefficients), < 10^-7
    C+ + H, C + He+, O + He+ above the temperatures of their sources                            constant
    line cooling against the CHIANTI collision strengths (not the fits)                         <= 3.8 % (3000-30 000 K)
    cross sections of every absorber in every bin against an independent Python port of phfit2  < 10^-9

The Badnell fits themselves reproduce the calculations they fit to 3.5-13 % over 10^3-10^5 K (their master files, printed by the
script for reference). The photochemical equilibria of TULIP (ChemistryModel::photochemicalEquilibrium) at n_H = 10^9 cm^-3,
8000 K, 0.05 au, optically thin, conserve every element exactly and give: D+/D equal to H+/H within 0.2 %; O+/O = 0.78 H+/H
(the O-H charge transfer locks oxygen to hydrogen, as Koskinen et al. 2013a found); Mg+ and Ca+ are the main stages of
their elements, as in Huang et al. (2023). Problems/chemistry_slab runs each file in the solver (MC limiter, boundary slopes, the pressure split and the coupled dissipation that are on by default): every element conserved to <= 3 x 10^-14 in a closed box, no floor or repair; in the lit half of the box every ionization stage that holds at least 10^-3 of its element within 0.3 % of its photochemical equilibrium, the wall cell included; deeper the deviation grows smoothly to about 1 % (H+, D+, O+, C2+, Mg2+, Ca2+), 2.2 % (He+) and 4.8 % (the rare He2+) at the dark wall, the same within 0.01 % at CFL 0.4 and 0.1: a property of the converged solution in the optically thick half (README of the problem).

The data files the script reads, and where they are:

    File                                     Source
    ---------------------------------------  ------------------------------------------------------------------------------------------------------
    rr_clist_K, rr_cfout_K.gz                https://amdpp.phys.strath.ac.uk/tamoc/RR/ (Badnell RR fits, 2023-05-11; there clist_K, cfout_K.gz)
    dr_clist_K, dr_cfout_K.gz                https://amdpp.phys.strath.ac.uk/tamoc/DR/ (Badnell DR fits, 2023-05-12; there clist_K, cfout_K.gz)
    cfit.f, rrfit.f, phfit2.f                https://www.pa.uky.edu/~verner/dima/ (col/, rec/, photo/)
    ctiondata.dat, ctrecombdata.dat, ct.cpp  Cloudy (https://gitlab.nublado.org/cloudy/cloudy): data/, source/atmdat_char_tran.cpp
    savin2002.txt, mazzotta1998.txt          the text of arXiv astro-ph/0109356 and astro-ph/9806391
    chianti/                                 CHIANTI 11.0.2 database (https://www.chiantidatabase.org), mg/mg_1, mg/mg_2, ca/ca_2
    WHI 2008 spectrum                        https://lasp.colorado.edu/lisird/resources/whi_ref_spectra/data/ref_solar_irradiance_whi-2008_ver2.dat

Tools
-----

    Script                    What it does
    ------------------------  -----------------------------------------------------------------------------------------------------------------
    tools/solar_spectrum.py   the 15 bins of the spectrum from the WHI 2008 file (or a file in its format)
    tools/verner_phfit2.py    the data header of VERNER_TOTAL (src/Physics/Chemistry/VernerPhfit2.H) from phfit2.f, and a Python port of phfit2
    tools/chianti_upsilon.py  effective collision strengths of CHIANTI and the power-law fits of the cooling terms
    tools/check_templates.py  the checks above

New rate laws
-------------

The templates use five laws added to TULIP for them (user guide, Tables "Rate laws" and "Cross-section laws"):
RR_BADNELL (radiative recombination, Badnell 2006), DR_BADNELL (dielectronic recombination, up to 9 terms),
VORONOV (electron-impact ionization, Voronov 1997), KINGDON_FERLAND (charge transfer, Kingdon & Ferland 1996, held at the
ends of its temperature range) and the cross section VERNER_TOTAL Z N (all shells of any ion from H to Zn, Verner's phfit2).
They cover every ion of these sources, so a network with another element (N, Ne, Na, Si, S, ...) needs no new code: copy the
blocks of a template and take the numbers of the new ion from the same tables.

References
----------

Every source cited in the files of this directory (and in this README), with the full entries in the bibliography of the user guide.

Allan et al. 2024, MNRAS 527, 4657 .
Asplund et al. 2009, ARA&A 47, 481 .
Asplund, Amarsi & Grevesse 2021, A&A 653, A141 .
Babb & McLaughlin 2017, J. Phys. B 50, 044003 .
Badnell et al. 2003, A&A 406, 1151 .
Badnell 2006, ApJS 167, 334 .
Banks & Kockarts 1973, Aeronomy, Part B, Academic Press .
Ben-Jaffel & Ballester 2013, A&A 553, A52 .
Benjamin et al. 1999, ApJ 514, 307 .
Biassoni et al. 2024, A&A 682, A115 .
Black 1981, MNRAS 197, 553 .
Bray et al. 2000, A&AS 146, 481 .
Burgers 1969, Flow Equations for Composite Gases, Academic Press .
Caldiroli et al. 2021, A&A 655, A30 .
Cen 1992, ApJS 78, 341 .
Cherubim et al. 2024, ApJ 967, 139 .
Deibert et al. 2021, ApJL 919, L15 .
Del Zanna et al. 2021, ApJ 909, 38 .
Dere et al. 1997, A&AS 125, 149 .
Dos Santos et al. 2023, AJ 166, 89 .
Drake 1971, Phys. Rev. A 3, 908 .
Dyrek et al. 2024, Nature 625, 51 .
Falorca & Vidotto 2026, MNRAS 551, stag1359 .
Ferland et al. 2017, RMxAA 53, 385 .
Fossati et al. 2010, ApJL 714, L222 .
Fossati et al. 2021, A&A 653, A52 .
France et al. 2016, ApJ 820, 89 .
Gaia Collaboration et al. 2023, A&A 674, A1 .
Garcia Munoz & Schneider 2019, ApJL 884, L43 .
Garcia Munoz et al. 2021, ApJL 907, L36 .
Geiss & Gloeckler 1998, Space Sci. Rev. 84, 239 .
Genda & Ikoma 2008, Icarus 194, 42 .
Gericke et al. 2002, Phys. Rev. E 65, 036418 .
Glover & Jappsen 2007, ApJ 666, 1 .
Gu & Chen 2023, ApJL 953, L27 .
Huang et al. 2017, ApJ 851, 150 .
Huang et al. 2023, ApJ 951, 123 .
Huebner & Mukherjee 2015, Planet. Space Sci. 106, 11 .
Hui & Gnedin 1997, MNRAS 292, 27 .
Kimura et al. 1993, ApJ 417, 812 .
Kingdon & Ferland 1996, ApJS 106, 205 .
Kockarts 2002, Ann. Geophys. 20, 585 .
Koskinen et al. 2013a, Icarus 226, 1678 .
Koskinen et al. 2013b, Icarus 226, 1695 .
Kramida et al. 2024, NIST Atomic Spectra Database, version 5.12 .
Lampon et al. 2020, A&A 636, A13 .
Landau & Lifshitz 1977, Quantum Mechanics: Non-Relativistic Theory, Pergamon Press .
Linsky et al. 2010, ApJ 717, 1291 .
Loyd et al. 2016, ApJ 824, 102 .
Marrero & Mason 1972, J. Phys. Chem. Ref. Data 1, 3 .
Mazzotta et al. 1998, A&AS 133, 403 .
Norcross 1971, J. Phys. B 4, 652 .
Oklopcic & Hirata 2018, ApJ 855, L11 .
Osterbrock & Ferland 2006, Astrophysics of Gaseous Nebulae and Active Galactic Nuclei, University Science Books .
Piaulet et al. 2021, AJ 161, 70 .
Prohaska et al. 2022, Pure Appl. Chem. 94, 573 .
Richardson 2019, 2019 NRL Plasma Formulary, Naval Research Laboratory .
Roberge & Dalgarno 1982, ApJ 255, 489 .
Sanz-Forcada et al. 2025, A&A 693, A285 .
Savin 2002, ApJ 566, 599 .
Schunk & Nagy 2009, Ionospheres: Physics, Plasma Physics, and Chemistry, Cambridge University Press .
Schwerdtfeger & Nagle 2019, Mol. Phys. 117, 1200 .
Shull & van Steenberg 1982, ApJS 48, 95 .
Sing et al. 2019, AJ 158, 91 .
Stancil et al. 1998, ApJ 502, 1006 .
Stancil et al. 1999, A&AS 140, 225 .
Storey & Hummer 1995, MNRAS 272, 41 .
Thomas & Humberston 1972, J. Phys. B 5, L229 .
Tiesinga et al. 2021, Rev. Mod. Phys. 93, 025010 .
Turner et al. 2020, ApJL 888, L13 .
Verner & Yakovlev 1995, A&AS 109, 125 .
Verner et al. 1996, ApJ 465, 487 .
Vidal-Madjar et al. 2004, ApJL 604, L69 .
Voronov 1997, ADNDT 65, 1 .
Woods et al. 2009, GRL 36, L01101 .
Yan & Babb 1998, Phys. Rev. A 58, 1247 .
Yan et al. 2019, A&A 632, A69 .
Zahnle & Kasting 1986, Icarus 68, 462 .
Zhao et al. 2004, ApJ 615, 1063 .
Zygelman et al. 1989, Phys. Rev. A 40, 2340
