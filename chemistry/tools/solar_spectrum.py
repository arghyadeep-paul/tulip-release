#!/usr/bin/env python3
"""The spectral bins of the template chemistry files (chemistry/*.chem): the quiet Sun of the 2008 Whole Heliosphere Interval
at 1 au, integrated over bands whose edges are the ionization thresholds of the template species.

    python3 chemistry/tools/solar_spectrum.py ref_solar_irradiance_whi-2008_ver2.dat

Spectrum: Woods et al. (2009, GRL 36, L01101), Solar Irradiance Reference Spectra for the 2008 Whole Heliosphere Interval,
file ref_solar_irradiance_whi-2008_ver2.dat (LASP LISIRD, https://lasp.colorado.edu/lisird/resources/whi_ref_spectra/data/),
column 4: 10-16 April 2008, the quiet Sun near solar-cycle minimum (F10.7 = 68.9, sunspot number 2.0). 0.1-nm intervals centred
on 0.05 nm, 0.1 - 2400 nm; TIMED SEE XPS below 6 nm, the SDO EVE rocket prototype 6 - 105 nm, TIMED SEE EGS 105 - 116 nm,
SORCE SOLSTICE 116 - 310 nm.

Each band [lambda_1, lambda_2] becomes one bin with the band's energy flux F = int F_lambda dlambda and the band's photon number
N = int F_lambda / E(lambda) dlambda, so that its photon energy is the mean E = F / N: the bin carries the energy and the photons
of the band exactly (a TULIP bin is one photon energy). A 0.1-nm interval cut by an edge is shared in proportion to its length.

Edges: hc / I with the NIST ASD ionization energies (Kramida et al. 2024) and hc = 12398.419843 eV A (CODATA 2018):
    2593.01  He(2^3S): the long-wavelength end of its cross section (Norcross 1971 fit of ATES; H/He network)
    2028.2   Ca I      1621.5  Mg I      1568.9  Fe I      1101.1  C I       1044.4  Ca II
     911.75  H I (D I 911.5 and O I 910.4 A fall in the same 0.2 % and share this edge)
     824.6   Mg II      765.4  Fe II      504.26 He I (C II 508.5 A shares it)      353.0  O II      227.84 He II
and four splits of broad bands where the cross sections fall steeply: 630, 100, 50 A, and the end of the spectrum at 1 A.
The output rows are the [table solar] of the templates (columns: lambda_lo, lambda_hi [A], E [eV], F [erg cm^-2 s^-1 at 1 au]).
"""
import argparse
import sys

HC_EV_A = 12398.419843320026        # CODATA 2018: h c in eV A
CM1 = 1.0 / 8065.543937             # eV per cm^-1 (CODATA 2018)

# NIST ASD ionization limits [cm^-1] (Kramida et al. 2024, retrieved 2026-11-19)
LIMITS = {
    "Ca I": 49305.919611, "Mg I": 61671.05, "Fe I": 63737.704, "C I": 90820.348, "Ca II": 95751.87,
    "H I": 109678.77174307, "D I": 109708.61455299, "O I": 109837.02, "Mg II": 121267.64, "Fe II": 130655.4,
    "C II": 196663.31, "He I": 198310.66637, "O II": 283270.9, "He II": 438908.878840,
}


def edge(name):
    return HC_EV_A / (LIMITS[name] * CM1)


def edges():
    e = [2593.01, edge("Ca I"), edge("Mg I"), edge("Fe I"), edge("C I"), edge("Ca II"), edge("H I"), edge("Mg II"),
         edge("Fe II"), 630.0, edge("He I"), edge("O II"), edge("He II"), 100.0, 50.0, 1.0]
    return e


def read_whi(path, column=3):
    """Wavelength centres [A] and F_lambda [erg cm^-2 s^-1 A^-1] of one column (default: column 4 of the file, index 3)."""
    lam, flx = [], []
    for line in open(path):
        if not line.strip() or line.lstrip().startswith(";"):
            continue
        w = line.split()
        try:                                           # the data rows: five numbers (header lines are skipped)
            vals = [float(x) for x in w[:5]]
        except ValueError:
            continue
        if len(vals) < 5:
            continue
        lam.append(float(w[0]) * 10.0)                 # nm -> A
        flx.append(float(w[column]) * 1.0e3 / 10.0)    # W m^-2 nm^-1 -> erg cm^-2 s^-1 A^-1
    return lam, flx


def band(lam, flx, lo, hi, dl=1.0):
    """Energy flux [erg cm^-2 s^-1] and photon flux [eV^-1 erg cm^-2 s^-1] of [lo, hi] A; intervals of width dl A centred on lam."""
    F = N = 0.0
    for c, f in zip(lam, flx):
        a, b = max(c - 0.5 * dl, lo), min(c + 0.5 * dl, hi)
        if b <= a:
            continue
        F += f * (b - a)
        N += f * (b - a) / (HC_EV_A / c)
    return F, N


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("whi", help="ref_solar_irradiance_whi-2008_ver2.dat")
    a = ap.parse_args()
    lam, flx = read_whi(a.whi)
    e = edges()
    print("# lambda_lo  lambda_hi        E_eV          F_1au")
    tot = 0.0
    for hi, lo in zip(e[:-1], e[1:]):
        F, N = band(lam, flx, lo, hi)
        tot += F if hi <= 911.75 + 1e-9 else 0.0
        print(f"  {lo:9.2f}, {hi:9.2f}, {F / N:11.5f}, {F:13.6e}")
    print(f"# ionizing flux of H (1 - 911.75 A) at 1 au: {tot:.4g} erg cm^-2 s^-1", file=sys.stderr)
    F, _ = band(lam, flx, 1.0, 2593.01)
    print(f"# total 1 - 2593 A at 1 au: {F:.4g} erg cm^-2 s^-1", file=sys.stderr)


if __name__ == "__main__":
    main()
