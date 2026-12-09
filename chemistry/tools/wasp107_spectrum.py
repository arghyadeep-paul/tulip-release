#!/usr/bin/env python3
"""Fluxes of the four radiation channels of the model at WASP-107b, from published measurements (chemistry/README.txt, "The star of hhe_wasp107b.chem").

    python3 chemistry/tools/wasp107_spectrum.py [--muscles hlsp_muscles_multi_multi_hd85512_broadband_v22_adapt-const-res-sed.fits]

The chemistry represents the stellar spectrum by four channels with one photon energy each (Falorca & Vidotto 2026, Sect. 2.3):
mUV 7 eV, sEUV 20 eV, hEUV 40 eV, X-ray 248 eV. Their bands, by the ionization thresholds of the network:

    X-ray   5 - 100 A      (0.124 - 2.48 keV)  log L_X        = 27.67   Sanz-Forcada et al. (2025, A&A), Table C.3, WASP-107
    hEUV  100 - 504 A      (24.6 - 124 eV)     log L_EUV,He   = 28.24   idem (He-ionizing EUV, X-ray-EUV relation of that paper)
    sEUV  504 - 920 A      (13.5 - 24.6 eV)    L_EUV,H - L_EUV,He, log L_EUV,H = 28.86 (100 - 920 A), idem
    mUV   912 - 2593 A     (4.78 - 13.6 eV)    MUSCLES v2.2 panchromatic spectrum of HD 85512 (K6 V, France et al. 2016;
                                               Loyd et al. 2016), the proxy used for WASP-107 in every He I 10830 study of the
                                               planet (Spake et al. 2018; Allart et al. 2019; Khodachenko et al. 2021), scaled
                                               up by 1 / 0.7: Swift UVOT uvm2 photometry of WASP-107 is ~30 % above the MUSCLES
                                               HD 85512 spectrum folded with the same filter (Dyrek et al. 2024, Nature 625, 51,
                                               Supplementary Information Sect. 2.1).

The luminosities are converted to fluxes at the orbit a = 0.0566 au (Piaulet et al. 2021, AJ 161, 70). HD 85512 is at
11.2773 pc (Gaia DR3 parallax 88.6737 mas). Sanz-Forcada et al. give L for WASP-107 at 64.392 pc (Gaia DR3), the distance
used here is irrelevant once L is given.

What each channel carries (the model turns the flux F_b of a channel into F_b / e_b photons of energy e_b):
  * X-ray, hEUV, sEUV: the band's ENERGY flux. These channels heat the gas and drive the escape; the energy is what matters.
  * mUV: only He(2^3S) absorbs it (threshold 4.77 eV), and its only effect is the photoionization of He(2^3S), the main
    destruction of the metastable state in the upper atmosphere (Oklopcic 2019). The channel is given the flux that reproduces
    the optically thin photoionization rate of He(2^3S) of the whole band:
        Gamma = int phi_lambda sigma_23S(lambda) d lambda,      F_mUV = e_mUV Gamma / sigma_23S(e_mUV),
    with phi_lambda the photon flux density of the spectrum and sigma_23S the fit of the model (Norcross 1971 as coded in ATES,
    the He3S absorber of hhe_wasp107b.chem). The band's energy flux and photon number are printed for comparison.

Without the MUSCLES file (MAST: https://archive.stsci.edu/hlsps/muscles/v22/hd85512/, DOI 10.17909/T9DG6F) the script
prints the values of the code (the [bin] blocks of hhe_wasp107b.chem) and the literature luminosities only.
Needs numpy (and astropy for the MUSCLES file).
"""
import argparse
import math

import numpy as np

AU = 1.495978707e13            # cm (IAU 2012)
PC = 3.0856775814913673e18     # cm (IAU 2015)
EV = 1.602176634e-12           # erg
H_EV_S = 4.1357e-15            # eV s, the value of ATES used in its He(2^3S) fit (hhe_wasp107b.chem, hc_ates)
C_CM_S = 2.99792458e10
HC_EV_A = 6.62607015e-27 * C_CM_S / EV * 1e8   # eV A (CODATA 2018)

A_ORBIT_AU = 0.0566            # Piaulet et al. (2021)
D_HD85512_PC = 11.2773         # Gaia DR3
NUV_SCALE = 1.0 / 0.7          # Dyrek et al. (2024): HD 85512 folded through uvm2 is ~30 % below WASP-107
LOG_LX, LOG_LEUV_H, LOG_LEUV_HE = 27.67, 28.86, 28.24   # Sanz-Forcada et al. (2025), Table C.3
E_CHANNEL = {"mUV": 7.0, "sEUV": 20.0, "hEUV": 40.0, "X-ray": 248.0}


def sigma_he23s(E):
    """He(2^3S) photoionization cross section [cm^2] at photon energy E [eV]: the fit of ATES (cross_sec.f90, sigma_HeI23S),
    identical to the He3S absorber of hhe_wasp107b.chem; zero outside 4.78 - 59.2 eV."""
    E = np.atleast_1d(np.asarray(E, dtype=float))
    hc = H_EV_S * C_CM_S
    x1 = math.log10(hc / 2593.01e-8) * 0.9999
    x2 = math.log10(hc / 1655.63e-8)
    x3 = math.log10(hc / 357.340e-8)
    x4 = math.log10(hc / 271.940e-8)
    x5 = math.log10(hc / 209.490e-8) * 1.0001
    a1, a2, a3, c1, c3 = -0.8134, -1.772, -3.039, 1.240, 5.470
    c2 = c1 + x2 * (a1 - a2)
    y3, y4 = a2 * x3 + c2, a3 * x4 + c3
    m = (y4 - y3) / (x4 - x3)
    L = np.log10(E)
    ls = np.where(L <= x2, a1 * L + c1, np.where(L <= x3, a2 * L + c2, np.where(L < x4, m * (L - x3) + y3, a3 * L + c3)))
    out = 10.0 ** ls * 1e-18
    out[(L < x1) | (L > x5)] = 0.0
    return out


def band_integrals(path, lo, hi):
    """Energy flux [erg cm^-2 s^-1], photon flux [cm^-2 s^-1] and int phi sigma_23S [s^-1] of the MUSCLES spectrum at Earth
    over lo..hi [A] (bins cut exactly at the band edges)."""
    from astropy.io import fits
    d = fits.open(path)[1].data
    w0, w1, f = d["WAVELENGTH0"], d["WAVELENGTH1"], d["FLUX"]
    a, b = np.clip(w0, lo, hi), np.clip(w1, lo, hi)
    dw = b - a
    wc = 0.5 * (a + b)
    m = dw > 0
    energy = np.sum(f[m] * dw[m])
    phot = f[m] * dw[m] / (HC_EV_A / wc[m] * EV)
    return energy, np.sum(phot), np.sum(phot * sigma_he23s(HC_EV_A / wc[m]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--muscles", help="MUSCLES v2.2 SED of HD 85512 (adapt-const-res-sed.fits)")
    ap.add_argument("--orbit-au", type=float, default=A_ORBIT_AU)
    args = ap.parse_args()

    four_pi_a2 = 4.0 * math.pi * (args.orbit_au * AU) ** 2
    L = {"X-ray": 10 ** LOG_LX, "hEUV": 10 ** LOG_LEUV_HE, "sEUV": 10 ** LOG_LEUV_H - 10 ** LOG_LEUV_HE}
    print("WASP-107 at a = %.4f au (4 pi a^2 = %.4e cm^2)" % (args.orbit_au, four_pi_a2))
    for k in ("sEUV", "hEUV", "X-ray"):
        print("  %-6s L = %.4e erg/s  ->  F = %.5e erg cm^-2 s^-1 (energy flux)" % (k, L[k], L[k] / four_pi_a2))
    if args.muscles:
        dil = 4.0 * math.pi * (D_HD85512_PC * PC) ** 2
        E, N, G = band_integrals(args.muscles, 912.0, 2593.0)
        s7 = sigma_he23s(E_CHANNEL["mUV"])[0]
        F_rate = E_CHANNEL["mUV"] * EV * G / s7
        k = dil * NUV_SCALE / four_pi_a2
        print("  mUV    HD 85512 912-2593 A at Earth: %.4e erg cm^-2 s^-1, %.4e photons, Gamma_23S %.4e s^-1 (x %.4e to WASP-107b)"
              % (E, N, G, k))
        print("         at WASP-107b: energy %.5e erg cm^-2 s^-1, photons %.5e cm^-2 s^-1 (mean %.3f eV), Gamma_23S %.4e s^-1"
              % (E * k, N * k, E / N / EV, G * k))
        print("         sigma_23S(7 eV) = %.4e cm^2; rate-equivalent channel flux F_mUV = %.5e erg cm^-2 s^-1" % (s7, F_rate * k))
        for (lo, hi, name) in ((5.0, 100.0, "X-ray"), (100.0, 504.0, "hEUV"), (504.0, 912.0, "sEUV")):
            e, _, _ = band_integrals(args.muscles, lo, hi)
            print("  (HD 85512 itself, %-5s at WASP-107b: %.4e erg cm^-2 s^-1; WASP-107 / HD 85512 = %.2f)"
                  % (name, e * dil / four_pi_a2, (L[name] / four_pi_a2) / (e * dil / four_pi_a2)))


if __name__ == "__main__":
    main()
