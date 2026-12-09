#!/usr/bin/env python3
"""Effective collision strengths Upsilon(T) of the CHIANTI database for the line cooling of the template chemistry files, and
the power law Upsilon = U0 (T / 1e4 K)^beta written in the files.

    python3 chemistry/tools/chianti_upsilon.py <CHIANTI dbase>/mg/mg_2/mg_2.scups 1 2 [1 3 ...]

CHIANTI 11.0.2 (Dere et al. 1997; Del Zanna et al. 2021; Dere et al. 2023), files <ion>.scups: Burgess & Tully (1992) scaled
effective collision strengths (one record per transition: lower and upper level, energy [Ry], gf, high-T limit, number of
spline points, transition type, scaling constant C; then the scaled temperatures and the scaled Upsilons). The descaling follows
Burgess & Tully (1992) and CHIANTI's descale_scups (natural cubic spline of the scaled Upsilon in the scaled temperature):
    type 1: x = 1 - ln C / ln(kT/E + C),  Upsilon = y ln(kT/E + e)
    type 2: x = (kT/E) / (kT/E + C),      Upsilon = y
    type 3: x = (kT/E) / (kT/E + C),      Upsilon = y / (kT/E + 1)
    type 4: x = 1 - ln C / ln(kT/E + C),  Upsilon = y ln(kT/E + C)
The fit is a least-squares power law in log Upsilon - log T over 3000 - 30000 K (the thermospheres of the templates); the script
prints U0, beta and the largest relative deviation of the fit from the descaled Upsilon in that range.
"""
import argparse
import math

import numpy as np
from scipy.interpolate import CubicSpline

K_RY = 157887.512   # Ry / k_B [K]: Ry = 13.605693122994 eV (CODATA 2018), k_B = 8.617333262e-5 eV/K


def read_scups(path):
    recs = {}
    lines = [l for l in open(path)]
    i = 0
    while i < len(lines):
        w = lines[i].split()
        if not w or w[0] == "-1":
            break
        l1, l2 = int(w[0]), int(w[1])
        de, gf, lim, nspl, ttype, c = float(w[2]), float(w[3]), float(w[4]), int(w[5]), int(w[6]), float(w[7])
        xs = [float(v) for v in lines[i + 1].split()]
        ys = [float(v) for v in lines[i + 2].split()]
        assert len(xs) == nspl and len(ys) == nspl, (l1, l2)
        recs[(l1, l2)] = dict(de=de, gf=gf, lim=lim, ttype=ttype, c=c, xs=xs, ys=ys)
        i += 3
    return recs


def upsilon(r, T):
    kte = T / K_RY / r["de"]
    c, t = r["c"], r["ttype"]
    if t in (1, 4):
        x = 1.0 - math.log(c) / math.log(kte + c)
    elif t in (2, 3):
        x = kte / (kte + c)
    else:
        raise ValueError(f"transition type {t} is not handled")
    y = float(CubicSpline(r["xs"], r["ys"], bc_type="natural")(x))
    if t == 1:
        return y * math.log(kte + math.e)
    if t == 2:
        return y
    if t == 3:
        return y / (kte + 1.0)
    return y * math.log(kte + c)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scups")
    ap.add_argument("levels", nargs="+", type=int, help="pairs: lower upper ...")
    a = ap.parse_args()
    recs = read_scups(a.scups)
    T = np.geomspace(3.0e3, 3.0e4, 61)
    for l1, l2 in zip(a.levels[0::2], a.levels[1::2]):
        r = recs[(l1, l2)]
        U = np.array([upsilon(r, t) for t in T])
        beta, lnU0 = np.polyfit(np.log(T / 1.0e4), np.log(U), 1)
        fit = np.exp(lnU0) * (T / 1.0e4) ** beta
        dev = np.max(np.abs(fit / U - 1.0))
        vals = "  ".join(f"U({t:.0f} K) = {upsilon(r, t):.4g}" for t in (3e3, 5e3, 1e4, 2e4, 3e4))
        print(f"{a.scups.split('/')[-1]} {l1}-{l2}: dE = {r['de']:.6g} Ry, gf = {r['gf']:.4g}, type {r['ttype']}")
        print(f"   {vals}")
        print(f"   fit 3e3 - 3e4 K: U0 = {math.exp(lnU0):.4f}, beta = {beta:.4f}, max deviation {100 * dev:.2f} %")


if __name__ == "__main__":
    main()
