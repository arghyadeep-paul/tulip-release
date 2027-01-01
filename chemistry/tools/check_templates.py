#!/usr/bin/env python3
"""Checks the rate coefficients, cross sections and cooling coefficients of the template chemistry files against their sources,
independently of the files: every expected value is computed here from the original data files, never from the numbers of
the .chem file.

    python3 chemistry/tools/check_templates.py --data DIR --tables DIR

--tables: the rate tables that TULIP writes for the templates (key `table` of the [chemistry] section of the deck), named after
          their files: hhe_deuterium.table, hhe_carbon_oxygen.table, hhe_magnesium_calcium.table and/or hhe_metals.table, and
          (if present) hhe_wasp107b.table for the H/He network alone, all at orbit_au = 0.05. The checks of a file run if its
          table is there; the Mg and Ca checks run on hhe_metals.table or, without it, on hhe_magnesium_calcium.table.
--data:   the source files (README.txt, "Checks", gives their addresses):
          rr_clist_K, rr_cfout_K.gz  Badnell RR fits and the rates they fit (amdpp.phys.strath.ac.uk/tamoc/RR/)
          dr_clist_K, dr_cfout_K.gz  Badnell DR fits and the rates they fit (amdpp.phys.strath.ac.uk/tamoc/DR/)
          cfit.f                     Voronov (1997) parameters (www.pa.uky.edu/~verner/dima/col/cfit.f)
          rrfit.f                    Verner's radiative recombination fits (www.pa.uky.edu/~verner/dima/rec/rrfit.f)
          phfit2.f                   Verner's photoionization fits (www.pa.uky.edu/~verner/dima/photo/phfit2.f)
          ctiondata.dat, ctrecombdata.dat   Kingdon & Ferland (1996) as distributed with Cloudy (gitlab.nublado.org/cloudy)
          ct.cpp                     Cloudy's atmdat_char_tran.cpp (its fits to the O + H tables of Stancil et al. 1999)
          savin2002.txt              the text of Savin (2002, astro-ph/0109356): Table 1
          mazzotta1998.txt           the text of Mazzotta et al. (1998, astro-ph/9806391): Table 1
          chianti/                   CHIANTI 11.0.2 mg/mg_1, mg/mg_2, ca/ca_2 (.scups)
Prints one line per check and a summary; the exit status is the number of failed checks.
"""
import argparse
import gzip
import math
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import chianti_upsilon  # noqa: E402
import verner_phfit2  # noqa: E402

K_B = 1.380649e-16          # erg/K (CODATA 2018, exact)
EV = 1.602176634e-12        # erg (exact)
KB_EV = K_B / EV
FAILS = 0


def check(ok, what):
    global FAILS
    print(("  [PASS] " if ok else "  [FAIL] ") + what)
    if not ok:
        FAILS += 1


def read_table(path):
    """Columns of a TULIP rate table: {name: [values]}, the temperatures, and the per-bin cross sections."""
    cols, rows, xs_head, xs = None, [], None, []
    mode = "rates"
    for line in open(path):
        if line.startswith("# T |"):
            cols = [c.strip() for c in line[2:].split("|")]
            continue
        if line.startswith("# cross sections"):
            xs_head = [c.strip() for c in line.split(":", 1)[1].split("|")]
            mode = "xs"
            continue
        if line.startswith("#") or not line.strip():
            continue
        v = [float(x) for x in line.split()]
        (rows if mode == "rates" else xs).append(v)
    data = {c: [r[i] for r in rows] for i, c in enumerate(cols)}
    return data, xs_head, xs


def rel(a, b):
    return abs(a - b) / max(abs(a), abs(b), 1e-300)


# ------------------------------------------------------------------------------------------------------------- sources
def badnell_rr(d):
    out = {}
    for line in open(os.path.join(d, "rr_clist_K")):
        w = line.split()
        if len(w) >= 8 and w[0].isdigit() and w[2] == "1":
            v = [float(x) for x in w[4:]] + [0.0, 0.0]
            out[(int(w[0]), int(w[1]))] = v[:6]
    return out


def badnell_dr(d):
    c, e, part = {}, {}, None
    for line in open(os.path.join(d, "dr_clist_K")):
        if "C1" in line:
            part = c
            continue
        if "E1" in line:
            part = e
            continue
        w = line.split()
        if part is not None and len(w) >= 5 and w[0].isdigit() and w[2] == "1":
            part[(int(w[0]), int(w[1]))] = [float(x) for x in w[4:]]
    return {k: list(zip(c[k], e[k])) for k in c}


def badnell_original(path):
    """{(Z, N): [(T, rate of the calculation)]} of the ground level, from a cfout master file."""
    out, key = {}, None
    with gzip.open(path, "rt") as f:
        for line in f:
            m = re.match(r"\s*Z=\s*(\d+)\s+N=\s*(\d+)(\s+M=\s*(\d+))?", line)
            if m:
                key = (int(m.group(1)), int(m.group(2))) if (m.group(4) in (None, "1")) else None
                if key:
                    out[key] = []
                continue
            w = line.split()
            if key and len(w) == 4 and re.match(r"^\d\.\d+E[+-]\d+$", w[0]):
                try:
                    out[key].append((float(w[0]), float(w[1])))
                except ValueError:
                    pass
    return out


def rr_formula(p, T):
    A, B, T0, T1, C, T2 = p
    Bp = B + C * math.exp(-T2 / T)
    s0, s1 = math.sqrt(T / T0), math.sqrt(T / T1)
    return A / (s0 * (1 + s0) ** (1 - Bp) * (1 + s1) ** (1 + Bp))


def dr_formula(pairs, T):
    return T ** -1.5 * sum(c * math.exp(-e / T) for c, e in pairs)


def voronov(d):
    out = {}
    for line in open(os.path.join(d, "cfit.f")):
        m = re.search(r"DATA\(CF\(I,\s*(\d+),\s*(\d+)\),I=1,5\)/\s*(.*)/", line)
        if m:
            out[(int(m.group(1)), int(m.group(2)))] = [float(x) for x in m.group(3).split(",")]
    return out


def cfit(p, T):
    te = T * KB_EV                   # Voronov's formula with T in eV (cfit.f rounds k_B to 8.617385e-5 and stops at U = 80)
    u = p[0] / te
    if u > 80.0:
        return None
    return p[2] * (1.0 + p[1] * math.sqrt(u)) / (p[3] + u) * u ** p[4] * math.exp(-u)


def kf_tables(d):
    def rd(name, n):
        lines = [l.split() for l in open(os.path.join(d, name)) if l.strip()][1:]
        return {(el, ion): [float(x) for x in lines[el * 4 + ion]] for el in range(30) for ion in range(4)}
    return rd("ctiondata.dat", 8), rd("ctrecombdata.dat", 7)


def hct_ion(p, T):       # Cloudy HCTIon
    t = min(max(T, p[4]), p[5]) * 1e-4
    return p[0] * 1e-9 * t ** p[1] * (1 + p[2] * math.exp(p[3] * t)) * math.exp(-p[6] * 1e4 / T)


def hct_rec(p, T):       # Cloudy HCTRecom (sexp(x) = exp(-x))
    t = min(max(T, p[4]), p[5]) * 1e-4
    return p[0] * 1e-9 * t ** p[1] * (1 + p[2] * math.exp(p[3] * t))


def cloudy_o_fits(d):
    s = open(os.path.join(d, "ct.cpp")).read()
    get = lambda n: float(re.search(n + r"\s*=\s*([-0-9.eE+]+);", s).group(1))
    rec = [get(x) for x in ("a_op", "b_op", "c_op", "d_op", "e_op", "f_op")]
    ion = [get(x) for x in ("a_o", "b_o", "c_o", "d_o", "e_o", "f_o", "g_o")]
    poly = lambda c, T: sum(ci * math.log(T) ** i for i, ci in enumerate(c))
    return (lambda T: poly(rec, T)), (lambda T: poly(ion, T))


def savin_table(d):
    rows = []
    for line in open(os.path.join(d, "savin2002.txt")):
        w = line.split()
        if len(w) >= 3 and re.match(r"^[0-9.]+$", w[0]) and "E-" in w[1]:
            nums = [x for x in w[1:] if re.match(r"^\d\.\d+E-\d+$", x)]
            # rows: present alpha_1 [, Watson et al. alpha_1], present alpha_2 [, Watson et al. alpha_2]
            if len(nums) == 2:
                rows.append((float(w[0]), float(nums[0]), float(nums[1])))
            elif len(nums) == 4:
                rows.append((float(w[0]), float(nums[0]), float(nums[2])))
    return rows


def mazzotta_dr(d, ion):
    for line in open(os.path.join(d, "mazzotta1998.txt")):
        if line.startswith(ion + " "):
            nums = [float(x) for x in re.findall(r"\d\.\d+E[-+]\d+|\b\d+\.\d+\b", line)]
            return nums
    return None


def rrfit_power(d, iz, ine):
    for line in open(os.path.join(d, "rrfit.f")):
        m = re.search(r"data\(rrec\(i,\s*%d,\s*%d\),i=1,2\)/(.*)/" % (iz, ine), line)
        if m:
            return [float(x) for x in m.group(1).split(",")]
    return None


# --------------------------------------------------------------------------------------------------------------- checks
def compare_column(tab, col, f, what, tol, Tlo=10.0, Thi=1e8):
    # the grid of the table, 10^(1 + 0.05 i) K, exactly (the printed temperatures have 10 digits)
    T = [10.0 ** (1.0 + 0.05 * i) for i in range(len(tab["T"]))]
    worst = 0.0
    for t, v in zip(T, tab[col]):
        if Tlo <= t <= Thi:
            e = f(t)
            if e is None or (abs(e) < 1e-250 and abs(v) < 1e-250):
                continue                 # outside the range of the source, or below the precision of a double
            worst = max(worst, rel(v, e))
    check(worst <= tol, f"{col}: {what}, max rel. diff. {worst:.2e} (tol {tol:g}, {Tlo:g} - {Thi:g} K)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--tables", required=True)
    a = ap.parse_args()
    D = a.data
    names = [n for n in ("hhe_deuterium", "hhe_carbon_oxygen", "hhe_metals", "hhe_magnesium_calcium", "hhe_wasp107b", "primordial")
             if os.path.exists(os.path.join(a.tables, n + ".table"))]
    tabs = {n: read_table(os.path.join(a.tables, n + ".table")) for n in names}
    if "hhe_wasp107b" in tabs and "primordial" not in tabs:
        tabs["primordial"] = tabs["hhe_wasp107b"]
    templates = [n for n in ("hhe_deuterium", "hhe_carbon_oxygen", "hhe_metals", "hhe_magnesium_calcium") if n in tabs]
    metals = "hhe_metals" if "hhe_metals" in tabs else ("hhe_magnesium_calcium" if "hhe_magnesium_calcium" in tabs else None)
    with_fe = metals == "hhe_metals"
    rr, dr = badnell_rr(D), badnell_dr(D)
    rr_org, dr_org = badnell_original(os.path.join(D, "rr_cfout_K.gz")), badnell_original(os.path.join(D, "dr_cfout_K.gz"))
    vor = voronov(D)
    kf_ion, kf_rec = kf_tables(D)
    cl_rec, cl_ion = cloudy_o_fits(D)
    ph1, ph2, arr = verner_phfit2.read_phfit2(os.path.join(D, "phfit2.f"))

    print("H/He network: every column equal to that of the H/He network alone (and the same in every template)")
    P = tabs["primordial"][0] if "primordial" in tabs else tabs[templates[0]][0]
    if "primordial" not in tabs:
        for n in templates[1:]:
            P = {c: v for c, v in P.items() if c in tabs[n][0]}   # no table of the H/He network alone: the common columns
        print("  [INFO] no table of the H/He network alone: the templates are compared with each other")
    for n in templates:
        t = tabs[n][0]
        common = [c for c in P if c != "T" and c in t]
        worst = max(rel(x, y) for c in common for x, y in zip(P[c], t[c]))
        check(worst == 0.0 and len(common) == len(P) - 1, f"{n}: {len(common)} H/He columns, max rel. diff. {worst:.1e}")

    if "hhe_deuterium" in tabs:
        check_deuterium(tabs, D, kf_ion, kf_rec)
    if "hhe_carbon_oxygen" in tabs:
        check_carbon_oxygen(tabs, D, rr, dr, vor, kf_ion, kf_rec, cl_rec, cl_ion)
    if metals:
        check_metals(tabs[metals][0], metals, with_fe, D, rr, dr, vor, kf_ion, kf_rec)
    check_cross_sections_and_fits(tabs, D, ph1, ph2, arr, rr, dr, rr_org, dr_org, metals)
    print(f"\n{'ALL PASS' if FAILS == 0 else str(FAILS) + ' FAILED'}")
    return FAILS


def check_deuterium(tabs, D, kf_ion, kf_rec):
    print("deuterium")
    t = tabs["hhe_deuterium"][0]
    for c, h in (("RecD", "RecH"), ("ColIonD", "ColIonH"), ("cool:rec_Dp", "cool:rec_Hp"), ("cool:exc_D", "cool:exc_H")):
        check(t[c] == t[h], f"{c} = {h} (isotope: the law of H)")
    sv = savin_table(D)
    for col, k, tol in (("CTDHp", 1, 0.06), ("CTDpH", 2, 0.04)):
        T = t["T"]
        worst = 0.0
        for Ts, a1, a2 in sv:
            if 10.0 <= Ts <= 2.0e5:
                # interpolate the TULIP column in log T (the table is on a log grid)
                i = max(j for j in range(len(T)) if T[j] <= Ts)
                x = (math.log(Ts) - math.log(T[i])) / (math.log(T[i + 1]) - math.log(T[i])) if i + 1 < len(T) else 0.0
                v = math.exp((1 - x) * math.log(t[col][i]) + x * math.log(t[col][min(i + 1, len(T) - 1)]))
                worst = max(worst, rel(v, (a1, a2)[k - 1]))
        check(worst <= tol, f"{col}: Savin (2002) Table 1 rates, 10 - 2e5 K: max rel. diff. {worst:.3f} (the fit is within {tol:.0%})")
    check(min(t["CTDHp"]) > 0.0, "CTDHp > 0 at every T (the fit is clamped below its zero near 2e6 K)")


def check_carbon_oxygen(tabs, D, rr, dr, vor, kf_ion, kf_rec, cl_rec, cl_ion):
    print("carbon and oxygen")
    t = tabs["hhe_carbon_oxygen"][0]
    for col, key in (("RR_Cp", (6, 5)), ("RR_Cpp", (6, 4)), ("RR_Op", (8, 7)), ("RR_Opp", (8, 6))):
        compare_column(t, col, lambda T, p=rr[key]: rr_formula(p, T), f"Badnell RR fit {key}", 1e-7)
    for col, key in (("DR_Cp", (6, 5)), ("DR_Cpp", (6, 4)), ("DR_Op", (8, 7)), ("DR_Opp", (8, 6))):
        compare_column(t, col, lambda T, p=dr[key]: dr_formula(p, T), f"Badnell DR fit {key}", 1e-7)
    for col, key in (("CI_C", (6, 6)), ("CI_Cp", (6, 5)), ("CI_O", (8, 8)), ("CI_Op", (8, 7))):
        compare_column(t, col, lambda T, p=vor[key]: cfit(p, T), f"Voronov (1997), cfit.f {key}", 1e-7)
    compare_column(t, "CT_CppH", lambda T: hct_rec(kf_rec[(5, 1)], T), "Kingdon & Ferland C+2 + H", 1e-7)
    compare_column(t, "CT_OppH", lambda T: hct_rec(kf_rec[(7, 1)], T), "Kingdon & Ferland O+2 + H", 1e-7)
    compare_column(t, "CT_OpH", cl_rec, "Cloudy's fit to the O+ + H rates of Stancil et al. (1999)", 0.05, 200, 3e4)
    compare_column(t, "CT_OHp", cl_ion, "Cloudy's fit to the O + H+ rates of Stancil et al. (1999)", 0.05, 3e3, 3e4)
    w = max(rel(v, cl_ion(10.0 ** (1.0 + 0.05 * i))) for i, v in enumerate(t["CT_OHp"]) if 300 <= 10.0 ** (1.0 + 0.05 * i) <= 3e3)
    print(f"  [INFO] CT_OHp: the fits of Huang et al. (2023) and of Cloudy to the same tables differ by up to {w:.0%} at 300 - 3000 K")
    compare_column(t, "CT_CHp", lambda T: 1.31e-15 * (300.0 / T) ** -0.213, "Stancil et al. (1998) as Koskinen et al. (2013a)", 1e-7)
    compare_column(t, "CT_CpH", lambda T: 6.30e-17 * (300.0 / T) ** -1.96 * math.exp(-170000.0 / T), "Stancil et al. (1998) as Koskinen et al. (2013a)", 1e-7, 1e3, 1e7)
    compare_column(t, "CT_CHep", lambda T: 2.77e-19 * T ** 1.597, "Glover & Jappsen (2007) Table 1, reaction 41 above 2000 K", 5e-3, 2e3, 1e5)
    compare_column(t, "CT_OHep", lambda T: 4.991e-15 * (T / 1e4) ** 0.3794 * math.exp(-T / 1.121e6) + 2.780e-15 * (T / 1e4) ** -0.2163 * math.exp(T / 8.158e5),
                   "Glover & Jappsen (2007) Table 1, reaction 38 (Zhao et al. 2004)", 1e-7, 10, 2e6)
    for col, Tmax in (("CT_CpH", 1e7), ("CT_CHep", 1e5), ("CT_OHep", 2e6)):
        above = [v for i, v in enumerate(t[col]) if 10.0 ** (1.0 + 0.05 * i) >= 0.999 * Tmax]
        check(rel(max(above), min(above)) < 1e-6, f"{col}: constant above {Tmax:g} K, the end of the range of its source (the fit alone grows without limit)")


def check_metals(t, name, with_fe, D, rr, dr, vor, kf_ion, kf_rec):
    print("magnesium, calcium" + (", iron" if with_fe else "") + f" ({name})")
    for col, key in (("RR_Mgp", (12, 11)), ("RR_Mgpp", (12, 10)), ("RR_Capp", (20, 18))):
        compare_column(t, col, lambda T, p=rr[key]: rr_formula(p, T), f"Badnell RR fit {key}", 1e-7)
    for col, key in (("DR_Mgp", (12, 11)), ("DR_Mgpp", (12, 10)), ("DR_Capp", (20, 18))):
        compare_column(t, col, lambda T, p=dr[key]: dr_formula(p, T), f"Badnell DR fit {key}", 1e-7)
    for n, key in (("Mg", (12, 12)), ("Mgp", (12, 11)), ("Ca", (20, 20)), ("Cap", (20, 19))) + ((("Fe", (26, 26)), ("Fep", (26, 25))) if with_fe else ()):
        compare_column(t, "CI_" + n, lambda T, p=vor[key]: cfit(p, T), f"Voronov (1997), cfit.f {key}", 1e-7)
    p = rrfit_power(D, 20, 20)
    compare_column(t, "RR_Cap", lambda T: p[0] / (T * 1e-4) ** p[1], "rrfit.f rrec(20,20) (Shull & van Steenberg 1982)", 1e-7)
    m = mazzotta_dr(D, "CaII")
    compare_column(t, "DR_Cap", lambda T: (KB_EV * T) ** -1.5 * m[0] * math.exp(-m[1] / (KB_EV * T)), "Mazzotta et al. (1998) Table 1, Ca II (T in eV)", 1e-7)
    compare_column(t, "CT_MgHp", lambda T: hct_ion(kf_ion[(11, 0)], T), "Kingdon & Ferland Mg0 + H+", 1e-7)
    compare_column(t, "CT_MgpHp", lambda T: hct_ion(kf_ion[(11, 1)], T), "Kingdon & Ferland Mg+ + H+", 1e-7)
    compare_column(t, "CT_MgppH", lambda T: hct_rec(kf_rec[(11, 1)], T), "Kingdon & Ferland Mg+2 + H", 1e-7)
    if with_fe:
        compare_column(t, "CT_FepHp", lambda T: hct_ion(kf_ion[(25, 1)], T), "Kingdon & Ferland Fe+ + H+", 1e-7)
        compare_column(t, "CT_FeppH", lambda T: hct_rec(kf_rec[(25, 1)], T), "Kingdon & Ferland Fe+2 + H", 1e-7)
    T4 = lambda T: T * 1e-4
    compare_column(t, "CT_MgpH", lambda T: 2.95e-12 * min(max(T4(T), 0.5), 3) ** 3.28 * (1 + 55.54 * math.exp(-1.12 * min(max(T4(T), 0.5), 3))) * math.exp(-6.91 / T4(T)),
                   "Huang et al. (2023) Table 4 (range of the forward fit)", 1e-7, 1e3)
    if with_fe:
        compare_column(t, "CT_FepH", lambda T: 1.16e-9 * (T / 300) ** 0.072 * math.exp(-6.61 / T4(T)), "Huang et al. (2023) Table 4", 1e-7, 1e3)
        compare_column(t, "RD_Fep", lambda T: 2.833e-8 * T ** -1.5 * math.exp(-5.731e4 / T) * (1 + 1.383e4 * math.exp(-120.4 / T)), "Huang et al. (2023) Eq. 5", 1e-7)
        compare_column(t, "RD_Fepp", lambda T: 1.094e-5 * T ** -1.5 * math.exp(-1.490e4 / T) * (1 + 36.74 * math.exp(-1.153e5 / T)), "Huang et al. (2023) Eq. 6", 1e-7)

    print("line cooling against the CHIANTI collision strengths (not the fits)")
    a_exc = 2 * math.sqrt(math.pi) * 0.529177210903e-8 ** 2 / 137.035999084 * 2.99792458e10
    RY = 13.605693122994
    for col, f, l1, l2, dE_cm, gl in (("cool:MgII_k", "mg/mg_2/mg_2.scups", 1, 3, 35760.898, 2), ("cool:MgII_h", "mg/mg_2/mg_2.scups", 1, 2, 35669.301, 2),
                                      ("cool:CaII_K", "ca/ca_2/ca_2.scups", 1, 5, 25414.40, 2), ("cool:CaII_H", "ca/ca_2/ca_2.scups", 1, 4, 25191.51, 2),
                                      ("cool:MgI_2852", "mg/mg_1/mg_1.scups", 1, 5, 35051.264, 1)):
        r = chianti_upsilon.read_scups(os.path.join(D, "chianti", f))[(l1, l2)]
        dE = dE_cm / 8065.543937
        exp_ = lambda T, r=r, dE=dE, gl=gl: dE * EV * a_exc * math.sqrt(RY / (KB_EV * T)) * chianti_upsilon.upsilon(r, T) / gl * math.exp(-dE / (KB_EV * T))
        compare_column(t, col, exp_, f"CHIANTI 11.0.2 {f.split('/')[-1]} {l1}-{l2}", 0.05, 3e3, 3e4)
    v = [x for T, x in zip(t["T"], t["cool:MgI_2852"]) if 7.9e3 < T < 1.01e4][-1]
    hu = 3.4e-19 * (1e4) ** 0.18 * math.exp(-5.04)
    print(f"  [INFO] Mg I 2852 at 1e4 K: {v:.3e} erg cm^3 s^-1 (CHIANTI); Huang et al. (2017, Table 4, Van Regemorter): {hu:.3e}")



def check_cross_sections_and_fits(tabs, D, ph1, ph2, arr, rr, dr, rr_org, dr_org, metals):
    print("photoionization cross sections per bin against an independent port of phfit2")
    Z = {"C": (6, 6), "Cp": (6, 5), "O": (8, 8), "Op": (8, 7), "Mg": (12, 12), "Mgp": (12, 11), "Ca": (20, 20), "Cap": (20, 19), "Fe": (26, 26), "Fep": (26, 25)}
    for n in [x for x in ("hhe_carbon_oxygen", metals) if x in tabs]:
        _, head, xs = tabs[n]
        for j, sp in enumerate(head[2:]):
            if sp not in Z:
                continue
            worst = 0.0
            for row in xs:
                E, s = row[0], row[2 + j]
                e = verner_phfit2.sigma_total(*Z[sp], E, ph1, ph2, arr) * 1e-18 if s > 0 else 0.0
                if s > 0 or e > 0:
                    worst = max(worst, rel(s, e))
            check(worst < 1e-6, f"{n}: {sp}: VERNER_TOTAL {Z[sp]} at {len(xs)} bins, max rel. diff. {worst:.1e}")

    print("Badnell fits against the rates they fit (rr/dr_cfout_K: the calculation), 1e3 - 1e5 K")
    for col, key, n in (("RR_Cp", (6, 5), "hhe_carbon_oxygen"), ("RR_Op", (8, 7), "hhe_carbon_oxygen"), ("RR_Mgp", (12, 11), metals), ("RR_Capp", (20, 18), metals)):
        pts = [(T, r) for T, r in rr_org.get(key, []) if 1e3 <= T <= 1e5 and r > 0]
        if not pts:
            print(f"  [INFO] {col}: the master file tabulates no calculation for {key}")
            continue
        worst = max(rel(rr_formula(rr[key], T), r) for T, r in pts)
        print(f"  [INFO] {col}: fit vs calculation, {len(pts)} temperatures, max rel. diff. {worst:.3f}")
    for col, key in (("DR_Cp", (6, 5)), ("DR_Op", (8, 7)), ("DR_Mgp", (12, 11))):
        pts = [(T, r) for T, r in dr_org.get(key, []) if 1e3 <= T <= 1e5 and r > 1e-15]
        worst = max(rel(dr_formula(dr[key], T), r) for T, r in pts) if pts else float("nan")
        print(f"  [INFO] {col}: fit vs calculation, {len(pts)} temperatures, max rel. diff. {worst:.3f}")


if __name__ == "__main__":
    sys.exit(main())
