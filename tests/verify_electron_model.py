#!/usr/bin/env python3
"""
verify_electron_model.py -- physics verification of the TULIP electron model (electron_model = evolved).

Runs the problem `Problems/electron_test` (built beforehand, 2D) and checks, against analytic or reference solutions:

  1  fast ion-acoustic mode: one ion (c_ia^2 = (gamma_i p_i + gamma_e p_e) / rho), hot electrons, and two uncoupled ions
     (Z/m = 1 and 1/2) whose dispersion relation 1 = gamma_e T_e sum_s Z_s^2 n_s / (n_e (m_s v^2 - gamma_s T_s)) is solved
     exactly; convergence with resolution
  2  isothermal hydrostatic atmosphere under gravity: the scale height is H = (T_i + T_e) / (m g) (Pannekoek-Rosseland: the
     electron pressure supports the ions); without electrons (electron_model = none) the atmosphere collapses to H/2
  3  Sod-type shock tube with T_e = T_i against the exact Riemann solution of the total fluid (equal adiabatic indices make the
     two-fluid system equivalent to a single fluid of pressure p_i + p_e), and the same for T_e / T_i up to 1000; a pressure
     jump carried by the electrons only
  4  conservation of mass, momentum and total energy sum_s E_s + e_e + B^2/2 (two ions Z=1,2 + a neutral, magnetized
     Orszag-Tang vortex) on 1 and 2 AMR levels, synchronous and subcycled
  5  documented limitations: the 2-dx mode of p_e is invisible to the ions; the explicit scheme is stable up to CFL ~ 1 only
  6  restart reproduces the straight run
  7  electron-ion thermal exchange through the full solver (hook ProblemElectronExchangeRate) against the analytic law

Usage:  python3 tests/verify_electron_model.py --exe <electron_test_2d.ex> --exe-none <variant without electrons> --work <dir> [--figs <dir>]

The electron model is fixed when the problem is built (no deck key). Build both executables in Problems/electron_test:
    make                       (evolved electrons: tulip2d.llvm.MPI.ex)
    make ELECTRON_MODEL=None   (no electrons: tulip2d.llvm.MPI.None.ex)
Exit status 0 if all checks pass. Requires numpy, scipy and postprocessing/tupy.py (and matplotlib for --figs).
"""
import argparse, glob, os, re, shutil, subprocess, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "postprocessing"))
import tupy

HERE = os.path.dirname(os.path.abspath(__file__))
DECK = os.path.join(HERE, "..", "Problems", "electron_test", "tulip.params")
FAILED = []

def check(cond, msg):
    print(("  [PASS] " if cond else "  [FAIL] ") + msg)
    if not cond:
        FAILED.append(msg)

NONE_EXE = None   # executable built with ELECTRON_MODEL=None (set from --exe-none)

def run(exe, work, name, args, np_ranks=1, extra_plots=False):
    d = os.path.join(work, name)
    shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
    shutil.copy(DECK, d)
    cmd = ["mpirun", "-np", str(np_ranks), exe, "tulip.params"] + args
    r = subprocess.run(cmd, cwd=d, capture_output=True, text=True)
    open(os.path.join(d, "out.txt"), "w").write(r.stdout + r.stderr)
    if r.returncode != 0:
        print(r.stdout[-1500:], r.stderr[-1500:])
        raise RuntimeError(f"run {name} failed")
    return d

def plots(d):
    return sorted(x for x in glob.glob(os.path.join(d, "plt*")) if ".old." not in x)

def grid(f, fields):
    pf = tupy.load(f)
    # level-0 arrays indexed [i, j, k] (a 2D run gets a trailing axis of length 1)
    return pf.time, {k: (a if a.ndim == 3 else a[..., None]) for k, a in pf.get(list(fields), level=0).items()}

def nsteps(d):
    return int(re.findall(r"Step +(\d+)", open(os.path.join(d, "out.txt")).read())[-1])

# ----------------------------------------------------------------------------------------------------------------------
def riemann_exact(rhoL, uL, pL, rhoR, uR, pR, g, x, t, x0=0.5):
    from scipy.optimize import brentq
    cL = np.sqrt(g * pL / rhoL); cR = np.sqrt(g * pR / rhoR)
    def f(p, pk, c, rho):
        if p > pk:
            A = 2 / ((g + 1) * rho); B = (g - 1) / (g + 1) * pk
            return (p - pk) * np.sqrt(A / (p + B))
        return 2 * c / (g - 1) * ((p / pk) ** ((g - 1) / (2 * g)) - 1)
    ps = brentq(lambda p: f(p, pL, cL, rhoL) + f(p, pR, cR, rhoR) + uR - uL, 1e-12, 1e4)
    us = 0.5 * (uL + uR) + 0.5 * (f(ps, pR, cR, rhoR) - f(ps, pL, cL, rhoL))
    out = np.zeros((3, len(x)))
    for i, xx in enumerate(x):
        S = (xx - x0) / t
        if S <= us:
            if ps > pL:
                sL = uL - cL * np.sqrt((g + 1) / (2 * g) * ps / pL + (g - 1) / (2 * g))
                out[:, i] = (rhoL, uL, pL) if S < sL else (rhoL * ((ps / pL + (g - 1) / (g + 1)) / ((g - 1) / (g + 1) * ps / pL + 1)), us, ps)
            else:
                cs = cL * (ps / pL) ** ((g - 1) / (2 * g))
                if S < uL - cL: out[:, i] = (rhoL, uL, pL)
                elif S > us - cs: out[:, i] = (rhoL * (ps / pL) ** (1 / g), us, ps)
                else:
                    u = 2 / (g + 1) * (cL + (g - 1) / 2 * uL + S); c = 2 / (g + 1) * (cL + (g - 1) / 2 * (uL - S))
                    out[:, i] = (rhoL * (c / cL) ** (2 / (g - 1)), u, pL * (c / cL) ** (2 * g / (g - 1)))
        else:
            if ps > pR:
                sR = uR + cR * np.sqrt((g + 1) / (2 * g) * ps / pR + (g - 1) / (2 * g))
                out[:, i] = (rhoR, uR, pR) if S > sR else (rhoR * ((ps / pR + (g - 1) / (g + 1)) / ((g - 1) / (g + 1) * ps / pR + 1)), us, ps)
            else:
                cs = cR * (ps / pR) ** ((g - 1) / (2 * g))
                if S > uR + cR: out[:, i] = (rhoR, uR, pR)
                elif S < us + cs: out[:, i] = (rhoR * (ps / pR) ** (1 / g), us, ps)
                else:
                    u = 2 / (g + 1) * (-cR + (g - 1) / 2 * uR + S); c = 2 / (g + 1) * (cR - (g - 1) / 2 * (uR - S))
                    out[:, i] = (rhoR * (c / cR) ** (2 / (g - 1)), u, pR * (c / cR) ** (2 * g / (g - 1)))
    return out

# ----------------------------------------------------------------------------------------------------------------------
def fast_mode_speed(Ti, Te, fA=1.0, fB=0.0, mb=4.0, zb=1.0, gi=5/3, ge=5/3, rho0=1.0):
    """Fast ion-acoustic speed of one or two uncoupled ion fluids with the ambipolar force: the largest root of
         1 = gamma_e T_e sum_s Z_s^2 n_s / (n_e (m_s v^2 - gamma_s T_s)),   n_e = sum_s Z_s n_s
       (for one ion with Z = 1: v^2 = (gamma_i p_i + gamma_e p_e) / rho)."""
    from scipy.optimize import brentq
    m = [1.0, mb]; Z = [1.0, zb]; n = [rho0 * fA, rho0 * fB / mb]
    ns = 2 if fB > 0 else 1
    ne = sum(Z[s] * n[s] for s in range(ns))
    lo = max(gi * Ti / m[s] for s in range(ns)) * (1 + 1e-12)
    g = lambda v2: ge * Te * sum(Z[s] ** 2 * n[s] / (ne * (m[s] * v2 - gi * Ti)) for s in range(ns)) - 1.0
    return np.sqrt(brentq(g, lo, lo + ge * Te * 1e3 + 1.0, xtol=1e-14))

def wave_phase_speed(d, k=2 * np.pi):
    f = plots(d)[-1]
    t, g = grid(f, ["A_rho"])
    r = g["A_rho"].mean(axis=(1, 2)); nx = len(r); x = (np.arange(nx) + 0.5) / nx
    q = r - r.mean()
    a = 2 * np.mean(q * np.sin(k * x)); b = 2 * np.mean(q * np.cos(k * x))
    return -np.arctan2(b, a) / (k * t), np.hypot(a, b)

def test_waves(exe, work, store):
    print("\n[1] fast ion-acoustic mode (one ion; two uncoupled ions with different Z/m)")
    cases = [
        ("one ion Z=1, T_e=T_i=1", dict(Ti=1.0, Te=1.0), []),
        ("one ion Z=1, T_e=4, T_i=0.5", dict(Ti=0.5, Te=4.0), []),
        ("two ions (m=1,Z=1)+(m=4,Z=2), T_e=2, T_i=1", dict(Ti=1.0, Te=2.0, fA=0.4, fB=0.6, mb=4.0, zb=2.0),
         ["problem.nspecies=2", "problem.mass_b=4", "problem.charge_b=2", "problem.fA=0.4", "problem.fB=0.6"]),
    ]
    res = []
    for name, kw, extra in cases:
        c_ex = fast_mode_speed(**kw)
        row = []
        for nx in (64, 128, 256):
            tag = "wave_%d_%s" % (nx, re.sub(r"\W+", "_", name)[:20])
            # problem.Ti / problem.Te are defined by the deck: set them by editing a copy of the deck (duplicate keys are an error)
            d = run_deck(exe, work, tag, {"problem.Ti": kw["Ti"], "problem.Te": kw["Te"]},
                         ["amr.n_cell=%d 8 1" % nx, "stop_time=%g" % (0.25 / c_ex * 1.8257), "tulip.plot_int=1000000"] + extra)
            c, amp = wave_phase_speed(d)
            row.append((nx, c, abs(c - c_ex) / c_ex))
        check(row[-1][2] < 5e-4, f"{name}: c_meas={row[-1][1]:.6f} vs c_ia={c_ex:.6f} (rel. error {row[-1][2]:.1e} at 256 cells)")
        check(row[-1][2] < row[0][2], f"{name}: error decreases with resolution ({row[0][2]:.1e} -> {row[-1][2]:.1e})")
        res.append((name, c_ex, row))
    store["wave"] = res

def run_deck(exe, work, name, overrides, args, np_ranks=1):
    """like run(), but sets keys that the deck already defines by editing a copy of the deck (duplicate keys are an error)"""
    d = os.path.join(work, name)
    shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
    lines = open(DECK).read().splitlines()
    out = []
    for ln in lines:
        key = ln.split("=")[0].strip()
        if key in overrides:
            ln = "%s = %s" % (key, overrides[key])
        out.append(ln)
    for key in overrides:
        if not any(l.split("=")[0].strip() == key for l in lines):
            out.append("%s = %s" % (key, overrides[key]))
    open(os.path.join(d, "tulip.params"), "w").write("\n".join(out) + "\n")
    r = subprocess.run(["mpirun", "-np", str(np_ranks), exe, "tulip.params"] + args, cwd=d, capture_output=True, text=True)
    open(os.path.join(d, "out.txt"), "w").write(r.stdout + r.stderr)
    if r.returncode != 0:
        print(r.stdout[-1500:], r.stderr[-1500:]); raise RuntimeError(f"run {name} failed")
    return d

# ----------------------------------------------------------------------------------------------------------------------
def test_hydrostatic(exe, work, store):
    print("\n[2] hydrostatic atmosphere (Pannekoek-Rosseland)")
    base = ["problem.mode=3", "problem.gy=5.0", "geometry.is_periodic=1 0 0", "geometry.prob_hi=0.0625 1.0 0.0625",
            "amr.n_cell=8 128 1", "amr.max_grid_size=64", "tulip.bc_ylo=reflective", "tulip.bc_yhi=reflective", "stop_time=3.0"]
    y = (np.arange(128) + 0.5) / 128
    H0 = (1.0 + 1.0) / 5.0
    out = {}
    for name, exe_v in (("evolved", exe), ("none", NONE_EXE)):
        d = run(exe_v, work, "hs_" + name, base, np_ranks=2)
        t, g = grid(plots(d)[-1], ["A_rho", "A_vy"])
        r = g["A_rho"].mean(axis=(0, 2)); v = g["A_vy"].mean(axis=(0, 2))
        m = (y > 0.1) & (y < 0.8)
        H = -1 / np.polyfit(y[m], np.log(r[m]), 1)[0]
        out[name] = (y, r, v, H)
    check(abs(out["evolved"][3] - H0) / H0 < 2e-3, f"with evolved electrons the fitted scale height is {out['evolved'][3]:.5f} (expected (T_i+T_e)/(m g) = {H0})")
    drift = np.max(np.abs(out["evolved"][1] - np.exp(-y / H0)) / np.exp(-y / H0))
    check(drift < 3e-2, f"the atmosphere stays in equilibrium for t = 3 (max relative density drift {drift:.1e}, max|u| {np.abs(out['evolved'][2]).max():.1e})")
    check(abs(out["none"][3] - H0 / 2) / (H0 / 2) < 5e-3, f"without electrons the same atmosphere collapses to H = {out['none'][3]:.4f} (= H0/2 = {H0/2})")
    store["hydro"] = (y, H0, out)

# ----------------------------------------------------------------------------------------------------------------------
def sod_args(extra):
    return ["problem.mode=1", "geometry.is_periodic=0 1 0", "geometry.prob_hi=1.0 0.04 0.04", "amr.n_cell=400 16 1",
            "amr.max_grid_size=100"] + extra

def sod_profile(d):
    t, g = grid(plots(d)[-1], ["A_rho", "A_vx", "A_pres", "p_e"])
    return t, g["A_rho"].mean(axis=(1, 2)), g["A_vx"].mean(axis=(1, 2)), g["A_pres"].mean(axis=(1, 2)), g["p_e"].mean(axis=(1, 2))

def test_shocks(exe, work, store):
    print("\n[3] shock tubes against the exact Riemann solution of the total fluid")
    x = (np.arange(400) + 0.5) / 400
    rows = []
    for R in (1, 10, 100, 1000):
        T = 0.15 / np.sqrt((1 + R) / 2.0)          # time scaled with the ion-acoustic speed: the waves stay inside the box
        d = run_deck(exe, work, "sod_R%d" % R, {}, sod_args(["problem.Ti_L=1.0", "problem.Ti_R=0.8", "problem.Te_L=%g" % R, "problem.Te_R=%g" % (0.8 * R),
                                                          "problem.rho_L=1.0", "problem.rho_R=0.125", "stop_time=%g" % T]), np_ranks=2)
        t, r, v, p, pe = sod_profile(d)
        pL, pR = 1.0 * (1 + R), 0.125 * 0.8 * (1 + R)
        ex = riemann_exact(1.0, 0, pL, 0.125, 0, pR, 5 / 3, x, t)
        l1 = np.mean(np.abs(r - ex[0]))
        rows.append((R, t, nsteps(d), l1, np.mean(np.abs(v - ex[1])) / np.abs(ex[1]).max(), x, r, v, p + pe, ex))
        check(l1 < 4e-3, f"T_e/T_i = {R}: L1 density error {l1:.4f} (exact total-fluid solution), {nsteps(d)} steps")
    store["sod"] = rows
    # equivalence with electron_model = none and doubled temperature (T_e = T_i)
    d1 = run_deck(NONE_EXE, work, "sod_none", {}, sod_args(["problem.Ti_L=2.0", "problem.Ti_R=1.6", "problem.Te_L=0", "problem.Te_R=0",
                                                    "problem.rho_L=1.0", "problem.rho_R=0.125", "stop_time=0.15"]), np_ranks=2)
    # (the plotfile of the none run has no p_e)
    t, g = grid(plots(d1)[-1], ["A_rho", "A_vx", "A_pres"])
    rn = g["A_rho"].mean(axis=(1, 2))
    r_ev = rows[0][6]
    diff = np.mean(np.abs(r_ev - rn))
    check(diff < 1e-3, f"T_e = T_i: two-temperature run vs single fluid with doubled pressure: mean |d rho| = {diff:.1e}")
    # pressure jump carried by the electrons alone
    d2 = run_deck(exe, work, "sod_eonly", {}, sod_args(["problem.rho_L=1.0", "problem.rho_R=1.0", "problem.Ti_L=1.0", "problem.Ti_R=1.0",
                                                     "problem.Te_L=10.0", "problem.Te_R=1.0", "stop_time=0.05"]), np_ranks=2)
    t, r, v, p, pe = sod_profile(d2)
    ex = riemann_exact(1.0, 0, 11.0, 1.0, 0, 2.0, 5 / 3, x, t)
    l1 = np.mean(np.abs(r - ex[0]))
    check(l1 < 1e-2 and r.min() > 0.65, f"pressure jump carried by the electrons only: L1 density error {l1:.4f}, min rho {r.min():.3f} (no oscillation)")
    store["eonly"] = (x, r, v, p + pe, ex)

# ----------------------------------------------------------------------------------------------------------------------
def integrals(f):
    ad = tupy.load(f).leaves(["A_rho", "A_vx", "A_vy", "A_vz", "A_pres", "B_rho", "B_vx", "B_vy", "B_vz", "B_pres",
                              "N_rho", "N_vx", "N_vy", "N_vz", "N_pres", "Bx", "By", "Bz", "p_e"])
    vol = ad["dV"]
    mass = 0.0; mom = np.zeros(3); en = 0.0
    for sp in ("A", "B", "N"):
        rho = ad[sp + "_rho"]; p = ad[sp + "_pres"]
        v = [ad[sp + "_v" + c] for c in "xyz"]
        mass += (rho * vol).sum()
        for k in range(3): mom[k] += (rho * v[k] * vol).sum()
        en += ((p / (5 / 3 - 1) + 0.5 * rho * sum(vv ** 2 for vv in v)) * vol).sum()
    en += (0.5 * sum(ad[c] ** 2 for c in ("Bx", "By", "Bz")) * vol).sum()
    ee = (ad["p_e"] / (5 / 3 - 1) * vol).sum()
    return mass, mom, en + ee, ee

def test_conservation(exe, work, store):
    print("\n[4] conservation (two ions Z=1,2 + neutral, evolved electrons, magnetized Orszag-Tang)")
    common = ["problem.mode=2", "problem.nspecies=2", "problem.with_neutral=1", "problem.mass_b=4", "problem.charge_b=2",
              "problem.fA=0.4", "problem.fB=0.4", "problem.fN=0.2", "geometry.prob_hi=6.283185307179586 6.283185307179586 0.5",
              "amr.n_cell=64 64 1", "geometry.is_periodic=1 1 0", "stop_time=0.3", "tulip.plot_int=1000000",
              # exact conservation of the total energy is the property of energy_correction = all (the default, shocks,
              # applies the correction only at compressive shocks and does not conserve the energy in smooth regions)
              "tulip.energy_correction=all"]
    box1 = ["problem.tag_x0=1.5", "problem.tag_x1=4.5", "problem.tag_y0=1.5", "problem.tag_y1=4.5"]
    box2 = box1 + ["problem.tag1_x0=2.5", "problem.tag1_x1=3.7", "problem.tag1_y0=2.5", "problem.tag1_y1=3.7"]
    cfgs = [("1 level", ["amr.max_level=0"]),
            ("2 levels, synchronous", ["amr.max_level=1", "tulip.subcycling=0"] + box1),
            ("2 levels, subcycled", ["amr.max_level=1", "tulip.subcycling=1"] + box1),
            ("3 levels, synchronous", ["amr.max_level=2", "tulip.subcycling=0"] + box2),
            ("3 levels, subcycled", ["amr.max_level=2", "tulip.subcycling=1"] + box2)]
    rows = []
    for name, extra in cfgs:
        d = run(exe, work, "cons_" + re.sub(r"\W+", "_", name), common + extra, np_ranks=2)
        fs = plots(d)
        m0, p0, e0, ee0 = integrals(fs[0]); m1, p1, e1, ee1 = integrals(fs[-1])
        rows.append((name, (m1 - m0) / m0, (e1 - e0) / e0, np.abs(p1 - p0).max() / (m0 * 1.0), ee0, ee1))
        check(abs(rows[-1][1]) < 1e-13 and abs(rows[-1][2]) < 1e-13 and rows[-1][3] < 1e-13,
              f"{name}: dM/M = {rows[-1][1]:.1e}, dE_tot/E_tot = {rows[-1][2]:.1e} (E_tot includes e_e), |dP|/M = {rows[-1][3]:.1e}")
    store["cons"] = rows

# ----------------------------------------------------------------------------------------------------------------------
def test_limits(exe, work, store):
    print("\n[5] documented limitations of the explicit ambipolar force")
    d = run(exe, work, "chk", ["problem.mode=4", "problem.dxc=0.0078125", "problem.chk=0.5", "amr.n_cell=128 8 1", "stop_time=2.0", "tulip.plot_int=100"])
    series = []
    for f in plots(d):
        t, g = grid(f, ["p_e", "A_vx", "A_rho"])
        pe = g["p_e"].mean(axis=(1, 2)); cb = np.array([(-1) ** i for i in range(len(pe))])
        series.append((t, 2 * np.mean(pe * cb), np.abs(g["A_vx"]).max(), np.abs(g["A_rho"] - 1).max()))
    check(abs(series[-1][1] - series[0][1]) < 1e-12 and series[-1][2] == 0.0,
          f"2-dx checkerboard of p_e: amplitude {series[0][1]:.3f} -> {series[-1][1]:.3f} at t={series[-1][0]:.1f}, max|u| = {series[-1][2]:.1e}: invisible to the ions")
    cfl = []
    for C in (0.4, 0.9, 0.99, 1.1):
        d = run(exe, work, "cfl_%g" % C, ["tulip.cfl=%g" % C, "stop_time=3.0", "problem.amp=1e-2", "amr.n_cell=128 8 1", "tulip.plot_int=1000000"])
        t, g = grid(plots(d)[-1], ["A_rho"])
        cfl.append((C, np.abs(g["A_rho"] - 1).max()))
    check(cfl[2][1] < 0.011 and cfl[3][1] > 0.05, f"stable up to CFL 0.99 (max|rho-1| {cfl[2][1]:.4f}), unstable at CFL 1.1 ({cfl[3][1]:.3f}); initial amplitude 0.01")
    # (a) open boundary: shock tubes whose waves leave the box through zero-gradient boundaries return to the exact star state
    #     (the solution after the waves have left is a uniform state); without electrons the error is smaller by about a factor 10
    x = (np.arange(400) + 0.5) / 400
    errs = {}
    cases = (("none", ["problem.Ti_L=2.0", "problem.Ti_R=1.6", "problem.Te_L=0", "problem.Te_R=0"], 2.0, 1.6, 0.45),
             ("R1", ["problem.Ti_L=1.0", "problem.Ti_R=0.8", "problem.Te_L=1.0", "problem.Te_R=0.8"], 2.0, 1.6, 0.45),
             ("R10", ["problem.Ti_L=1.0", "problem.Ti_R=0.8", "problem.Te_L=10.0", "problem.Te_R=8.0"], 11.0, 8.8, 0.15),
             ("R30", ["problem.Ti_L=1.0", "problem.Ti_R=0.8", "problem.Te_L=30.0", "problem.Te_R=24.0"], 31.0, 24.8, 0.09))
    for name, extra, tL, tR, tend in cases:
        d = run_deck(NONE_EXE if name == "none" else exe, work, "bc_" + name, {}, sod_args(extra + ["problem.rho_L=1.0", "problem.rho_R=0.125", "stop_time=%g" % tend]), np_ranks=2)
        t, g = grid(plots(d)[-1], ["A_rho"])
        ex = riemann_exact(1.0, 0, tL, 0.125, 0, 0.125 * tR, 5 / 3, x, t)
        errs[name] = np.mean(np.abs(g["A_rho"].mean(axis=(1, 2)) - ex[0]))
    check(all(errs[k] < 1e-2 for k in errs) and errs["none"] < errs["R10"],
          "open boundary, waves have left the box: L1 density error " + ", ".join(f"{k}: {errs[k]:.1e}" for k in errs))

    # (b) positivity of the ion pressure at a strong jump of p_e (waves stay inside the box): number of repair events against T_e/T_i.
    #     (b) and (c) are limitations of the total-energy scheme (energy_correction = all), in which the ion pressure is the
    #     difference E_s - rho_s u_s^2 / 2; with the default (shocks) that difference is used only at compressive shocks.
    # every repair is counted from its "[TULIP FLOOR]" line, which the solver prints only with tulip.verbose_floors = true
    EC_ALL = ["tulip.energy_correction=all", "tulip.verbose_floors=true"]
    floors = {}
    for R in (10, 30, 60, 100, 1000):
        T = 0.15 / np.sqrt((1 + R) / 2.0)
        d = run_deck(exe, work, "fl_R%d" % R, {}, sod_args(EC_ALL + ["problem.Ti_L=1.0", "problem.Ti_R=0.8", "problem.Te_L=%g" % R, "problem.Te_R=%g" % (0.8 * R),
                                                          "problem.rho_L=1.0", "problem.rho_R=0.125", "stop_time=%g" % T]), np_ranks=2)
        floors[R] = open(os.path.join(d, "out.txt")).read().count("TULIP FLOOR")
    check(floors[10] == 0 and floors[30] == 0 and floors[100] > 0,
          "ion-pressure repairs at the initial jump of p_e: " + ", ".join(f"T_e/T_i={R}: {n}" for R, n in floors.items()))

    # (c) long-time hypersonic regime: T_e/T_i = 100 with waves that left the box long ago (ions at Mach ~60, thermal energy ~2e-4 of the energy)
    d = run_deck(exe, work, "hyper_R100", {}, sod_args(EC_ALL + ["problem.Ti_L=1.0", "problem.Ti_R=0.8", "problem.Te_L=100.0", "problem.Te_R=80.0",
                                                       "problem.rho_L=1.0", "problem.rho_R=0.125", "stop_time=0.15"]), np_ranks=2)
    t, g = grid(plots(d)[-1], ["A_rho", "A_pres"])
    ex = riemann_exact(1.0, 0, 101.0, 0.125, 0, 0.125 * 80.8, 5 / 3, x, t)
    errs["hyper"] = np.mean(np.abs(g["A_rho"].mean(axis=(1, 2)) - ex[0]))
    nrep = open(os.path.join(d, "out.txt")).read().count("TULIP FLOOR")
    check(errs["hyper"] > 5e-2 and nrep > 1000,
          f"T_e/T_i = 100, long time after the waves left: L1 density error {errs['hyper']:.2f}, {nrep} ion-pressure repairs (ion thermal energy lost)")
    floors["hyper"] = nrep
    store["limits"] = (series, cfl, errs, floors)

def test_exchange(exe, work, store):
    print("\n[7] thermal exchange between the electrons and the ions through the full solver (ProblemElectronExchangeRate)")
    # one ion (Z=1, m=1), n_e = n_i = rho = 1, C = nu n: with gamma_e = gamma_i = g the temperatures obey
    #   d(T_e - T_i)/dt = -2 nu (g - 1) (T_e - T_i),  T_e + T_i = const
    nu, Te0, Ti0, g = 5.0, 2.0, 1.0, 5.0 / 3.0
    res = []
    for t_end in (0.1, 0.25, 0.5):
        d = run_deck(exe, work, "exch_%g" % t_end, {"problem.Ti": Ti0, "problem.Te": Te0},
                     ["problem.mode=5", "problem.nu_ei=%g" % nu, "amr.n_cell=8 8 1", "geometry.prob_hi=1.0 1.0 0.0625", "stop_time=%g" % t_end,
                      "tulip.plot_int=1000000", "tulip.cfl=0.4"])
        t, gd = grid(plots(d)[-1], ["A_pres", "p_e", "A_rho"])
        Ti, Te = gd["A_pres"].mean() / gd["A_rho"].mean(), gd["p_e"].mean() / gd["A_rho"].mean()
        dT = (Te0 - Ti0) * np.exp(-2 * nu * (g - 1) * t)
        Tm = 0.5 * (Te0 + Ti0)
        res.append((t, Te, Ti, Tm + 0.5 * dT, Tm - 0.5 * dT))
    err = max(max(abs(r[1] - r[3]), abs(r[2] - r[4])) for r in res)
    check(err < 5e-3, "relaxation of T_e and T_i against the analytic law (rate 2 nu (gamma-1) = %.3f): max error %.1e at t = 0.1, 0.25, 0.5; T_e + T_i conserved to %.1e" %
          (2 * nu * (g - 1), err, max(abs(r[1] + r[2] - (Te0 + Ti0)) for r in res)))
    store["exch"] = res

def test_restart(exe, work, store):
    print("\n[6] restart")
    args = ["tulip.plot_int=1000000", "problem.amp=1e-2", "amr.n_cell=128 8 1"]
    d_full = run(exe, work, "rs_full", ["stop_time=0.2"] + args)
    d1 = run(exe, work, "rs_leg", ["stop_time=0.1"] + args)
    last = os.path.basename(plots(d1)[-1])
    r = subprocess.run(["mpirun", "-np", "1", exe, "tulip.params", "stop_time=0.2", "tulip.restart=" + last] + args, cwd=d1, capture_output=True, text=True)
    check(r.returncode == 0, "restart run completes")
    _, a = grid(plots(d_full)[-1], ["A_rho", "p_e"]); _, b = grid(plots(d1)[-1], ["A_rho", "p_e"])
    e = max(np.abs(a[k] - b[k]).max() / np.abs(a[k]).max() for k in a)
    check(e < 1e-5, f"restarted run agrees with the straight run (max relative difference {e:.1e}; the last step of the first leg is clamped to the stop time)")

# ----------------------------------------------------------------------------------------------------------------------
def figures(store, figdir):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(figdir, exist_ok=True)
    # wave speed and convergence
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for name, c_ex, row in store["wave"]:
        ax[0].loglog([r[0] for r in row], [r[2] for r in row], "o-", label=name)
    ax[0].set_xlabel("cells per wavelength"); ax[0].set_ylabel("relative error of the phase speed"); ax[0].legend(fontsize=7); ax[0].grid(alpha=.3)
    ax[0].set_title("ion-acoustic wave: measured vs $c_{ia}$")
    y, H0, out = store["hydro"]
    ax[1].semilogy(y, np.exp(-y / H0), "k--", label=r"analytic $e^{-y/H}$, $H=(T_i+T_e)/mg$")
    ax[1].semilogy(y, out["evolved"][1], "C0-", label="evolved electrons, $t=3$")
    ax[1].semilogy(y, out["none"][1], "C3-", label="no electrons, $t=3$")
    ax[1].set_xlabel("y"); ax[1].set_ylabel(r"$\rho$"); ax[1].legend(fontsize=7); ax[1].grid(alpha=.3); ax[1].set_title("hydrostatic atmosphere")
    fig.tight_layout(); fig.savefig(os.path.join(figdir, "fig_electron_wave_hydrostatic.png"), dpi=150); plt.close(fig)
    # shock tubes
    rows = store["sod"]
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.4))
    for (R, t, ns, l1, l1u, x, r, v, ptot, ex) in rows:
        if R in (1, 1000):
            ax[0].plot(x, r, ".", ms=2, label=f"$T_e/T_i={R}$ ($t={t:.4f}$)")
            ax[1].plot(x, v / np.abs(ex[1]).max(), ".", ms=2)
            ax[2].plot(x, ptot / ptot.max(), ".", ms=2)
            ax[0].plot(x, ex[0], "k-", lw=.6); ax[1].plot(x, ex[1] / np.abs(ex[1]).max(), "k-", lw=.6); ax[2].plot(x, ex[2] / ptot.max(), "k-", lw=.6)
    ax[0].set_ylabel(r"$\rho$"); ax[1].set_ylabel(r"$u/u_{max}$"); ax[2].set_ylabel(r"$(p_i+p_e)/p_{max}$")
    for a in ax: a.set_xlabel("x"); a.grid(alpha=.3)
    ax[0].legend(fontsize=7); ax[0].set_title("shock tube: TULIP (dots) vs exact total fluid (line)")
    fig.tight_layout(); fig.savefig(os.path.join(figdir, "fig_electron_shock.png"), dpi=150); plt.close(fig)
    # limitations
    series, cfl, errs, floors = store["limits"]
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.4))
    ax[0].plot([s[0] for s in series], [s[1] for s in series], "o-")
    ax[0].set_ylim(0, 1.2); ax[0].set_xlabel("t"); ax[0].set_ylabel(r"amplitude of the 2-$\Delta x$ mode of $p_e$"); ax[0].grid(alpha=.3)
    ax[0].set_title(r"the 2-$\Delta x$ mode is invisible to the ions")
    ax[1].semilogy([c[0] for c in cfl], [c[1] for c in cfl], "s-"); ax[1].axhline(0.01, color="k", ls=":")
    ax[1].set_xlabel("CFL number"); ax[1].set_ylabel(r"max$|\rho-1|$ at $t=3$ (initial 0.01)"); ax[1].grid(alpha=.3)
    ax[1].set_title("stability of the explicit ambipolar force")
    ks = ["none", "R1", "R10", "R30", "hyper"]
    labels = ["no e-", r"$T_e/T_i$=1", "10", "30", "100 (long)"]
    ax[2].bar(range(len(ks)), [errs[k] for k in ks], color=["C0", "C2", "C2", "C2", "C3"])
    ax[2].set_xticks(range(len(ks))); ax[2].set_xticklabels(labels, fontsize=7)
    ax[2].set_yscale("log"); ax[2].set_ylabel(r"$L^1$ density error"); ax[2].grid(alpha=.3, axis="y")
    ax[2].set_title("open boundaries, waves have left the box")
    fig.tight_layout(); fig.savefig(os.path.join(figdir, "fig_electron_limits.png"), dpi=150); plt.close(fig)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", required=True); ap.add_argument("--work", required=True); ap.add_argument("--figs", default=None)
    ap.add_argument("--exe-none", required=True, help="electron_test built with  make ELECTRON_MODEL=None  (the electron model is fixed at build time)")
    a = ap.parse_args()
    # every run starts in a directory of its own: paths given relative to the present directory must become absolute
    for key in ("exe", "exe_none", "work", "figs"):
        if getattr(a, key):
            setattr(a, key, os.path.abspath(getattr(a, key)))
    global NONE_EXE
    NONE_EXE = a.exe_none
    os.makedirs(a.work, exist_ok=True)
    store = {}
    for t in (test_waves, test_hydrostatic, test_shocks, test_conservation, test_limits, test_exchange, test_restart):
        t(a.exe, a.work, store)
    if a.figs: figures(store, a.figs)
    print("\n%s" % ("ALL ELECTRON-MODEL VERIFICATIONS PASSED" if not FAILED else "%d CHECK(S) FAILED" % len(FAILED)))
    sys.exit(1 if FAILED else 0)

if __name__ == "__main__":
    main()
