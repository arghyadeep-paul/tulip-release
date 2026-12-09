#!/usr/bin/env python3
"""Checks a chemistry_slab run: the conservation of every element in the closed box, and the ionization state of the gas.

    python3 tools/slab_check.py <run directory> <chemistry file> [cell file]

Prints, for the first and the last plotfile of the run: the number of atoms of every element in the box and its relative change
(the box is closed: walls at x = 0 and x = L, periodic in y, so the change is round-off); and, at the last plotfile, the fraction of
every element in each of its species and the temperature in the first cell (x = 0, the optically thin edge), the middle and the
last cell (x = L, behind the column of the box). The first-cell line also gives the number density of H nuclei, the temperature
and the half-cell column of neutral H, the inputs of a photochemical-equilibrium calculation of the same cell; with [cell file], they are written there for one.
"""
import glob
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tupy  # noqa: E402

K_B = 1.380649e-16
M_U = 1.66053906660e-24


def species_of(chem):
    """[(name, mass [u], charge, element)] of the [species] blocks, in file order (masses may be expressions of [constants])."""
    text = open(chem).read()
    consts = {}
    out = []
    for block in re.split(r"\n(?=\[)", text):
        head = block.split("\n", 1)[0].strip()
        kv = dict(re.findall(r"^\s*([A-Za-z_][\w]*)\s*=\s*(.*?)\s*(?:#.*)?$", block, re.M))
        if head == "[constants]":
            for k, v in kv.items():
                if k != "ref":
                    try:
                        consts[k] = eval(v.replace("^", "**"), {"sqrt": np.sqrt}, consts)
                    except Exception:
                        pass
        m = re.match(r"\[species\s+(\S+)\]", head)
        if m:
            mass = eval(kv["mass"].replace("^", "**"), {"sqrt": np.sqrt}, consts)
            out.append((m.group(1), float(mass), float(eval(kv["charge"])), kv["element"].split(":")[0].strip()))
    return out


def main():
    run, chem = sys.argv[1], sys.argv[2]
    sp = species_of(chem)
    inputs = tupy.read_inputs(os.path.join(run, "tulip_used.inputs"))
    nH = float(inputs.get("problem.n_h_cm3", 1e8))
    L = float(inputs.get("problem.length_cm", 1e10))
    T0 = M_U * 1.0e12 / K_B                     # code temperature unit: m_u (10 km/s)^2 / k_B
    files = sorted(glob.glob(os.path.join(run, "plt_*")))
    first, last = tupy.load(files[0]), tupy.load(files[-1])
    print(f"{run}: {len(files)} plotfiles, t = {first.time} -> {last.time} code ({last.time * L / 1e6:.4g} s), step {last.step}")
    tot = {}
    for pf in (first, last):
        t = {}
        for name, m, Z, el in sp:
            t[el] = t.get(el, 0.0) + pf.get(name + "_rho").sum() / m
        tot[pf.path] = t
    print("element conservation (atoms in the box, last / first - 1):")
    worst = 0.0
    for el in tot[first.path]:
        r = tot[last.path][el] / tot[first.path][el] - 1.0
        worst = max(worst, abs(r))
        print(f"  {el:3s} {r:+.3e}")
    print(f"  largest |change| {worst:.3e}")
    nx = last.get(sp[0][0] + "_rho").shape[0]
    dx = L / nx
    for label, i in (("first cell (x = 0)", 0), ("middle cell", nx // 2), ("last cell (x = L)", nx - 1)):
        n = {name: last.get(name + "_rho")[i].mean() / m * nH for name, m, Z, el in sp}
        p = {name: last.get(name + "_pres")[i].mean() for name, m, Z, el in sp}
        npart = sum((1.0 + Z) * last.get(name + "_rho")[i].mean() / m for name, m, Z, el in sp)
        T = sum(p.values()) / npart * T0
        el_tot = {}
        for name, m, Z, el in sp:
            el_tot[el] = el_tot.get(el, 0.0) + n[name]
        print(f"{label}: T = {T:.5g} K, n_H = {el_tot['H']:.5g} cm^-3, half-cell column of neutral H {n[sp[0][0]] * dx / 2:.4g} cm^-2")
        if i == 0 and len(sys.argv) > 3:
            # the state of the first cell and the column of each species between its centre and x = 0, for an equilibrium
            # calculation of the same cell (lines: "T <K>", "<species> <n> <N>")
            with open(sys.argv[3], "w") as f:
                f.write(f"T {T:.10g}\n")
                for name, m, Z, el in sp:
                    f.write(f"{name} {n[name]:.10g} {n[name] * dx / 2:.10g}\n")
        print("   " + "  ".join(f"{name} {n[name] / el_tot[el]:.4g}" for name, m, Z, el in sp))


if __name__ == "__main__":
    main()
