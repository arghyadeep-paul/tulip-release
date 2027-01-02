#!/usr/bin/env python3
"""Mass-loss rate of the planet of hydrogen_escape_2D (and hydrogen_escape_2D_ambipolar) from plotfiles.

    python3 calculate_mass_loss.py plt_00040 plt_00044 ...       (run in the directory of the run)
    python3 calculate_mass_loss.py --radii 2,3,4.5,6 --inputs tulip_used.inputs plt_*

The 2D mass-loss rate of Gillet et al. (2025, Sect. 3.3) through a circle of radius r around the planet:

    Mdot_2D(r) = (closed integral of rho v_r r dtheta) * 2 R_p

i.e. the flux through a cylinder of height 2 R_p. The integral is the sum of rho v.r_hat dA / w over the cells of the ring
|r_cell - r| < w / 2 (w = --width in R_p), every point of the domain counted once at its finest level (tupy leaves), and
rho v is summed over the species (H+ and H). Output in g/s; the code units come from tulip_used.inputs (written by every run)
if it exists, else from the defaults of HydrogenSetup.H.

Needs numpy and tupy.py (postprocessing/ of the TULIP tree; found there automatically, or copy it next to this script).
"""
import argparse
import math
import os
import sys

import numpy as np

try:
    import tupy
except ImportError:
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "postprocessing"))
    import tupy

G_CGS = 6.67430e-8          # HydrogenSetup.H
M_JUP = 1.89813e30
SPECIES = ("H+", "H")


def code_units(inputs_path):
    """rho0, L0, V0, t0 [CGS] of the run (HydrogenSetup.H: L0 = R_p, V0 = sqrt(G M_p / R_p))."""
    keys = {"problem.L0_cgs": 3.85e9, "problem.rho0_cgs": 1.326e-10, "problem.planet_mass_MJ": 0.05}
    if inputs_path and os.path.exists(inputs_path):
        params = tupy.read_inputs(inputs_path)
        for k in keys:
            if k in params:
                keys[k] = float(params[k])
    L0 = keys["problem.L0_cgs"]
    V0 = math.sqrt(G_CGS * keys["problem.planet_mass_MJ"] * M_JUP / L0)
    return keys["problem.rho0_cgs"], L0, V0, L0 / V0


def ring_fluxes(pf, radii, width):
    """Net and outward Mdot_2D (code units) through each circle."""
    rmax = max(radii) + width
    names = []
    for sp in SPECIES:
        names += [sp + "_rho"] + ([sp + "_vx", sp + "_vy"] if sp + "_vx" in pf.fields else [sp + "_mx", sp + "_my"])
    c = pf.leaves(names, region=[(-rmax, rmax), (-rmax, rmax)])
    x, y, da = c["x"], c["y"], c["dV"]
    r = np.hypot(x, y)
    mr = np.zeros_like(r)
    for sp in SPECIES:
        if sp + "_vx" in c:
            mx, my = c[sp + "_rho"] * c[sp + "_vx"], c[sp + "_rho"] * c[sp + "_vy"]
        else:
            mx, my = c[sp + "_mx"], c[sp + "_my"]
        mr += (mx * x + my * y) / np.maximum(r, 1e-300)
    out = []
    for R in radii:
        sel = np.abs(r - R) < 0.5 * width
        if not np.any(sel):
            out.append((float("nan"), float("nan")))
            continue
        net = np.sum(mr[sel] * da[sel]) / width * 2.0
        outward = np.sum(np.maximum(mr[sel], 0.0) * da[sel]) / width * 2.0
        out.append((net, outward))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("plotfiles", nargs="+")
    ap.add_argument("--radii", default="2,3,4.5,6", help="circle radii [R_p], comma-separated")
    ap.add_argument("--width", type=float, default=0.05, help="ring width [R_p]")
    ap.add_argument("--inputs", default="tulip_used.inputs", help="tulip_used.inputs of the run (code units)")
    args = ap.parse_args()
    radii = [float(v) for v in args.radii.split(",")]
    rho0, L0, V0, t0 = code_units(args.inputs)
    mdot_unit = rho0 * V0 * L0 * L0
    print(f"# code units: rho0 {rho0:.4e} g/cm3, L0 {L0:.4e} cm, V0 {V0:.4e} cm/s, t0 {t0:.2f} s; Mdot unit {mdot_unit:.4e} g/s")
    print("# plotfile          t [t0]   " + "  ".join(f"net({R:g}) [g/s]  out({R:g}) [g/s]" for R in radii))
    for path in tupy.series(args.plotfiles):
        pf = tupy.load(path)
        res = ring_fluxes(pf, radii, args.width)
        cols = "  ".join(f"{n * mdot_unit:14.4e}  {o * mdot_unit:14.4e}" for n, o in res)
        print(f"{os.path.basename(path.rstrip('/')):18s} {pf.time:8.3f}  {cols}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
