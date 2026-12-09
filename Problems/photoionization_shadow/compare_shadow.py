"""Shadow verification of the generic photoionization module on AMR grids.

Usage:  python3 compare_shadow.py <amr_plotfile> <uniform_fine_plotfile>

The AMR run (amr.max_level = 2, disc resolved on the finest level, a second refined patch downstream)
and the reference run (amr.max_level = 0 with n_cell at the finest resolution) must agree in the plotfile
field `rad_flux` once the reference is averaged onto the coarse cells: the coarse levels see the area
average of the resolved shadow (photon conservation across coarse-fine boundaries).
"""
import os
import sys
import numpy as np

try:
    import tupy
except ImportError:
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "postprocessing"))
    import tupy

amr = tupy.load(sys.argv[1]).get("rad_flux", level=0)
ref = tupy.load(sys.argv[2]).get("rad_flux", level=0)
r = ref.shape[0] // amr.shape[0]
ref_blocks = ref.reshape(amr.shape[0], r, amr.shape[1], r).mean(axis=(1, 3))
diff = np.abs(amr - ref_blocks)
print(f"coarse grid {amr.shape}, reference block factor {r}")
print(f"max |rad_flux(AMR) - blockmean(rad_flux(uniform fine))| = {diff.max():.3e}")
print(f"shadow depth: min rad_flux AMR {amr.min():.4f}, reference {ref.min():.4f}")
print("PASS" if diff.max() < 1.0e-12 else "FAIL")
sys.exit(0 if diff.max() < 1.0e-12 else 1)
