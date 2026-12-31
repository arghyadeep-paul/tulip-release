"""The wind with the base on the spherical shell against the same planet on Cartesian levels alone (run.sh).

python3 compare.py [runs directory]
All numbers come from the Cartesian cells beyond the interface (r > 1.75), which both runs have. The mass-loss rate is the mean of
rho u_r r^2 over a spherical layer, times 4 pi. Without the field the exact rate is that of the steady wind (Parker.H).
"""
import glob, os, re, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "../../postprocessing"))
import tupy

RUNS = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "runs")
LAYERS = [(1.85, 2.35), (2.6, 4.8), (5.2, 7.5)]          # inside one level each


def cells(run, w):
    c = tupy.load(f"{RUNS}/{run}/plt{w:05d}").leaves(["gas_rho", "gas_vx", "gas_vy", "gas_vz", "gas_pres", "Bx", "By", "Bz"])
    c["r"] = np.sqrt(c["x"] ** 2 + c["y"] ** 2 + c["z"] ** 2)
    c["ur"] = (c["x"] * c["gas_vx"] + c["y"] * c["gas_vy"] + c["z"] * c["gas_vz"]) / c["r"]
    return c


def rate(c, a, b):
    m = (c["r"] > a) & (c["r"] < b)
    return 4 * np.pi * np.sum((c["gas_rho"] * c["ur"] * c["r"] ** 2 * c["dV"])[m]) / np.sum(c["dV"][m])


def wall(run, t):
    s = open(f"{RUNS}/{run}/log").read()
    return sum(float(w) for q, w in re.findall(r"^Step\s+\d+ \| t = (\S+).*?wall (\S+) s", s, re.M) if float(q) <= t * (1 + 1e-9))


for case in ("nofield", "dipole"):
    n = {r: len(glob.glob(f"{RUNS}/{r}_{case}/plt[0-9]*[0-9]/Header")) for r in ("shell", "cart")}
    if min(n.values()) < 2: continue
    exact = float(re.search(r"mass-loss rate without the field (\S+)", open(f"{RUNS}/shell_{case}/log").read()).group(1))
    last = min(n.values()) - 1
    print(f"--- {case}: steady wind without the field {exact:.5f}")
    print("mass-loss rate in the layers " + ", ".join(f"{a}-{b}" for a, b in LAYERS))
    for w in range(max(0, last - 3), last + 1):
        t = tupy.load(f"{RUNS}/shell_{case}/plt{w:05d}").time
        m = {r: np.array([rate(cells(f"{r}_{case}", w), a, b) for a, b in LAYERS]) for r in n}
        print(f"t = {t:5.2f}  shell " + " ".join(f"{x:.5f}" for x in m["shell"]) + "   Cartesian " + " ".join(f"{x:.5f}" for x in m["cart"]) +
              "   shell/Cartesian - 1: " + " ".join(f"{x:+.2%}" for x in m["shell"] / m["cart"] - 1))
    s, c = cells(f"shell_{case}", last), cells(f"cart_{case}", last)
    # the same cells of both runs: every cell beyond the interface that is a leaf of both
    ks, kc = (np.round(np.stack([q["x"], q["y"], q["z"]]) * 256).astype(np.int64) for q in (s, c))
    key = lambda k: (k[0] + 2 ** 19) + ((k[1] + 2 ** 19) << 20) + ((k[2] + 2 ** 19) << 40)
    _, i, j = np.intersect1d(key(ks), key(kc), return_indices=True)
    keep = s["r"][i] > 1.75
    i, j = i[keep], j[keep]
    v = s["dV"][i]
    d = lambda q: np.abs(s[q][i] - c[q][j])
    vec = lambda p, a, k: np.sqrt(sum(a[p + x][k] ** 2 for x in "xyz"))
    du = np.sqrt(sum((s["gas_v" + x][i] - c["gas_v" + x][j]) ** 2 for x in "xyz"))
    print(f"mean difference over {len(i)} common cells: density {np.sum(v * d('gas_rho') / c['gas_rho'][j]) / v.sum():.2%}, "
          f"velocity {np.sum(v * du) / np.sum(v * vec('gas_v', c, j)):.2%}, pressure {np.sum(v * d('gas_pres') / c['gas_pres'][j]) / v.sum():.2%}" +
          (f", field {np.sum(v * np.sqrt(sum((s['B' + x][i] - c['B' + x][j]) ** 2 for x in 'xyz'))) / np.sum(v * vec('B', c, j)):.2%}" if case == "dipole" else ""))
    a, b = wall(f"shell_{case}", t), wall(f"cart_{case}", t)
    print(f"wall time to t = {t:.2f}: shell {a:.0f} s, Cartesian {b:.0f} s, ratio {b / a:.1f}")
