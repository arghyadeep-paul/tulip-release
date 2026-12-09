"""
tupy -- read TULIP plotfiles into NumPy arrays.

A single file with no dependency other than NumPy. Copy tupy.py next to your analysis script and import it:

    import tupy

    pf = tupy.load("plt_00100")
    print(pf)                                   # dimension, time, levels, fields
    rho = pf.get("H+_rho")                      # whole domain, finest level present
    rho1 = pf.get("H+_rho", level=1)            # whole domain at the resolution of level 1
    sub = pf.get("H+_rho", level=3, region=[(-2.0, 2.0), (-1.0, 1.0)])   # part of the domain, level 3
    x, y = pf.coords(level=3, region=[(-2.0, 2.0), (-1.0, 1.0)])          # cell centres of `sub`
    cut = pf.get("Bz", region=[None, None, 0.0])                         # 3D data: the plane z = 0 (a 2D array)

Arrays are indexed [i, j, k] with i along x (shape (nx, ny) in 2D, (nx, ny, nz) in 3D), the convention of
numpy.meshgrid(..., indexing="ij"); use arr.T with matplotlib's imshow / pcolormesh(x, y, arr.T).

Composite data. A plotfile holds every level 0..finest on the regions where it exists. get(field, level=L) returns a
uniform array with the cell size of level L: every cell takes the value of the finest level <= L that covers it, and a
coarser value is copied unchanged into the r^dim cells of level L that it contains (piecewise-constant, no interpolation).
Where a level exists, the coarser levels below it hold the average of the finer data (the state is averaged down at
the end of every step), so a coarse level is a lower-resolution view of the whole run; the exception are the cells
inside an immersed body, which every level resets to the body state on its own. Levels finer than L are not read.
For sums and integrals over the whole hierarchy (mass, fluxes), leaves() returns every cell not covered by a finer
level, each once.

Values are in the code units of the run. Units converts them to CGS from the four scales of the problem (the same
relations as CodeUnits in src/Core/Units.H). read_inputs() reads the tulip_used.inputs file that every run writes.
"""

import glob
import os
import re

import numpy as np

__all__ = ["load", "Plotfile", "series", "read_inputs", "Units"]
__version__ = "0.5"


# ----------------------------------------------------------------------------------------------------------------------
# plotfile structure
# ----------------------------------------------------------------------------------------------------------------------

_BOX_RE = re.compile(r"\(\(([-\d,\s]+)\)\s*\(([-\d,\s]+)\)\s*\(([-\d,\s]+)\)\)")


def _ints(text):
    return tuple(int(v) for v in re.split(r"[,\s]+", text.strip()) if v)


class _Level:
    """Boxes of one level and where their data are stored."""

    def __init__(self, path, level, dim):
        with open(os.path.join(path, "Cell_H")) as f:
            text = f.read()
        head, _, rest = text.partition("FabOnDisk:")
        boxes = [m.groups() for m in _BOX_RE.finditer(head)]
        self.lo = np.array([_ints(b[0])[:dim] for b in boxes], dtype=np.int64).reshape(-1, dim)
        self.hi = np.array([_ints(b[1])[:dim] for b in boxes], dtype=np.int64).reshape(-1, dim)
        self.files = []
        for line in ("FabOnDisk:" + rest).splitlines():
            if line.startswith("FabOnDisk:"):
                name, offset = line.split()[1:3]
                self.files.append((os.path.join(path, name), int(offset)))
        if len(self.files) != len(self.lo):
            raise ValueError("level %d: %d boxes but %d data records in %s/Cell_H"
                             % (level, len(self.lo), len(self.files), path))
        self.level = level

    def __len__(self):
        return len(self.lo)


class Plotfile:
    """One TULIP (AMReX) plotfile directory. Use tupy.load(path)."""

    def __init__(self, path):
        self.path = os.path.abspath(path)
        header = os.path.join(self.path, "Header")
        if not os.path.isfile(header):
            raise FileNotFoundError("no plotfile at %s (Header missing)" % self.path)
        with open(header) as f:
            lines = [ln.strip() for ln in f]
        n = 0

        def nxt():
            nonlocal n
            n += 1
            return lines[n - 1]

        self.version = nxt()
        nvars = int(nxt())
        #: names of the stored variables, in file order
        self.fields = [nxt() for _ in range(nvars)]
        #: number of space dimensions (2 or 3; 1 for a 1D build)
        self.dim = int(nxt())
        #: simulation time (code units)
        self.time = float(nxt())
        #: finest level present in the file (levels are 0..finest_level)
        self.finest_level = int(nxt())
        self.domain_lo = np.array(nxt().split(), dtype=float)
        self.domain_hi = np.array(nxt().split(), dtype=float)
        ratios = nxt().split()
        #: refinement ratio between level l and l+1 (ratio[l]); the same along every direction
        self.ref_ratio = [int(r) for r in ratios][: self.finest_level]
        domains = [m.groups() for m in _BOX_RE.finditer(nxt())]
        #: number of cells of the whole domain along each direction, per level
        self.domain_cells = [np.array(_ints(d[1])[: self.dim]) - np.array(_ints(d[0])[: self.dim]) + 1
                             for d in domains[: self.finest_level + 1]]
        steps = nxt().split()
        #: step count of the run when the file was written
        self.step = int(steps[0]) if steps else 0
        self._dx = [np.array(nxt().split(), dtype=float)[: self.dim] for _ in range(self.finest_level + 1)]
        #: coordinate system (0: Cartesian)
        self.coord_sys = int(nxt())
        self._levels = {}

    # -- description ---------------------------------------------------------------------------------------------------

    def __repr__(self):
        cells = " ".join("x".join(str(c) for c in self.domain_cells[l]) for l in range(self.finest_level + 1))
        return ("Plotfile('%s', %dD, time=%.6g, step=%d, levels=0..%d, cells per level: %s, %d fields)"
                % (os.path.basename(self.path), self.dim, self.time, self.step, self.finest_level, cells,
                   len(self.fields)))

    @property
    def species(self):
        """Names of the fluid species (variables named <species>_rho)."""
        return [f[:-4] for f in self.fields if f.endswith("_rho")]

    def dx(self, level=None):
        """Cell size of a level (array of length dim)."""
        return self._dx[self._level(level)].copy()

    def boxes(self, level=None):
        """Physical extent of every box of a level: list of (lo, hi) arrays of length dim."""
        lev = self._read_level(self._level(level))
        dx = self._dx[lev.level]
        return [(self.domain_lo + lo * dx, self.domain_lo + (hi + 1) * dx) for lo, hi in zip(lev.lo, lev.hi)]

    # -- data ----------------------------------------------------------------------------------------------------------

    def get(self, field, level=None, region=None):
        """
        Uniform array of one variable (or a dict of arrays if `field` is a list of names).

        level   resolution of the result: 0 .. finest_level; None or -1: the finest level in the file.
        region  part of the domain, one entry per direction, each either
                  None          the whole extent of the domain,
                  (lo, hi)      every cell of `level` that overlaps [lo, hi] (physical coordinates),
                  a number c    the single layer of cells that contains c; that direction is removed from the result
                                (in 3D, region=[None, None, 0.0] gives the 2D plane z = 0).
                None: the whole domain.
        """
        if not isinstance(field, str):
            return {f: self.get(f, level, region) for f in field}
        if field not in self.fields:
            raise KeyError("no variable '%s' in %s; variables: %s" % (field, self.path, ", ".join(self.fields)))
        L = self._level(level)
        ilo, ihi, squeeze = self._index_range(L, region)
        comp = self.fields.index(field)
        out = np.full(tuple(ihi - ilo + 1), np.nan)
        for l in range(L + 1):
            r = self._ratio(l, L)
            clo, chi = ilo // r, ihi // r
            lev = self._read_level(l)
            hit = np.all(lev.lo <= chi, axis=1) & np.all(lev.hi >= clo, axis=1)
            for b in np.nonzero(hit)[0]:
                blo, bhi = lev.lo[b], lev.hi[b]
                olo, ohi = np.maximum(blo, clo), np.minimum(bhi, chi)
                data = self._read_fab(lev, b, comp)
                sub = data[tuple(slice(a, c + 1) for a, c in zip(olo - blo, ohi - blo))]
                if r > 1:
                    for ax in range(self.dim):
                        sub = np.repeat(sub, r, axis=ax)
                # fine index range covered by sub, cut to the requested range
                flo, fhi = olo * r, (ohi + 1) * r - 1
                tlo, thi = np.maximum(flo, ilo), np.minimum(fhi, ihi)
                src = tuple(slice(a, c + 1) for a, c in zip(tlo - flo, thi - flo))
                dst = tuple(slice(a, c + 1) for a, c in zip(tlo - ilo, thi - ilo))
                out[dst] = sub[src]
        if squeeze:
            out = out.squeeze(axis=tuple(squeeze))
        return out

    def coords(self, level=None, region=None):
        """Cell-centre coordinates of the array that get(field, level, region) returns: a tuple, one 1D array per kept
        direction."""
        L = self._level(level)
        ilo, ihi, squeeze = self._index_range(L, region)
        dx = self._dx[L]
        return tuple(self.domain_lo[d] + (np.arange(ilo[d], ihi[d] + 1) + 0.5) * dx[d]
                     for d in range(self.dim) if d not in squeeze)

    def edges(self, level=None, region=None):
        """Cell-edge coordinates (one more value than coords) of the array that get(field, level, region) returns."""
        L = self._level(level)
        ilo, ihi, squeeze = self._index_range(L, region)
        dx = self._dx[L]
        return tuple(self.domain_lo[d] + np.arange(ilo[d], ihi[d] + 2) * dx[d]
                     for d in range(self.dim) if d not in squeeze)

    def level_map(self, level=None, region=None):
        """Integer array, same shape as get(..., level, region): the level each value comes from."""
        L = self._level(level)
        ilo, ihi, squeeze = self._index_range(L, region)
        out = np.zeros(tuple(ihi - ilo + 1), dtype=np.int8)
        for l in range(1, L + 1):
            r = self._ratio(l, L)
            lev = self._read_level(l)
            for blo, bhi in zip(lev.lo, lev.hi):
                tlo, thi = np.maximum(blo * r, ilo), np.minimum((bhi + 1) * r - 1, ihi)
                if np.all(tlo <= thi):
                    out[tuple(slice(a, c + 1) for a, c in zip(tlo - ilo, thi - ilo))] = l
        if squeeze:
            out = out.squeeze(axis=tuple(squeeze))
        return out

    def leaves(self, fields, region=None, max_level=None):
        """
        Every cell of the hierarchy that is not covered by a finer level (levels 0..max_level, default the finest), as
        flat arrays: a dict with the requested fields and 'x', 'y' (, 'z') cell centres, 'dV' cell volume (area in 2D),
        'level'. Sums over these cells count every point of the domain once at its best resolution, e.g. the total mass
        np.sum(c['H_rho'] * c['dV']). region: as in get() but numbers are not allowed; a cell is kept if its centre lies
        in the region.
        """
        if isinstance(fields, str):
            fields = [fields]
        for f in fields:
            if f not in self.fields:
                raise KeyError("no variable '%s' in %s" % (f, self.path))
        top = self._level(max_level)
        bounds = [(-np.inf, np.inf)] * self.dim
        if region is not None:
            if len(region) != self.dim or any(r is not None and np.isscalar(r) for r in region):
                raise ValueError("leaves: region needs one (lo, hi) or None per direction")
            bounds = [(-np.inf, np.inf) if r is None else (float(r[0]), float(r[1])) for r in region]
        names = list(fields) + ["x", "y", "z"][: self.dim] + ["dV", "level"]
        parts = {k: [] for k in names}
        for l in range(top + 1):
            lev = self._read_level(l)
            dx = self._dx[l]
            fine = self._read_level(l + 1) if l < top else None
            r = self.ref_ratio[l] if l < top else 1
            for b, (blo, bhi) in enumerate(zip(lev.lo, lev.hi)):
                xlo = self.domain_lo + blo * dx
                xhi = self.domain_lo + (bhi + 1) * dx
                if any(xhi[d] <= bounds[d][0] or xlo[d] >= bounds[d][1] for d in range(self.dim)):
                    continue
                shape = tuple(bhi - blo + 1)
                keep = np.ones(shape, dtype=bool)
                if fine is not None:
                    flo, fhi = fine.lo // r, fine.hi // r
                    hit = np.all(flo <= bhi, axis=1) & np.all(fhi >= blo, axis=1)
                    for a, c in zip(flo[hit], fhi[hit]):
                        a, c = np.maximum(a, blo) - blo, np.minimum(c, bhi) - blo
                        keep[tuple(slice(i, j + 1) for i, j in zip(a, c))] = False
                centres = np.meshgrid(*[self.domain_lo[d] + (np.arange(blo[d], bhi[d] + 1) + 0.5) * dx[d]
                                        for d in range(self.dim)], indexing="ij")
                for d in range(self.dim):
                    keep &= (centres[d] >= bounds[d][0]) & (centres[d] <= bounds[d][1])
                if not keep.any():
                    continue
                for f in fields:
                    parts[f].append(self._read_fab(lev, b, self.fields.index(f))[keep])
                for d, name in enumerate(["x", "y", "z"][: self.dim]):
                    parts[name].append(centres[d][keep])
                n = int(keep.sum())
                parts["dV"].append(np.full(n, float(np.prod(dx))))
                parts["level"].append(np.full(n, l, dtype=np.int8))
        return {k: (np.concatenate(v) if v else np.empty(0)) for k, v in parts.items()}

    def patches(self, field, level=None):
        """The stored data of one level, box by box, without any composite: list of (lo, hi, array), lo and hi the
        physical corners of the box."""
        lev = self._read_level(self._level(level))
        if field not in self.fields:
            raise KeyError("no variable '%s' in %s" % (field, self.path))
        comp = self.fields.index(field)
        dx = self._dx[lev.level]
        return [(self.domain_lo + lo * dx, self.domain_lo + (hi + 1) * dx, self._read_fab(lev, b, comp))
                for b, (lo, hi) in enumerate(zip(lev.lo, lev.hi))]

    # -- internals -----------------------------------------------------------------------------------------------------

    def _level(self, level):
        if level is None or level == -1:
            return self.finest_level
        level = int(level)
        if not 0 <= level <= self.finest_level:
            raise ValueError("level %d not in this plotfile (levels 0..%d)" % (level, self.finest_level))
        return level

    def _ratio(self, coarse, fine):
        r = 1
        for l in range(coarse, fine):
            r *= self.ref_ratio[l]
        return r

    def _index_range(self, L, region):
        n = self.domain_cells[L]
        dx = self._dx[L]
        ilo, ihi, squeeze = np.zeros(self.dim, dtype=np.int64), n.astype(np.int64) - 1, []
        if region is None:
            return ilo, ihi, squeeze
        if len(region) != self.dim:
            raise ValueError("region needs one entry per direction (%d), got %d" % (self.dim, len(region)))
        for d, r in enumerate(region):
            if r is None:
                continue
            if np.isscalar(r):
                i = int(np.floor((r - self.domain_lo[d]) / dx[d]))
                if not 0 <= i < n[d]:
                    raise ValueError("coordinate %g outside the domain along direction %d" % (r, d))
                ilo[d] = ihi[d] = i
                squeeze.append(d)
                continue
            a, b = float(r[0]), float(r[1])
            if b < a:
                raise ValueError("region along direction %d: hi < lo" % d)
            # cells that overlap [a, b]; a cell edge exactly at a or b does not count as overlap
            i0 = int(np.floor((a - self.domain_lo[d]) / dx[d] + 1e-10))
            i1 = int(np.ceil((b - self.domain_lo[d]) / dx[d] - 1e-10)) - 1
            i0, i1 = max(i0, 0), min(max(i1, i0), n[d] - 1)
            if i0 > i1:
                raise ValueError("region along direction %d is outside the domain" % d)
            ilo[d], ihi[d] = i0, i1
        return ilo, ihi, squeeze

    def _read_level(self, l):
        if l not in self._levels:
            self._levels[l] = _Level(os.path.join(self.path, "Level_%d" % l), l, self.dim)
        return self._levels[l]

    def _read_fab(self, lev, b, comp):
        fname, offset = lev.files[b]
        with open(fname, "rb") as f:
            f.seek(offset)
            header = f.readline().decode("ascii", "replace")
            m = re.match(r"FAB\s*\(\((\d+),\s*\((\d+)[^)]*\)\),\((\d+),\s*\(([\d\s]+)\)\)\)(.*)\s+(\d+)\s*$", header)
            if m is None:
                raise ValueError("unknown data record in %s at %d: %s" % (fname, offset, header[:80]))
            bits = int(m.group(2))
            order = [int(v) for v in m.group(4).split()]
            endian = "<" if order[0] == len(order) else ">"
            dtype = np.dtype("%sf%d" % (endian, bits // 8))
            npts = int(np.prod(lev.hi[b] - lev.lo[b] + 1))
            f.seek(comp * npts * dtype.itemsize, os.SEEK_CUR)
            data = np.fromfile(f, dtype=dtype, count=npts)
        shape = tuple(lev.hi[b] - lev.lo[b] + 1)
        # stored with x fastest (Fortran order)
        return data.reshape(shape, order="F").astype(np.float64)


def load(path):
    """Open a plotfile directory (reads only the headers; data are read by get)."""
    return Plotfile(path)


def series(pattern="plt*"):
    """Plotfile directories matching a glob pattern (or given as a list of paths), sorted by their number."""
    paths = glob.glob(pattern) if isinstance(pattern, str) else list(pattern)
    paths = [p for p in paths if os.path.isfile(os.path.join(p, "Header"))]

    def key(p):
        m = re.search(r"(\d+)\D*$", os.path.basename(os.path.normpath(p)))
        return (int(m.group(1)) if m else -1, p)

    return sorted(paths, key=key)


# ----------------------------------------------------------------------------------------------------------------------
# run parameters and units
# ----------------------------------------------------------------------------------------------------------------------

def read_inputs(path="tulip_used.inputs"):
    """Parameters of a deck or of tulip_used.inputs as a dict {key: value}; a value is an int, a float, a string, or a
    list of these if the key has several."""
    params = {}
    with open(path) as f:
        for line in f:
            line = line.split("#", 1)[0].strip()
            if "=" not in line:
                continue
            key, val = (s.strip() for s in line.split("=", 1))
            items = [_number(v) for v in re.findall(r'"[^"]*"|\S+', val)]
            params[key] = items[0] if len(items) == 1 else items
    return params


def _number(v):
    v = v.strip('"')
    for t in (int, float):
        try:
            return t(v)
        except ValueError:
            pass
    return v


class Units:
    """
    Code units -> CGS. Four scales define the code units (src/Core/Units.H, class CodeUnits): length L0 [cm], mass
    density rho0 [g cm^-3], velocity v0 [cm s^-1] and m_unit [g], the mass of a particle of code mass 1. Then

        n0 = rho0 / m_unit, t0 = L0 / v0, P0 = rho0 v0^2, e0 = m_unit v0^2, T0 = e0 / k_B, B0 = sqrt(4 pi P0)

    (B0: the code field B has the energy density B^2 / 2, so B[G] = B * sqrt(4 pi P0)). Multiply a code value by the
    scale of its kind, e.g. u.T0 * pf.get("H+_temp") is the temperature in K.
    """

    k_B = 1.380649e-16          # erg / K (CODATA 2018, as in src/Core/Units.H)
    m_u = 1.6605390666e-24      # g
    m_p = 1.67262192369e-24     # g

    def __init__(self, L0, rho0, v0, m_unit=1.6605390666e-24):
        self.L0, self.rho0, self.v0, self.m_unit = float(L0), float(rho0), float(v0), float(m_unit)
        self.n0 = self.rho0 / self.m_unit
        self.t0 = self.L0 / self.v0
        self.P0 = self.rho0 * self.v0 ** 2
        self.e0 = self.m_unit * self.v0 ** 2
        self.T0 = self.e0 / self.k_B
        self.B0 = np.sqrt(4.0 * np.pi * self.P0)

    def __repr__(self):
        return ("Units(L0=%g cm, rho0=%g g/cm^3, v0=%g cm/s, m_unit=%g g; t0=%g s, n0=%g cm^-3, T0=%g K, B0=%g G)"
                % (self.L0, self.rho0, self.v0, self.m_unit, self.t0, self.n0, self.T0, self.B0))


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("usage: python tupy.py <plotfile> [...]   (prints the contents of each plotfile)")
        sys.exit(1)
    for p in sys.argv[1:]:
        pf = load(p)
        print(pf)
        for l in range(pf.finest_level + 1):
            print("  level %d: %d boxes, dx = %s" % (l, len(pf._read_level(l)), " ".join("%g" % v for v in pf.dx(l))))
        print("  fields: " + " ".join(pf.fields))
