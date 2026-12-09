#!/usr/bin/env python3
"""Verner's photoionization fits (subroutine phfit2): the data table of TULIP's cross-section law VERNER_TOTAL, and a Python
port of the subroutine for checking it.

    python3 chemistry/tools/verner_phfit2.py phfit2.f --header src/Physics/Chemistry/VernerPhfit2.H
    python3 chemistry/tools/verner_phfit2.py phfit2.f --sigma 26 26 8 20 100      # total cross section [Mb] at 8, 20, 100 eV

phfit2.f (version 2, 25 March 1996) is D. A. Verner's Fortran subroutine with the fits of
    Verner, Ferland, Korista & Yakovlev (1996, ApJ 465, 487): outer shells of the Opacity Project elements;
    Verner & Yakovlev (1995, A&AS 109, 125): inner shells of all elements and outer shells of the other elements;
distributed at https://www.pa.uky.edu/~verner/dima/photo/phfit2.f. The header written by --header holds every nonzero DATA
statement of the file (PH1: Eth, E0, sigma0, ya, P, yw per shell; PH2: E0, sigma0, ya, P, yw, y0, y1 per ion) and the arrays
L, NINN, NTOT, copied digit for digit; src/Physics/Chemistry/ChemistryFile.cpp evaluates them with the algorithm of phfit2
(vernerTotal), which this script also implements (sigma_total) so that the C++ can be checked against an independent reading of
the Fortran.
"""
import argparse
import math
import re
import sys


def fortran_statements(path):
    """The statements of a fixed-form Fortran file: continuation lines (non-blank column 6) joined, comments dropped."""
    out = []
    for raw in open(path, encoding="ascii", errors="replace"):
        line = raw.rstrip("\n")
        if not line or line[0] in "*cC!":
            continue
        if len(line) > 5 and line[:5].strip() == "" and line[5] not in " 0" and out:
            out[-1] += " " + line[6:].strip()
        else:
            out.append(line.strip())
    return out


def read_phfit2(path):
    """PH1[(nz, ne, is)] = 6 numbers, PH2[(nz, ne)] = 7 numbers, L (7), NINN (30), NTOT (30), as written in the file."""
    ph1, ph2, arrays = {}, {}, {}
    num = r"[-+0-9.Ee]+"
    for s in fortran_statements(path):
        m = re.match(r"DATA\s*\(PH1\(I,\s*(\d+),\s*(\d+),\s*(\d+)\),I=1,6\)\s*/(.*)/", s, re.I)
        if m:
            vals = re.findall(num, m.group(4))
            assert len(vals) == 6, s
            ph1[(int(m.group(1)), int(m.group(2)), int(m.group(3)))] = vals
            continue
        m = re.match(r"DATA\s*\(PH2\(I,\s*(\d+),\s*(\d+)\),I=1,7\)\s*/(.*)/", s, re.I)
        if m:
            vals = re.findall(num, m.group(3))
            assert len(vals) == 7, s
            ph2[(int(m.group(1)), int(m.group(2)))] = vals
            continue
        m = re.match(r"DATA\s*\((L|NINN|NTOT)\(I\),I=1,(\d+)\)\s*/(.*)/", s, re.I)
        if m:
            vals = [int(v) for v in re.findall(r"\d+", m.group(3))]
            assert len(vals) == int(m.group(2)), s
            arrays[m.group(1).upper()] = vals
    assert set(arrays) == {"L", "NINN", "NTOT"}, arrays.keys()
    return ph1, ph2, arrays


def sigma_shell(nz, ne, shell, E, ph1, ph2, arr):
    """phfit2(nz, ne, is, e, s): the partial cross section [Mb] of one shell, line by line as in the Fortran."""
    L, NINN, NTOT = arr["L"], arr["NINN"], arr["NTOT"]
    if not (1 <= nz <= 30 and 1 <= ne <= nz):
        return 0.0
    nout = NTOT[ne - 1]
    if nz == ne and nz > 18:
        nout = 7
    if nz == ne + 1 and nz in (20, 21, 22, 25, 26):
        nout = 7
    if shell > nout:
        return 0.0
    if (nz, ne, shell) not in ph1:      # no electron on that shell: "the subroutine returns s=0" (phfit2 header)
        return 0.0
    p = [float(v) for v in ph1[(nz, ne, shell)]]
    if E < p[0]:
        return 0.0
    nint = NINN[ne - 1]
    if nz in (15, 17, 19) or (nz > 20 and nz != 26):
        einn = 0.0
    elif ne < 3:
        einn = 1.0e30
    else:
        einn = float(ph1[(nz, ne, nint)][0])
    if nout > shell > nint and E < einn:
        return 0.0
    if shell <= nint or E >= einn:
        p1 = -p[4]
        y = E / p[1]
        q = -0.5 * p1 - L[shell - 1] - 5.5
        a = p[2] * ((y - 1.0) ** 2 + p[5] ** 2)
        b = math.sqrt(y / p[3]) + 1.0
        return a * y ** q * b ** p1
    o = [float(v) for v in ph2[(nz, ne)]]
    p1 = -o[3]
    q = -0.5 * p1 - 5.5
    x = E / o[0] - o[5]
    z = math.sqrt(x * x + o[6] ** 2)
    a = o[1] * ((x - 1.0) ** 2 + o[4] ** 2)
    b = 1.0 + math.sqrt(z / o[2])
    return a * z ** q * b ** p1


def sigma_total(nz, ne, E, ph1, ph2, arr):
    """Total cross section [Mb]: the sum of phfit2 over the shells 1s ... 4s."""
    return sum(sigma_shell(nz, ne, s, E, ph1, ph2, arr) for s in range(1, 8))


def write_header(path, ph1, ph2, arr):
    with open(path, "w") as f:
        f.write("""#ifndef TULIP_VERNER_PHFIT2_H
#define TULIP_VERNER_PHFIT2_H
#pragma once
/**
 * @file VernerPhfit2.H
 * @brief The data of D. A. Verner's photoionization subroutine phfit2 (version 2, 25 March 1996), for the cross-section law
 *        VERNER_TOTAL of the chemistry file: Verner, Ferland, Korista & Yakovlev (1996, ApJ 465, 487), outer shells of the
 *        Opacity Project elements; Verner & Yakovlev (1995, A&AS 109, 125), inner shells and the other outer shells.
 *
 * GENERATED by chemistry/tools/verner_phfit2.py from phfit2.f (https://www.pa.uky.edu/~verner/dima/photo/phfit2.f); do not
 * edit. Every number is the DATA statement of the Fortran file, digit for digit. Used on the host only (cross sections are
 * evaluated once per spectral bin when the chemistry file is read).
 */

namespace Tulip {
namespace Chem {
namespace VernerPhfit2 {

/// PH1(1:6, nz, ne, is): Eth [eV], E0 [eV], sigma0 [Mb], ya, P, yw of shell is (1s, 2s, 2p, 3s, 3p, 3d, 4s)
struct Shell { int nz, ne, is; double eth, e0, s0, ya, p, yw; };
/// PH2(1:7, nz, ne): E0 [eV], sigma0 [Mb], ya, P, yw, y0, y1 of the outer shell (Verner et al. 1996)
struct Outer { int nz, ne; double e0, s0, ya, p, yw, y0, y1; };

""")
        f.write("/// L(is): orbital quantum number of the shells\n")
        f.write("inline constexpr int L[7] = {" + ", ".join(map(str, arr["L"])) + "};\n")
        f.write("/// NINN(ne): the innermost shell with the inner-shell fit\n")
        f.write("inline constexpr int NINN[30] = {" + ", ".join(map(str, arr["NINN"])) + "};\n")
        f.write("/// NTOT(ne): the outer shell\n")
        f.write("inline constexpr int NTOT[30] = {" + ", ".join(map(str, arr["NTOT"])) + "};\n\n")
        f.write(f"inline constexpr Shell kShells[{len(ph1)}] = {{\n")
        for (nz, ne, s), v in sorted(ph1.items()):
            f.write(f"    {{{nz}, {ne}, {s}, " + ", ".join(v) + "},\n")
        f.write("};\n\n")
        f.write(f"inline constexpr Outer kOuter[{len(ph2)}] = {{\n")
        for (nz, ne), v in sorted(ph2.items()):
            f.write(f"    {{{nz}, {ne}, " + ", ".join(v) + "},\n")
        f.write("};\n\n} // namespace VernerPhfit2\n} // namespace Chem\n} // namespace Tulip\n\n#endif // TULIP_VERNER_PHFIT2_H\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("phfit2", help="path of phfit2.f")
    ap.add_argument("--header", help="write the C++ data header to this path")
    ap.add_argument("--sigma", nargs="+", type=float, metavar="Z N E", help="print the total cross section [Mb] of ion (Z, N electrons) at E [eV] ...")
    a = ap.parse_args()
    ph1, ph2, arr = read_phfit2(a.phfit2)
    print(f"phfit2.f: {len(ph1)} shells (PH1), {len(ph2)} outer-shell fits (PH2)", file=sys.stderr)
    if a.header:
        write_header(a.header, ph1, ph2, arr)
    if a.sigma:
        nz, ne = int(a.sigma[0]), int(a.sigma[1])
        for E in a.sigma[2:]:
            print(f"{E:.6g} {sigma_total(nz, ne, E, ph1, ph2, arr):.10e}")


if __name__ == "__main__":
    main()
