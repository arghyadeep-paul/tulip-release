#!/usr/bin/env python3
"""Writes the complete content of TULIP chemistry files (format 2) as LaTeX for the documentation: every block with every key as
written in the file, its reference, and the comments of the file around it (the derivations, conversions and choices).
Nothing is summarised or recomputed, so the documentation shows exactly what the files contain.

    python3 chemistry/tools/chem_to_latex.py OUT.tex FILE.chem [FILE.chem ...] [--bib references.bib]
        [--title "chapter title"] [--label ch:label] [--intro "LaTeX"] [--name FILE.chem=shown/path ...]

The output is a chapter with one section per file. A section holds the header comment of the file and then its blocks,
grouped by type (network, constants, species, reactions, spectrum, tables, absorbers, photoelectrons, cooling, collisions,
electron collisions, any other type) and in the order of the file within a type. With --bib, a last section lists for each
file the publications that its references and comments cite.

Values of keys are printed as written. The comments are typeset: formulas written in plain text (T^1/2, 2e5, He++, 1335 A,
nu_in = ...) become LaTeX. Phrases that the general rules cannot read are listed in PHRASES; a comment that still holds a
raw ^ or _ after the conversion is reported on stderr, so that a phrase can be added for it.
"""
import argparse
import re
import sys

ORDER = ["network", "constants", "species", "reaction", "spectrum", "table", "bin", "photoionization", "photoelectrons",
         "cooling", "collisions", "collision", "electron_collisions", "electron_collision"]
TITLES = {"network": "Network", "constants": "Constants", "species": "Species", "reaction": "Reactions",
          "spectrum": "Spectrum", "bin": "Spectral bins", "photoionization": "Absorbers (photoionization)",
          "photoelectrons": "Photoelectrons", "cooling": "Cooling", "collisions": "Collisions (defaults)",
          "collision": "Collision laws of the pairs", "electron_collisions": "Electron collisions (defaults)",
          "electron_collision": "Electron collisions of the species", "table": "Tables"}
SPECIES_KEYS = ["mass", "charge", "gamma", "element", "thermal", "trace", "level", "polarizability"]
RULE = re.compile(r"^#\s*[=\-~*#]{5,}\s*$")
BLOCK = re.compile(r"^\[\s*([A-Za-z_]+)\s*([^\]]*)\]\s*(#.*)?$")
KEY = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$")


def tex(s):
    """Escapes text for LaTeX (ASCII input)."""
    out = []
    for ch in s:
        if ch == "\\":
            out.append(r"\textbackslash{}")
        elif ch in "&%$#_{}":
            out.append("\\" + ch)
        elif ch == "~":
            out.append(r"\textasciitilde{}")
        elif ch == "^":
            out.append(r"\textasciicircum{}")
        elif ch == "<":
            out.append(r"\textless{}")
        elif ch == ">":
            out.append(r"\textgreater{}")
        elif ch == "|":
            out.append(r"\textbar{}")
        else:
            out.append(ch)
    return "".join(out)


def ttx(s):
    """Escaped typewriter text that may break after commas, slashes and operators (values of keys)."""
    t = tex(s)
    for a in (",", "/", "*"):
        t = t.replace(a, a + r"\allowbreak{}")
    t = re.sub(r"(?<![eE])\+", r"+\\allowbreak{}", t)     # not inside a number such as 2.660E+03
    return r"\texttt{" + t + "}"


def key(k):
    """A key as the file writes it: name = (bold typewriter)."""
    return r"\texttt{\textbf{" + tex(k) + "} =}"


def code(s):
    """Typewriter text that may break after a slash, an underscore or a dot (names of files and identifiers)."""
    t = tex(s)
    for a in ("/", "\\_", "."):
        t = t.replace(a, a + r"\allowbreak{}")
    return r"\texttt{" + t + "}"


# ------------------------------------------------------------------------------------------------------------------------------
# Comments: plain text -> LaTeX with typeset formulas
# ------------------------------------------------------------------------------------------------------------------------------
# Formulas of the distributed files that the general rules below cannot read, as written there (the lines of a comment joined
# with single spaces), and their typeset form.
PHRASES = {
    # rate laws and their parameters
    "k = a (Ry/kT)^1/2 exp(-dE/kT) Upsilon / g = 8.629e-6 T^-1/2 exp(-dE/kT) Upsilon / g":
        r"$k=a\,({\rm Ry}/kT)^{1/2}\,e^{-\Delta E/kT}\,\Upsilon/g=8.629\times10^{-6}\,T^{-1/2}\,e^{-\Delta E/kT}\,\Upsilon/g$",
    "A [(T/T0)^1/2 (1 + (T/T0)^1/2)^(1-B') (1 + (T/T1)^1/2)^(1+B')]^-1, B' = B + C exp(-T2/T)":
        r"$A\,\big[(T/T_0)^{1/2}\,\big(1+(T/T_0)^{1/2}\big)^{1-B'}\big(1+(T/T_1)^{1/2}\big)^{1+B'}\big]^{-1}$, "
        r"$B'=B+C\,e^{-T_2/T}$",
    "T^-3/2 sum c_i exp(-E_i/T)": r"$T^{-3/2}\sum_i c_i\,e^{-E_i/T}$",
    "A (1 + P U^1/2) U^K e^-U / (X + U), U = dE/kT": r"$A\,(1+P\,U^{1/2})\,U^K e^{-U}/(X+U)$, $U=\Delta E/kT$",
    "alpha = a T^b exp(-c/T) + d T^e": r"$\alpha=a\,T^b\,e^{-c/T}+d\,T^e$",
    "c_1 = 1.5895e-10 cm^3 s^-1 eV^3/2, E_1 = 3.09 eV":
        r"$c_1=1.5895\times10^{-10}$\,cm$^3$\,s$^{-1}$\,eV$^{3/2}$, $E_1=3.09$\,eV",
    "Lambda = dE q_lu n_e n_l with q_lu = a_exc (Ry/kT)^1/2 Upsilon(T)/g_l exp(-dE/kT)":
        r"$\Lambda=\Delta E\,q_{lu}\,n_e\,n_l$ with $q_{lu}=a_{\rm exc}\,({\rm Ry}/kT)^{1/2}\,\Upsilon(T)/g_l\,e^{-\Delta E/kT}$",
    "Upsilon = U0 (T/1e4 K)^beta": r"$\Upsilon=U_0\,(T/10^4\,{\rm K})^\beta$",
    "KOOIJ A (beta - 1/2) dE/k_B 1e4 with A = dE a_exc (Ry/k_B 1e4 K)^1/2 U0 / g_l":
        r"\texttt{KOOIJ} $A$, $\beta-1/2$, $\Delta E/k_B$, $10^4$ with "
        r"$A=\Delta E\,a_{\rm exc}\,({\rm Ry}/k_B\,10^4\,{\rm K})^{1/2}\,U_0/g_l$",
    "the constant 2 sqrt(pi) a0^2 alpha c": r"the constant $2\sqrt\pi\,a_0^2\,\alpha\,c$",
    "eta = exp(sum a_n (log10 x_e)^n)": r"$\eta=\exp\big(\sum_n a_n(\log_{10}x_e)^n\big)$",
    "Phi = sum b_n (log10 x_e)^n": r"$\Phi=\sum_n b_n(\log_{10}x_e)^n$",
    "x_e = n_e / n_heavy": r"$x_e=n_e/n_{\rm heavy}$",
    "(x_e >= 0.9999) has eta = 1 and Phi = 0": r"($x_e\ge0.9999$) has $\eta=1$ and $\Phi=0$",
    "eta is bounded to [0.05, 1] and Phi >= 0": r"$\eta$ is bounded to $[0.05,1]$ and $\Phi\ge0$",
    "log10 E": r"$\log_{10}E$",
    "hc with ATES' h = 4.1357e-15 eV s": r"$hc$ with ATES' $h=4.1357\times10^{-15}$\,eV\,s",
    "band edges hc/I": r"band edges $hc/I$",
    "the electrons lose I (NIST)": r"the electrons lose $I$ (NIST)",
    "with T in eV": r"with $T$ in eV",
    "T clamped": r"$T$ clamped",
    "times E.": r"times $E$.",
    "(pressure 2 n k T)": r"(pressure $2nkT$)",
    "shared by n sigma": r"shared by $n\sigma$",
    "absorbers (n sigma)": r"absorbers ($n\sigma$)",
    "Z, N = nuclear charge, electrons of the ion": r"$Z$, $N$ = nuclear charge, electrons of the ion",
    "VERNER_TOTAL Z N": r"\texttt{VERNER\_TOTAL Z N}",
    "rrec(20,20)": r"\texttt{rrec(20,20)}",
    "CHIANTI .elvlc": r"CHIANTI \texttt{.elvlc}",
    "thermal = 2": r"\texttt{thermal = 2}",
    "temperature = te": r"\texttt{temperature = te}",
    "with its factor 3/2": r"with its factor $3/2$",
    "electron - binding energy": r"electron $-$ binding energy",
    # collisions
    "D_12 = 1.52e18 (1/M1 + 1/M2)^1/2 T^1/2 / n [cm^2 s^-1, M in u, n in cm^-3]":
        r"$D_{12}=1.52\times10^{18}\,(1/M_1+1/M_2)^{1/2}\,T^{1/2}/n$ [cm$^2$\,s$^{-1}$, $M$ in u, $n$ in cm$^{-3}$]",
    "p D_12 = A_BK (1/M1 + 1/M2)^1/2 T^3/2 [atm cm^2 s^-1]":
        r"$pD_{12}=A_{\rm BK}\,(1/M_1+1/M_2)^{1/2}\,T^{3/2}$ [atm\,cm$^2$\,s$^{-1}$]",
    "b(D,H) = 7.183e17 T^0.728 cm^-1 s^-1": r"$b({\rm D,H})=7.183\times10^{17}\,T^{0.728}$\,cm$^{-1}$\,s$^{-1}$",
    "b(H,O) = 4.8e17 T^0.75 cm^-1 s^-1": r"$b({\rm H,O})=4.8\times10^{17}\,T^{0.75}$\,cm$^{-1}$\,s$^{-1}$",
    "p D = b k_B T": r"$pD=b\,k_BT$",
    "D ~ mu^-1/2": r"$D\propto\mu^{-1/2}$",
    "D_12 ~ mu^-1/2": r"$D_{12}\propto\mu^{-1/2}$",
    "nu_in = 2.65e-10 n_H T_r^1/2 (1 - 0.083 log10 T_r)^2 s^-1":
        r"$\nu_{in}=2.65\times10^{-10}\,n_{\rm H}\,T_r^{1/2}\,(1-0.083\log_{10}T_r)^2$\,s$^{-1}$",
    "T_r = (T_H+ + T_H)/2 > 50 K": r"$T_r=(T_{\rm H^+}+T_{\rm H})/2>50$\,K",
    "T_r = (T_H+ + T_H)/2": r"$T_r=(T_{\rm H^+}+T_{\rm H})/2$",
    "T_r > 50 K": r"$T_r>50$\,K",
    "nu = sigma n v_rel with sigma = 4e-15 cm^2": r"$\nu=\sigma\,n\,v_{\rm rel}$ with $\sigma=4\times10^{-15}$\,cm$^2$",
    "C_es = 3 n_e nu_es m_e / (m_e + m_s) k_B": r"$C_{es}=3\,n_e\,\nu_{es}\,m_e/(m_e+m_s)\,k_B$",
    "nu_en = 8.28e-10 n_H T_e^1/2 s^-1": r"$\nu_{en}=8.28\times10^{-10}\,n_{\rm H}\,T_e^{1/2}$\,s$^{-1}$",
    "ln Lambda": r"$\ln\Lambda$",
    # energies
    "I_D - I_H = 3.7 meV": r"$I_{\rm D}-I_{\rm H}=3.7$\,meV",
    "I_O - I_H = 0.0196 eV = 227 K": r"$I_{\rm O}-I_{\rm H}=0.0196$\,eV $=227$\,K",
    "I_Cp - I_H = 10.8 eV": r"$I_{\rm C^+}-I_{\rm H}=10.8$\,eV",
    "I_Op - I_H = 21.5 eV": r"$I_{\rm O^+}-I_{\rm H}=21.5$\,eV",
    "I_He - I_C = 13.3 eV": r"$I_{\rm He}-I_{\rm C}=13.3$\,eV",
    "I_He - I_O = 11.0 eV": r"$I_{\rm He}-I_{\rm O}=11.0$\,eV",
    "I_He - I_C - E(2D) = 4.04 eV": r"$I_{\rm He}-I_{\rm C}-E(^2{\rm D})=4.04$\,eV",
    "I_H - I_Mg = 5.95 eV": r"$I_{\rm H}-I_{\rm Mg}=5.95$\,eV",
    "I_Mgp - I_H": r"$I_{\rm Mg^+}-I_{\rm H}$",
    "m_u c^2 = 931494102.42 eV": r"$m_uc^2=931494102.42$\,eV",
    "exp(-dE/kT) < 3e-6": r"$e^{-\Delta E/kT}<3\times10^{-6}$",
    # levels and lines
    "2s2p^2 2D, J = 5/2 and 3/2, mean weighted by 2J + 1": r"2s2p$^2$ $^2$D, $J=5/2$ and $3/2$, mean weighted by $2J+1$",
    "C II 2s2p2 2D5/2 74930.077 cm^-1, 2D3/2 74932.602 cm^-1":
        r"C\,\textsc{ii} 2s2p$^2$ $^2$D$_{5/2}$ 74930.077\,cm$^{-1}$, $^2$D$_{3/2}$ 74932.602\,cm$^{-1}$",
    "C+(2s2p2 2D)": r"C$^+$(2s2p$^2$ $^2$D)",
    "the 2D excitation": r"the $^2$D excitation",
    "O+(4S)": r"O$^+$($^4$S)",
    "(3s 2S1/2 - 3p 2P3/2, 2796 A)": r"(3s $^2$S$_{1/2}$--3p $^2$P$_{3/2}$, 2796\,\AA)",
    "(3s 2S1/2 - 3p 2P1/2, 2803 A)": r"(3s $^2$S$_{1/2}$--3p $^2$P$_{1/2}$, 2803\,\AA)",
    "(4s 2S1/2 - 4p 2P3/2, 3934 A)": r"(4s $^2$S$_{1/2}$--4p $^2$P$_{3/2}$, 3934\,\AA)",
    "(4s 2S1/2 - 4p 2P1/2, 3969 A)": r"(4s $^2$S$_{1/2}$--4p $^2$P$_{1/2}$, 3969\,\AA)",
    "(3s2 1S0 - 3s3p 1P1, 2852 A)": r"(3s$^2$ $^1$S$_0$--3s3p $^1$P$_1$, 2852\,\AA)",
    "4He - 4He diffusion from 3He - 4He": r"$^4$He--$^4$He diffusion from $^3$He--$^4$He",
    "alpha_B[H0]": r"$\alpha_{\rm B}$[H$^0$]",
    "x 1/0.7": r"$\times\,1/0.7$",
    "p_H+ = 2 n k T": r"$p_{\rm H^+}=2nkT$",
    "p_H+ = n k T_i": r"$p_{\rm H^+}=nkT_i$",
    "the electron pressure n_e k T_e": r"the electron pressure $n_ekT_e$",
    "L_EUV,H - L_EUV,He": r"$L_{\rm EUV,H}-L_{\rm EUV,He}$",
    "hydrogenic Z = 2": r"hydrogenic $Z=2$",
    "C = 2.21": r"$C=2.21$",
}
PROTECT = {"in C++": "in C++"}       # text that looks like a formula but is not one

GREEK = ["alpha", "beta", "gamma", "Gamma", "delta", "Delta", "eta", "lambda", "Lambda", "mu", "nu", "pi", "sigma", "tau",
         "phi", "Phi", "chi", "psi", "Psi", "Xi", "Upsilon", "rho"]
GREEK_RX = "|".join(sorted(GREEK, key=len, reverse=True))
CODE_WORDS = {"KOOIJ", "KOOIJ_CEN", "HUI_GNEDIN", "RR_BADNELL", "DR_BADNELL", "VORONOV", "KINGDON_FERLAND", "ONSPOT", "VERNER",
              "VERNER_TOTAL", "LANGEVIN", "HARD_SPHERE", "PD_POWER", "PD_MM", "BIEXP", "MAX_SPECIES", "MAX_PHOTO_CHANNELS",
              "phfit2", "EqualTemperature"}
SPECIES = r"(?:He|Mg|Ca|H|D|C|O)"
ELEMENTS = "HeH|He|Mg|Ca|Fe|Si|Na|Ne|Ar|H|D|C|N|O|S"
SPECTRA = "He|Mg|Ca|Fe|Si|Na|Ne|H|D|C|N|O"
NUM = r"\d+(?:\.\d+)?(?:[eE][-+]?\d+)?"
EXT = r"py|chem|f90|f|dat|txt|cff|cpp|H|tex|params"
MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"
LEFTOVERS = []


def sci(mant, ex):
    """2.7, -4 -> 2.7\\times10^{-4}"""
    ex = ex.lstrip("+")
    ex = "-" + (ex[1:].lstrip("0") or "0") if ex.startswith("-") else (ex.lstrip("0") or "0")
    return ("" if mant == "1" else mant + r"\times") + "10^{" + ex + "}"


def num_tex(n):
    m = re.fullmatch(r"(\d+(?:\.\d+)?)[eE]([-+]?\d+)", n)
    return sci(m.group(1), m.group(2)) if m else n


def sub_tex(sub):
    """A subscript: digits and single letters as they are, Greek names as symbols, words and species upright."""
    if re.fullmatch(r"\d+|[a-z]", sub):
        return sub if len(sub) == 1 else "{" + sub + "}"
    if sub in GREEK:
        return "\\" + sub
    s = re.sub(r"(\++)$", lambda m: "^{" + (str(len(m.group(1))) if len(m.group(1)) > 1 else "") + "+}", sub)
    return r"{\rm " + s + "}"


def sup_tex(e):
    e = e[1:-1] if e.startswith("(") and e.endswith(")") else e
    return e if len(e) == 1 else "{" + e + "}"


def base_tex(b):
    return "\\" + b if b in GREEK else ("a_0" if b == "a0" else b)


def strip_groups(s, heads):
    """s without the groups that start with one of heads (balanced braces)."""
    out, i = [], 0
    while i < len(s):
        h = next((h for h in heads if s.startswith(h, i)), None)
        if h is None:
            out.append(s[i])
            i += 1
            continue
        depth, i = 1, i + len(h)
        while i < len(s) and depth:
            depth += {"{": 1, "}": -1}.get(s[i], 0) if s[i - 1] != "\\" else 0
            i += 1
    return "".join(out)


def prose(text, names=()):
    """A comment of a chemistry file as LaTeX: escaped, with its formulas, ions, levels, units and numbers typeset and its
    file names, block names and identifiers in typewriter type."""
    store = []

    def keep(latex):
        store.append(latex)
        return "\x00" + str(len(store) - 1) + "\x01"

    s = text
    for k, v in PROTECT.items():
        s = s.replace(k, keep(tex(v)))
    for k in sorted(PHRASES, key=len, reverse=True):
        if k in s:
            s = s.replace(k, keep(PHRASES[k]))
    s = re.sub(r'"([^"]*)"', lambda m: "``" + m.group(1) + "''", s)
    # URLs, files, deck keys, hooks, block names and identifiers
    s = re.sub(r"https?://[^\s;,)]+[^\s;,).]", lambda m: keep(r"\url{" + m.group(0) + "}"), s)
    s = re.sub(r"(?<![\w/.])(?:[\w-]+/)*[\w.-]*\w\.(?:" + EXT + r")\b|(?<![\w/.])(?:chemistry|tools|Problems|docs)/[\w./-]*\w",
               lambda m: keep(code(m.group(0))), s)
    s = re.sub(r"\bproblem\.\w+|\bProblem[A-Z]\w+", lambda m: keep(code(m.group(0))), s)
    if names:
        s = re.sub(r"(?<![\w])(?:" + "|".join(re.escape(n) for n in sorted(names, key=len, reverse=True)) + r")(?![\w])",
                   lambda m: keep(code(m.group(0))), s)

    def ident(m):
        w = m.group(0)
        if w in CODE_WORDS:
            return keep(code(w))
        mm = re.fullmatch(r"(" + GREEK_RX + r"|[A-Za-z])_(\d+|[A-Za-z]{1,5}\+{0,2}(?:,[A-Za-z]+)?|" + GREEK_RX + r")"
                          r"(\^(?:-?\d+(?:\.\d+)?(?:/\d+)?|[A-Za-z]))?", w)
        if mm:
            b, sub, sup = mm.group(1), mm.group(2), mm.group(3)
            return keep("$" + base_tex(b) + "_" + sub_tex(sub) + ("^" + sup_tex(sup[1:]) if sup else "") + "$")
        return keep(code(w))
    s = re.sub(r"(?<![\w\\])[A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)+\+{0,2}(?:,[A-Za-z]+)?"
               r"(?:\^(?:-?\d+(?:\.\d+)?(?:/\d+)?|[A-Za-z]))?(?![\w])|"
               r"\b(?:" + "|".join(sorted(CODE_WORDS, key=len, reverse=True)) + r")\b", ident, s)
    # ranges (2.7 K - 2e5 K, 1.1 - 1.8 times, levels 1-3, 10-16 April) and pairs of species (D-H, H+ - H, H-He(2^3S))
    s = re.sub(r"(?<![\w.])(" + NUM + r")(\s?K)? - (?=" + NUM + r"(?![\w.]))", lambda m: m.group(1) + (m.group(2) or "") + "--", s)
    s = re.sub(r"\b(levels \d+)-(\d+)\b", r"\1--\2", s)
    s = re.sub(r"\b(\d+)-(\d+)(?= (?:" + MONTHS + r")\b)", r"\1--\2", s)
    s = re.sub(r"(?<![\w])([234]?" + SPECIES + r"\+{0,2})( - |-)(?=[234]?" + SPECIES + r"(?:\+{0,2}|\(\d\^\d[SP]\))(?![a-z]))",
               lambda m: m.group(1) + "--", s)
    # term symbols of levels (2^3S) and units with exponents (cm^-3, A^-1)
    s = re.sub(r"(?<![\w^])(\d)\^(\d)([SPDFG])(?![a-z])", lambda m: keep("$" + m.group(1) + "^" + m.group(2) + "$" + m.group(3)), s)
    s = re.sub(r"(?<![\w])(cm|s|g|erg|eV|K|pc|au|km|Mb|u|A)\^(-?\d+(?:/\d+)?)(?![\w])",
               lambda m: keep((r"\AA" if m.group(1) == "A" else m.group(1)) + "$^{" + m.group(2) + "}$"), s)
    # a variable equal to a number (Z = 2), variables with a superscript (Z^2, T^0.75, mu^-1/2), U0 and E0
    s = re.sub(r"(?<![\w'])([A-Za-z]) = (" + NUM + r")(?![\w.])",
               lambda m: keep("$" + m.group(1) + "=" + num_tex(m.group(2)) + "$"), s)
    s = re.sub(r"(?<![\w\\])(" + GREEK_RX + r"|a0|[A-Za-z])\^(-?\d+(?:\.\d+)?(?:/\d+)?|[A-Za-z])(?![\w])",
               lambda m: keep("$" + base_tex(m.group(1)) + "^" + sup_tex(m.group(2)) + "$"), s)
    s = re.sub(r"(?<![\w])(U|E)0(?![\w])", lambda m: keep("$" + m.group(1) + "_0$"), s)
    # isotopes (4He), neutral atoms and ions ([H0], Mg0, H+, He++, Mg+2, HeH+), spectra (C II)
    s = re.sub(r"(?<![\w.])([234])(He|H)\b", lambda m: keep("$^" + m.group(1) + "$" + m.group(2)), s)
    s = re.sub(r"(?<![\w])(" + ELEMENTS + r")0(?![\w])", lambda m: keep(m.group(1) + "$^0$"), s)
    s = re.sub(r"(?<![\w])(" + ELEMENTS + r")\+(\d)(?![\w])", lambda m: keep(m.group(1) + "$^{" + m.group(2) + "+}$"), s)
    s = re.sub(r"(?<![\w])(" + ELEMENTS + r")(\+{1,3})(?![\w+])",
               lambda m: keep(m.group(1) + "$^{" + (str(len(m.group(2))) if len(m.group(2)) > 1 else "") + "+}$"), s)
    s = re.sub(r"(?<![\w])(" + SPECTRA + r") (I{1,3}|IV|V)(?![\w])",
               lambda m: keep(m.group(1) + r"\,\textsc{" + m.group(2).lower() + "}"), s)
    # wavelengths in angstrom (1335 A, 504 - 920 A, [A]) and numbers in exponent notation (2.7e-4, 1e4)
    s = re.sub(r"(?<![\w.])(\d+(?:\.\d+)?)(?:\s?(?:-|--)\s?(\d+(?:\.\d+)?))?\s?A(?![\w])",
               lambda m: keep(m.group(1) + ("--" + m.group(2) if m.group(2) else "") + r"\,\AA{}"), s)
    s = s.replace("[A]", keep(r"[\AA]"))
    s = re.sub(r"(?<![\w.])(\d+(?:\.\d+)?)[eE]([-+]?\d+)(?![\w.])", lambda m: keep("$" + sci(m.group(1), m.group(2)) + "$"), s)
    # relations, arrows, Greek letters
    s = re.sub(r"(?<=\s)(>=|<=|<|>) ?(?=[\d\x00])",
               lambda m: keep({">=": r"$\ge$", "<=": r"$\le$", "<": "$<$", ">": "$>$"}[m.group(1)]), s)
    for a, b in ((" <-> ", r"$\leftrightarrow$"), (" -> ", r"$\rightarrow$"), (" >= ", r"$\ge$"), (" <= ", r"$\le$")):
        s = s.replace(a, " " + keep(b) + " ")
    s = s.replace("Ly-alpha", keep(r"Ly$\alpha$"))
    s = re.sub(r"(?<![\w\\])~(?=\s?[\d\w\x00])", lambda m: keep(r"$\sim$"), s)
    s = re.sub(r"(?<![\w\\])(" + GREEK_RX + r")(?![\w])", lambda m: keep("$\\" + m.group(1) + "$"), s)
    s = re.sub(r"(?<![\w])dE(?![\w])", lambda m: keep(r"$\Delta E$"), s)
    out = tex(s)
    while "\x00" in out:
        out = re.sub("\x00(\\d+)\x01", lambda m: store[int(m.group(1))], out)
    # one formula where two meet: $\sim$$10^{-3}$, $\Phi$ $\ge$ 0, $I_{\rm He}$ - $I_{\rm D}$
    out = re.sub(r"\$ ?\$(?=\\ge|\\le|<|>|\\sim)", "", out)
    out = re.sub(r"(\\ge|\\le|<|>|\\sim)\$ ?\$", r"\1", out)
    out = re.sub(r"(\\ge|\\le|<|>)\$ ?(\d+(?:\.\d+)?)(?![\d.$])", r"\1\2$", out)
    out = re.sub(r"\$ - \$", "-", out)
    out = out.replace("$$", "")
    bare = re.sub(r"\$.*?\$", "", strip_groups(out, ("\\texttt{", "\\url{")))
    if "textasciicircum" in bare or "\\_" in bare or out.count("$") % 2:
        LEFTOVERS.append(text)
    return out


# ------------------------------------------------------------------------------------------------------------------------------
# Reading a file
# ------------------------------------------------------------------------------------------------------------------------------
class Block:
    def __init__(self, kind, name, line, notes):
        self.kind, self.name, self.line, self.notes = kind, name, line, notes
        self.after = []     # comments below the block that belong to it (a commented-out alternative, for instance)
        self.keys = []      # (key, value, inline comment)
        self.rows = []      # table rows

    def get(self, key):
        for k, v, _ in self.keys:
            if k == key:
                return v
        return None


def parse(path):
    """The header comment and the blocks of a file. A comment is a list of items: ("text", line), ("rule",) for a line of
    = or - signs, ("break",) for an empty comment line. The comment above a block is its notes; a comment that ends at an
    empty line (or at the end of the file) after a block belongs to the block above it."""
    header, blocks, pending = [], [], []
    cur = None
    lines = open(path).read().splitlines()
    for n, raw in enumerate(lines, 1):
        line = raw.rstrip()
        s = line.strip()
        if not s:
            if blocks and pending:
                blocks[-1].after += pending
                pending = []
            elif not blocks and header and header[-1] != ("break",):
                header.append(("break",))
            continue
        if s.startswith("#"):
            text = s[1:].strip()
            item = ("rule",) if RULE.match(s) else (("text", text) if text else ("break",))
            (pending if blocks else header).append(item)
            continue
        m = BLOCK.match(s)
        if m:
            cur = Block(m.group(1).lower(), m.group(2).strip(), n, pending)
            pending = []
            blocks.append(cur)
            continue
        m = KEY.match(s)
        if m and cur is not None and not (raw[:1].isspace() and cur.get("columns") is not None and cur.kind == "table"):
            val, com = m.group(2), ""
            c = re.search(r"\s#\s?(.*)$", val)
            if c:
                val, com = val[:c.start()].rstrip(), c.group(1).strip()
            cur.keys.append((m.group(1), val, com))
            continue
        if cur is None:
            raise SystemExit(f"{path}:{n}: text before the first block: {s}")
        if cur.kind == "table" and cur.get("columns") is not None:
            cur.rows.append([x.strip() for x in re.split(r"[,\s]+", s) if x.strip()])
        elif cur.keys:
            k, v, c = cur.keys[-1]
            cur.keys[-1] = (k, re.sub(r"\s*\\$", "", v) + " " + s, c)
        else:
            raise SystemExit(f"{path}:{n}: continuation line without a key: {s}")
    if blocks and pending:
        blocks[-1].after += pending
    return header, blocks


def paragraphs(items):
    """Comment items -> [(kind, lines)] with kind "head" (a short title between two rules), "text" or "code" (a block that
    the file shows commented out). A line that starts with ---- opens a new paragraph."""
    paras, i = [], 0
    while i < len(items):
        it = items[i]
        if it[0] == "rule":
            j = i + 1
            while j < len(items) and items[j][0] == "text":
                j += 1
            if j < len(items) and items[j][0] == "rule" and j == i + 2 and len(items[i + 1][1]) <= 60:
                paras.append(("head", [items[i + 1][1]]))
                i = j + 1
                continue
            paras.append(("text", []))
            i += 1
            continue
        if it[0] == "break":
            paras.append(("text", []))
            i += 1
            continue
        t = it[1]
        if BLOCK.match(t):
            paras.append(("code", [t]))
        elif paras and paras[-1][0] == "code" and (KEY.match(t) or t.startswith("\\")):
            paras[-1][1].append(t)
        elif re.match(r"^-{3,}\s*", t):
            paras.append(("text", [re.sub(r"^-{3,}\s*", "", t)]))
        elif paras and paras[-1][0] == "text":
            paras[-1][1].append(t)
        else:
            paras.append(("text", [t]))
        i += 1
    return [(k, ls) for k, ls in paras if ls]


def capital(s):
    """The first letter in upper case when the first word is an ordinary lower-case word."""
    return s[0].upper() + s[1:] if re.match(r"^(?:[a-z]{2,}(?![_^\w])|[a-z](?![-+_^.(\w]))", s) else s


def comment_latex(items, names, lead=""):
    """A comment of the file as LaTeX paragraphs; lead (e.g. a label) starts the first one."""
    out, head = [], ""
    for kind, ls in paragraphs(items):
        if kind == "head":
            head = r"\textbf{" + prose(ls[0], names).rstrip(".:") + ".} "
            continue
        if kind == "code":
            if head:
                out.append(head)
                head = ""
            out.append("\n" + r"\begin{lstlisting}[language=deck,aboveskip=3pt,belowskip=3pt]" + "\n" + "\n".join(ls) + "\n"
                       + r"\end{lstlisting}" + "\n")
            continue
        out.append(head + capital(prose(" ".join(ls), names)))
        head = ""
    if head:
        out.append(head)
    return lead + "\n\\par ".join(out) if out else ""


def notes_par(b, names):
    """The comments of the file above and below a block, labelled."""
    items = b.notes + ([("break",)] if b.notes and b.after else []) + b.after
    body = comment_latex(items, names)
    return r"\par{\small\emph{From the file:} " + body + "}" if body else ""


# ------------------------------------------------------------------------------------------------------------------------------
# Writing a file
# ------------------------------------------------------------------------------------------------------------------------------
def write_block(out, b, names):
    """One entry: the name and line, every key (run in), the reference, the comments of the file."""
    title = tex(b.name) if b.name else "[" + tex(b.kind) + "]"
    keys = [(k, v, c) for k, v, c in b.keys if not (k == "columns" and b.kind == "table") and k != "ref"]
    parts = []
    for k, v, c in keys:
        p = key(k) + " " + (prose(v, names) if k in ("title", "source") else ttx(v))
        if c:
            p += r" {\small(" + prose(c, names) + ")}"
        parts.append(p)
    ref = b.get("ref")
    out.append(r"\item[\texttt{" + title + r"}] {\small(line " + str(b.line) + r")}\enspace " + r" \textperiodcentered{} ".join(parts))
    if ref is not None:
        out.append(r"\par\textit{Reference:} " + prose(ref, names))
    if b.rows:
        cols = [c.strip() for c in b.get("columns").split(",")]
        out.append(r"\par\begin{center}\small\begin{tabular}{@{}" + "r" * len(cols) + "@{}}")
        out.append(r"\toprule " + " & ".join(r"\texttt{" + tex(c) + "}" for c in cols) + r" \\ \midrule")
        for r in b.rows:
            out.append(" & ".join(tex(x) for x in r) + r" \\")
        out.append(r"\bottomrule\end{tabular}\end{center}")
    if b.notes or b.after:
        out.append(notes_par(b, names))


def write_species(out, bs, names):
    """The species as one table with every key the file gives them; the comments of the file below it."""
    cols = [c for c in SPECIES_KEYS if any(b.get(c) is not None for b in bs)]
    cols += sorted({k for b in bs for k, _, _ in b.keys if k not in SPECIES_KEYS and k != "ref"})
    out.append(r"\begin{xltabular}{\textwidth}{@{}l" + "l" * len(cols) + r">{\raggedright\arraybackslash}X@{}}")
    out.append(r"\toprule name & " + " & ".join(tex(c) for c in cols) + r" & reference \\ \midrule\endhead")
    for b in bs:
        row = [r"\texttt{" + tex(b.name) + "}"]
        for c in cols:
            v = b.get(c)
            row.append(ttx(v) if v is not None else "")
        row.append(r"{\small " + prose(b.get("ref") or "", names) + "}")
        out.append(" & ".join(row) + r" \\")
    out.append(r"\bottomrule\end{xltabular}")
    notes = [(b.name, comment_latex(b.notes + b.after, names)) for b in bs if b.notes or b.after]
    notes = [(n, t) for n, t in notes if t]
    if notes:
        out.append(r"\par\noindent{\small\emph{From the file:} " + "\n\\par\\noindent ".join(r"\texttt{" + tex(n) + "}: " + t
                                                                                for n, t in notes) + "}")


def write_constants(out, b, names):
    """A [constants] block as a table: name, value, and the comment written after the value if the block has any."""
    if b.notes:
        out.append(r"\par\noindent{\small\emph{From the file:} " + comment_latex(b.notes, names) + "}")
    rows = [(kk, v, c) for kk, v, c in b.keys if kk != "ref"]
    com = any(c for _, _, c in rows)
    out.append(r"\begin{xltabular}{\textwidth}{@{}l" + (r"l>{\raggedright\arraybackslash}X" if com else "X") + "@{}}"
               + r"\toprule constant & value" + (" & comment" if com else "") + r" \\ \midrule")
    for kk, v, c in rows:
        out.append(r"\texttt{" + tex(kk) + "} & " + ttx(v) + ((" & " + r"{\small " + prose(c, names) + "}") if com else "") + r" \\")
    out.append(r"\bottomrule\end{xltabular}")
    if b.get("ref"):
        out.append(r"\noindent\textit{Reference:} " + prose(b.get("ref"), names))
    if b.after:
        out.append(r"\par\noindent{\small\emph{From the file:} " + comment_latex(b.after, names) + "}")


def block_names(blocks):
    """Names of reactions and cooling terms that the comments may cite (CamelCase or with an underscore: RecH, CT_CHep)."""
    return {b.name for b in blocks if b.kind in ("reaction", "cooling") and b.name and
            (re.search(r"[a-z][A-Z]|_|^[A-Z]{2,}[a-z]", b.name) and len(b.name) > 3)}


def write_file(out, path, shown, label):
    header, blocks = parse(path)
    names = block_names(blocks)
    head = tex(shown).replace("/", r"/\allowbreak{}")   # long problem paths may break after a slash
    out.append(r"\section{\texorpdfstring{\texttt{" + head + "}}{" + tex(shown) + "}}")
    out.append(r"\label{" + label + "}")
    counts = {}
    for b in blocks:
        counts[b.kind] = counts.get(b.kind, 0) + 1
    kinds = [k for k in ORDER if k in counts] + [k for k in counts if k not in ORDER]
    if header:
        out.append(r"\noindent " + comment_latex(header, names))
    out.append(r"\par\medskip\noindent\textbf{Contents:} " + ", ".join(f"{counts[k]} \\texttt{{[{tex(k)}]}}" for k in kinds) + ".")
    for k in kinds:
        bs = [b for b in blocks if b.kind == k]
        out.append(r"\subsection*{" + TITLES.get(k, tex(k)) + "}")
        if k == "species":
            write_species(out, bs, names)
            continue
        if k == "constants":
            for b in bs:
                write_constants(out, b, names)
            continue
        out.append(r"\begin{description}[leftmargin=1em,itemsep=3pt,font=\normalfont]")
        for b in bs:
            write_block(out, b, names)
        out.append(r"\end{description}")
    net = [b for b in blocks if b.kind == "network"]
    return net[0].get("title") if net else ""


# ------------------------------------------------------------------------------------------------------------------------------
# Citations
# ------------------------------------------------------------------------------------------------------------------------------
def norm(name):
    name = re.sub(r"\\[a-zA-Z]+\s*|[{}\\'`\"~^]", "", name)
    return re.sub(r"[^a-z]", "", name.lower())


def bib_index(path):
    """(normalized first-author family name, year with its letter) -> key, from a BibTeX file."""
    idx = {}
    bib = open(path).read()
    for key, body in re.findall(r"@\w+\{([^,]+),(.*?)\n\}", bib, re.S):
        a = re.search(r"author\s*=\s*\{(.*?)\},?\s*\n", body, re.S)
        y = re.search(r"year\s*=\s*[{\"]?(\d{4})", body)
        if not a or not y:
            continue
        first = a.group(1).split(" and ")[0]
        fam = first.split(",")[0] if "," in first else first.split()[-1]
        letter = key[-1] if key[-1] in "ab" and key[-2].isdigit() else ""
        idx.setdefault((norm(fam), y.group(1) + letter), key)
        idx.setdefault((norm(fam), y.group(1)), key)
    return idx


CITE = re.compile(r"((?:[A-Z][A-Za-z'\-]+ )?[A-Z][A-Za-z'\-]+)(?: et al\.| & [A-Z][A-Za-z'\- ]+?| and [A-Z][A-Za-z'\-]+|"
                  r"(?:, [A-Z][A-Za-z'\-]+)+ & [A-Z][A-Za-z'\-]+)?,? \(?((?:1[89]|20)\d\d[ab]?)\b")
# sources named without an author and year
FIXED = [(re.compile(r"CIAAW"), "prohaska2022"), (re.compile(r"CODATA"), "tiesinga2021"), (re.compile(r"NIST ASD"), "kramida2024"),
         (re.compile(r"\bFV26\b"), "falorca2026"), (re.compile(r"Plasma Formulary"), "nrl2019"), (re.compile(r"\bATES\b"), "caldiroli2021"),
         (re.compile(r"CHIANTI"), "dere1997"), (re.compile(r"CHIANTI"), "delzanna2021"), (re.compile(r"Cloudy"), "ferland2017"),
         (re.compile(r"Gaia Collaboration"), "gaia2023")]
# names in the files that are not the first author's family name
OVERRIDE = {("koskinen", "2013"): "koskinen2013a", ("vansteenberg", "1982"): "shull1982", ("steenberg", "1982"): "shull1982",
            ("nahar", "1997"): "nahar1997b", ("munoz", "2019"): "garciamunoz2019", ("munoz", "2021"): "garciamunoz2021",
            ("munoz", "2025"): "garciamunoz2025", ("garciamunoz", "2019"): "garciamunoz2019", ("garciamunoz", "2021"): "garciamunoz2021",
            ("garciamunoz", "2025"): "garciamunoz2025", ("santos", "2023"): "dossantos2023", ("dossantos", "2023"): "dossantos2023",
            ("zanna", "2021"): "delzanna2021", ("delzanna", "2021"): "delzanna2021", ("benjaffel", "2013"): "benjaffel2013",
            ("vidalmadjar", "2004"): "vidalmadjar2004", ("sanzforcada", "2025"): "sanzforcada2025",
            ("vroom", "1972"): "rutherford1972", ("strugarek", "2025"): "gillet2025", ("strugarek", "2023"): "gillet2023",
            ("munoz", "2023"): "gillet2023", ("garciamunoz", "2023"): "gillet2023"}
NOT_CITATIONS = {"april", "dec", "december", "ii", "xmmnewton", "collaboration", "formulary", "table", "tables", "sect", "eq",
                 "eqs", "version", "release", "cloudy", "ciaaw", "codata"}
UNMATCHED = set()


def citations(text, idx):
    keys = set()
    text = re.sub(r"\n\s*#\s*", " ", text)   # a citation may run over two comment lines
    for rx, k in FIXED:
        if rx.search(text):
            keys.add(k)
    for m in CITE.finditer(text):
        name, year = m.group(1), m.group(2)
        n = norm(name.split()[-1]) if name.split()[0] in ("Dos", "Del", "Garcia", "Garc") else norm(name)
        if " " in name and name.split()[0] not in ("Dos", "Del", "Garcia", "Garc", "Vidal", "Sanz", "Ben"):
            n = norm(name.split()[-1])
        if n in NOT_CITATIONS:
            continue
        k = OVERRIDE.get((n, year)) or OVERRIDE.get((n, year[:4])) or idx.get((n, year)) or idx.get((n, year[:4]))
        if k is None and name.split()[0] == "Nahar" and "Bautista" in m.group(0):
            k = "nahar1997a"
        if k:
            keys.add(k)
        else:
            UNMATCHED.add(f"{name} {year}")
    if re.search(r"Nahar, Bautista", text):
        keys.add("nahar1997a")
    return sorted(keys)


# ------------------------------------------------------------------------------------------------------------------------------
def intro(files, label, bib):
    """The opening of the chapter: what it is, the files with their sections, how to read an entry."""
    items = "\n".join(r"\item \texttt{" + tex(shown).replace("/", r"/\allowbreak{}") + r"} (Section~\ref{" + lab + "})"
                      + (": " + prose(title) if title else "") for shown, lab, title in files)
    text = [
        r"This chapter prints the chemistry files that come with TULIP, one section per file, so that a network can be read and"
        r" checked without opening the file, and so that the source of every number is at hand. It is generated from the files"
        r" by \texttt{chemistry/\allowbreak{}tools/\allowbreak{}chem\_to\_latex.py} and shows exactly what they contain."
        r" Chapter~\ref{ch:chemistry_file} explains what each block and key means; this chapter shows them in use. The files are:",
        r"\begin{itemize}[itemsep=0pt]" + "\n" + items + "\n" + r"\end{itemize}",
        r"\paragraph{How to read a section.} A section opens with the comment at the top of the file, which says what the network"
        r" contains and what the deck must provide, and a line that counts the blocks of each type. The blocks follow, grouped by"
        r" type and in the order of the file within a type. Constants and species are tables. Every other block is an entry with"
        r" four parts:",
        r"\begin{itemize}[itemsep=0pt]",
        r"\item the name of the block in typewriter type (its type in brackets when it has no name) and the line of the file on"
        r" which it starts;",
        r"\item every key and its value, separated by centred dots; a comment written after a value on the same line follows it"
        r" in parentheses;",
        r"\item \textit{Reference:} the \texttt{ref} key of the block;",
        r"\item \textit{From the file:} the comment above the block, and the comment right below it when it belongs to the block"
        r" (an alternative that the file shows commented out, for instance). These comments say where the numbers come from:"
        r" the table or equation of the source, how the units were converted, which choice was made where sources differ.",
        r"\end{itemize}",
        r"Values are printed exactly as written, so they can be copied into a file. The comments are typeset: what the file"
        r" writes as \texttt{T\textasciicircum{}1/2}, \texttt{He++}, \texttt{2e5} and \texttt{1335 A} reads here as $T^{1/2}$, He$^{2+}$,"
        r" $2\times10^5$ and 1335\,\AA.",
    ]
    if bib:
        text.append(r"Section~\ref{" + label + r":sources} lists the publications that each file cites;"
                    r" their full entries are in the bibliography.")
    return "\n".join(text)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("files", nargs="+")
    ap.add_argument("--title", default="The Chemistry Networks in Full")
    ap.add_argument("--label", default="ch:chemistry_networks")
    ap.add_argument("--intro", default=None, help="LaTeX that replaces the generated opening of the chapter")
    ap.add_argument("--name", action="append", default=[], help="FILE=shown name")
    ap.add_argument("--bib", default="", help="BibTeX file: a last section lists the sources each file cites, as \\citet")
    a = ap.parse_args()
    shown = dict(x.split("=", 1) for x in a.name)
    body, files = [], []
    for i, f in enumerate(a.files):
        lab = f"{a.label}:{i}"
        title = write_file(body, f, shown.get(f, f), lab)
        files.append((shown.get(f, f), lab, title))
    out = [r"% written by chemistry/tools/chem_to_latex.py from the chemistry files; do not edit, rerun the tool",
           r"\chapter{" + a.title + "}", r"\label{" + a.label + "}", r"{\sloppy"]
    out.append(a.intro if a.intro is not None else intro(files, a.label, bool(a.bib)))
    out.append(r"\raggedright")     # the entries hold long values that cannot be hyphenated
    out += body
    if a.bib:
        idx = bib_index(a.bib)
        out.append(r"\section{Sources cited in the files}")
        out.append(r"\label{" + a.label + ":sources}")
        out.append(r"The references and comments of each file cite these publications; the full entries are in the bibliography.")
        for f in a.files:
            keys = citations(open(f).read(), idx)
            out.append(r"\paragraph{\texorpdfstring{\texttt{" + tex(shown.get(f, f)).replace("/", r"/\allowbreak{}") + "}}{"
                       + tex(shown.get(f, f)) + "}}" + f" ({len(keys)})\\enspace " + ", ".join(r"\citet{" + k + "}" for k in keys) + ".")
    out.append("}")
    if UNMATCHED:
        print("citations without a BibTeX entry: " + "; ".join(sorted(UNMATCHED)), file=sys.stderr)
    for t in dict.fromkeys(LEFTOVERS):
        print("comment with an untypeset formula (add it to PHRASES): " + t, file=sys.stderr)
    open(a.out, "w").write("\n".join(out) + "\n")
    print(f"wrote {a.out} ({len(a.files)} files)")


if __name__ == "__main__":
    sys.exit(main())
