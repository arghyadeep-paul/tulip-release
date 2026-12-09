TULIP user guide
================

tulip_user_guide.pdf is the user guide. To rebuild it from the LaTeX sources, run in this directory:

    latexmk -pdf tulip_user_guide.tex

Chapter "The Chemistry Networks in Full" (chapters/07c_chemistry_networks.tex) is written by a program
from the distributed chemistry files; do not edit it by hand. After changing one of the files, run from
the top directory of TULIP:

    python3 chemistry/tools/chem_to_latex.py docs/chapters/07c_chemistry_networks.tex \
        chemistry/hhe_deuterium.chem chemistry/hhe_carbon_oxygen.chem \
        chemistry/hhe_magnesium_calcium.chem chemistry/hhe_wasp107b.chem \
        Problems/hydrogen_escape_2D/hydrogen.chem \
        Problems/hydrogen_escape_2D_ambipolar/hydrogen_ambipolar.chem \
        Problems/template_problem/example.chem --bib docs/references.bib

The program reports on the terminal every citation that has no entry in references.bib and every comment
whose formula it could not typeset (add the formula to the PHRASES table at the top of the program).

Appendix A (chapters/A_parameters.tex) lists the deck keys of the solver. It is written by hand from the
table of src/Core/CoreParameters.cpp, which is also what ./tulip --help-params prints: when a key is added
or a default changes there, update the appendix as well.
