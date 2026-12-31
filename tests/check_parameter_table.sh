#!/bin/bash
# Compares the keys that the core code reads (src/Numerics/AmrMultifluidSolver*.cpp and Solver*.cpp, main.cpp) with the table of src/Core/CoreParameters.cpp.
# Every key that the code reads must be in the table (so that --help-params is complete); keys of the table that the code
# does not read must be AMReX keys (geometry., amr.n_cell, ...) or listed in ALLOWED_EXTRA. Exit 0 = consistent.
cd "$(dirname "$0")/.." || exit 2
table=$(grep -oE '(declare|declareInt|declareBool|declareString)\("[a-z_.0-9]+"' src/Core/CoreParameters.cpp | sed -E 's/.*\("//; s/"//')
# loops over faces in the table are written with a prefix: expand them
table="$table
$(for f in xlo xhi ylo yhi zlo zhi; do echo "tulip.bc_$f"; echo "absorbing.$f"; done)"
read_keys() {
    # <pp-variable>.query("key" / contains("key") / queryarr("key") -> namespace.key
    for spec in "pp:tulip." "pp_tulip:tulip." "pp_abs:absorbing." "pp_amr:amr." "pp_shell:shell." "pp_root:" ; do
        var=${spec%%:*}; ns=${spec#*:}
        grep -ohE "\b$var\.(query|queryarr|contains|add|get)\(\"[a-z_0-9]+\"" src/Numerics/AmrMultifluidSolver.cpp src/Numerics/Solver*.cpp main.cpp \
            | sed -E 's/.*\("//; s/"//' | sed "s/^/$ns/"
    done
}
code=$(read_keys | sort -u)
# keys that are only read to refuse them (removed options) or are read through the [io] namespace alias
ignore="restart tulip.electron_model tulip.gamma_e tulip.the_arena_is_managed tulip.ch_speed tulip.cp_damping tulip.cvode_atol tulip.enable_electron_energy tulip.enable_ambipolar_force tulip.coulomb_coupling_coeff"
status=0
for k in $code; do
    case " $ignore " in *" $k "*) continue;; esac
    if ! echo "$table" | grep -qx "$k"; then echo "read by the code but missing in the table: $k"; status=1; fi
done
for k in $(echo "$table" | sort -u); do
    case "$k" in geometry.*|amr.n_cell|amr.max_level|amr.ref_ratio|amr.blocking_factor|amr.max_grid_size) continue;; esac
    if ! echo "$code" | grep -qx "$k"; then echo "in the table but not read by the code: $k"; status=1; fi
done
[ $status = 0 ] && echo "parameter table consistent with the code ($(echo "$code" | wc -l | tr -d ' ') keys read)"
exit $status
