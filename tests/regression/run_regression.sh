#!/bin/bash
# ==============================================================================
# TULIP regression harness (shell only).
#
#   tests/regression/run_regression.sh run     <tulip-tree> <out-dir> [problem ...]
#   tests/regression/run_regression.sh compare <ref-out-dir> <new-out-dir> [problem ...]
#
# run:      for each problem, builds the problem of <tulip-tree> in a scratch copy of its directory, runs a short version
#           of its deck (max_step and stop_time replaced in a copy of the deck; the final state is always written) and
#           keeps the plotfiles in <out-dir>/<problem>/.
# compare:  byte-for-byte comparison of the plotfiles of two run directories (diff -r). Any difference is reported.
#           Exit status 0 = all identical. Deterministic runs (same np, same binary flags) must compare equal.
#
# Environment: AMREX_HOME and SUNDIALS_ROOT must point to AMReX and SUNDIALS if <tulip-tree> has no 'amrex' / 'sundials'
# links (a git worktree has none). SEED_BUILD (default: Problems/blast_2d/tmp_build_dir of the main checkout) provides
# prebuilt AMReX objects, so that AMReX is compiled once; the TULIP and problem objects are always rebuilt.
# One job at a time: do not start several runs next to each other (memory).
# ==============================================================================
set -u

# name:max_step:mpi_ranks   (2D problems that run in seconds; photoionization problems exercise the CVODE path)
DEFAULT_PROBLEMS="sod:40:2 orszag_tang_2d:30:2 blast_2d:20:2 electron_test:60:2 photoionization:30:2 photoionization_shadow:3:2 template_problem:5:2 hydrogen_escape_2D:3:2"

mode=${1:-}
case "$mode" in
run)
    tree=$(cd "$2" && pwd); out=$3; shift 3
    mkdir -p "$out"; out=$(cd "$out" && pwd)
    here=$(cd "$(dirname "$0")/../.." && pwd)
    seed=${SEED_BUILD:-$here/Problems/blast_2d/tmp_build_dir}
    export AMREX_HOME=${AMREX_HOME:-$tree/amrex}
    export SUNDIALS_ROOT=${SUNDIALS_ROOT:-$tree/sundials}
    list="$*"; [ -z "$list" ] && list=$DEFAULT_PROBLEMS
    for entry in $list; do
        IFS=: read -r name steps np <<<"$entry"
        : "${steps:=20}"; : "${np:=2}"
        src=$tree/Problems/$name; work=$out/$name
        [ -d "$src" ] || { echo "[run] $name: no such problem in $tree"; continue; }
        echo "[run] $name (max_step $steps, $np ranks)"
        rm -rf "$work"; mkdir -p "$work"
        (cd "$src" && tar cf - --exclude tmp_build_dir --exclude 'plt*' --exclude '*.ex' --exclude tulip \
            --exclude '*.png' --exclude build --exclude '*.o' .) | (cd "$work" && tar xf -)
        # prebuilt AMReX objects only; every TULIP / problem object is rebuilt
        if [ -d "$seed" ]; then
            mkdir -p "$work/tmp_build_dir"; cp -R "$seed/." "$work/tmp_build_dir/"
            find "$work/tmp_build_dir/o" "$work/tmp_build_dir/d" -type f ! -name "AMReX*" ! -name "amrex_*" ! -name "*.mod" ! -name f90.depends -delete
            # the dependency files of the seed hold paths relative to the directory they were built in
            find "$work/tmp_build_dir" -name "*.d" -exec sed -i.orig "s#\.\./\.\./amrex#$AMREX_HOME#g" {} +
            find "$work/tmp_build_dir" -name "*.d.orig" -delete   # (-i.orig: the same syntax for BSD and GNU sed)
        fi
        # short deck: replace max_step and stop_time (a key already in the deck cannot be given again on the command line)
        sed -E -e "s/^([[:space:]]*(tulip\.)?max_step[[:space:]]*=).*/\1 $steps/" \
               -e "s/^([[:space:]]*(tulip\.)?stop_time[[:space:]]*=).*/\1 1.0e9/" \
               "$src/tulip.params" > "$work/tulip_regression.params"
        # optional extra substitution on the deck, e.g. EXTRA_SED='s/^cvode_rtol.*/cvode_rtol = 1.0e-10/' (tighter tolerances
        # make a comparison of two builds that differ at round-off level meaningful)
        if [ -n "${EXTRA_SED:-}" ]; then sed -E -i.orig -e "$EXTRA_SED" "$work/tulip_regression.params" && rm -f "$work/tulip_regression.params.orig"; fi
        if ! (cd "$work" && make -j6 TULIP_ROOT="$tree" > build.log 2>&1); then
            echo "[run] $name: BUILD FAILED (see $work/build.log)"; continue
        fi
        # keys given on the command line (not in the decks): by default the switches that are on by default since the references
        # were made (the generic force split, user guide, chapter "Collisionally Coupled Species"), off, so that the comparison stays byte for byte
        if ! (cd "$work" && mpirun -np "$np" ./tulip tulip_regression.params ${REGRESSION_ARGS-tulip.pressure_split=0 tulip.coupled_dissipation=0} > run.log 2>&1); then
            echo "[run] $name: RUN FAILED (see $work/run.log)"; continue
        fi
        echo "[run] $name: done, $(ls -d "$work"/plt* 2>/dev/null | wc -l | tr -d ' ') plotfile(s)"
    done
    ;;
compare)
    ref=$2; new=$3; shift 3
    list="$*"; if [ -z "$list" ]; then for e in $DEFAULT_PROBLEMS; do list="$list ${e%%:*}"; done; fi
    bad=0
    for name in $list; do
        name=${name%%:*}
        if [ ! -d "$ref/$name" ] || [ ! -d "$new/$name" ]; then echo "[compare] $name: MISSING run"; bad=1; continue; fi
        nref=$(ls -d "$ref/$name"/plt* 2>/dev/null | wc -l | tr -d ' ')
        if [ "$nref" = 0 ]; then echo "[compare] $name: no plotfile in reference"; bad=1; continue; fi
        ok=1
        for p in "$ref/$name"/plt*; do
            q="$new/$name/$(basename "$p")"
            if [ ! -d "$q" ] || ! diff -rq "$p" "$q" > /dev/null; then ok=0; echo "[compare] $name: DIFFERS in $(basename "$p")"; fi
        done
        [ "$ok" = 1 ] && echo "[compare] $name: identical ($nref plotfile(s))" || bad=1
    done
    exit $bad
    ;;
*)
    sed -n 2,20p "$0"; exit 2 ;;
esac
