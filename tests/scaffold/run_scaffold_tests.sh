#!/bin/bash
# Every option of tools/tulip-new must produce a problem that builds, passes `tulip --check` and runs a few steps.
#   tests/scaffold/run_scaffold_tests.sh <out-dir> [variant ...]
# Builds in <out-dir> (scratch) with the Tulip tree that contains this script. AMReX objects are seeded from SEED_BUILD (2D) and
# SEED_BUILD_3D (3D) so that AMReX is compiled once; AMREX_HOME / SUNDIALS_ROOT must be set if the tree has no amrex / sundials links.
set -u
here=$(cd "$(dirname "$0")/../.." && pwd)
out=${1:?usage: run_scaffold_tests.sh <out-dir> [variant ...]}; shift
mkdir -p "$out"; out=$(cd "$out" && pwd)
seed2=${SEED_BUILD:-$here/Problems/blast_2d/tmp_build_dir}
seed3=${SEED_BUILD_3D:-$here/Problems/orszag_tang_3d/tmp_build_dir}
export AMREX_HOME=${AMREX_HOME:-$here/amrex} SUNDIALS_ROOT=${SUNDIALS_ROOT:-$here/sundials}

# name | extra: "override:<core file>" runs tools/tulip-override, "--dim 3" etc. go to tulip-new | features to uncomment (names of the BEGIN/END blocks of physics.cpp and icbc.cpp)
VARIANTS=(
 "plain||"
 "single_fluid|--single-fluid|"
 "collisions||collisions"
 "cooling||cooling"
 "reactions||reactions"
 "photoionization||photoionization"
 "electrons_evolved||electrons_evolved collisions"
 "electrons_equal||electrons_equal"
 "obstacle_body||obstacle body_force"
 "custom_source||custom_source"
 "custom_engine_override|override:src/Numerics/SundialsOdeSolver.cpp|custom_engine"
 "everything|override:src/Numerics/SolverBoundaries.cpp|collisions cooling reactions photoionization electrons_evolved obstacle body_force custom_source custom_engine"
 "plain_3d|--dim 3|"
)

# uncomment every block "// BEGIN <feature>" ... "// END <feature>" of a file (what a user does in an editor)
uncomment() {  # file feature
    awk -v f="$2" '
        $0 ~ "// BEGIN " f "$" { inb = 1; print; next }
        $0 ~ "// END " f "$"   { inb = 0; print; next }
        inb { sub(/\/\/ ?/, ""); print; next }
        { print }' "$1" > "$1.tmp" && mv "$1.tmp" "$1"
}
want=("$@")
status=0
for v in "${VARIANTS[@]}"; do
    name=${v%%|*}; rest=${v#*|}; opts=${rest%%|*}; features=${rest#*|}
    if [ ${#want[@]} -gt 0 ]; then ok=0; for w in "${want[@]}"; do [ "$w" = "$name" ] && ok=1; done; [ $ok = 1 ] || continue; fi
    d="$out/$name"
    if [ -e "$d" ]; then echo "[scaffold] $name: $d exists, remove it first"; status=1; continue; fi
    ovr=""; case "$opts" in override:*) ovr=${opts#override:}; opts="" ;; esac
    # shellcheck disable=SC2086
    if ! "$here/tools/tulip-new" "p_$name" --dir "$d" $opts > "$out/$name.new.log" 2>&1; then echo "[scaffold] $name: tulip-new FAILED"; cat "$out/$name.new.log"; status=1; continue; fi
    if [ -n "$ovr" ] && ! "$here/tools/tulip-override" "$ovr" "$d" > "$out/$name.ovr.log" 2>&1; then echo "[scaffold] $name: tulip-override FAILED"; cat "$out/$name.ovr.log"; status=1; continue; fi
    for f in $features; do for file in physics.cpp icbc.cpp; do uncomment "$d/$file" "$f"; done; done
    seed=$seed2; case "$opts" in *"--dim 3"*) seed=$seed3 ;; esac
    if [ -d "$seed" ]; then
        mkdir -p "$d/tmp_build_dir"; cp -R "$seed/." "$d/tmp_build_dir/"
        find "$d/tmp_build_dir/o" "$d/tmp_build_dir/d" -type f ! -name 'AMReX*' ! -name 'amrex_*' ! -name '*.mod' ! -name f90.depends -delete
        find "$d/tmp_build_dir" -name '*.d' -exec sed -i.orig "s#\.\./\.\./amrex#$AMREX_HOME#g" {} + 2>/dev/null
        find "$d/tmp_build_dir" -name '*.d.orig' -delete 2>/dev/null
    fi
    if ! (cd "$d" && make -j6 TULIP_ROOT="$here" > build.log 2>&1); then echo "[scaffold] $name: BUILD FAILED (see $d/build.log)"; grep -E "error" "$d/build.log" | grep -v Werror | head -5; status=1; continue; fi
    if ! (cd "$d" && mpirun -np 1 ./tulip --check tulip.params > check.log 2>&1); then echo "[scaffold] $name: --check FAILED (see $d/check.log)"; grep -B2 -A8 "Abort" "$d/check.log" | head -20; status=1; continue; fi
    sed -E "s/^(max_step[[:space:]]*=).*/\1 6/" "$d/tulip.params" > "$d/tulip_short.params"
    if ! (cd "$d" && mpirun -np 2 ./tulip tulip_short.params > run.log 2>&1); then echo "[scaffold] $name: RUN FAILED (see $d/run.log)"; grep -B2 -A8 "Abort\|FAIL" "$d/run.log" | head -20; status=1; continue; fi
    steps=$(grep -c "^Step" "$d/run.log")
    echo "[scaffold] $name: built, --check ok, $steps steps run"
done
exit $status
