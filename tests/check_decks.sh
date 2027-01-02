#!/bin/bash
# Reads EVERY deck of every problem with `tulip --check` (unknown keys, bad values, missing hooks stop the run) in a build of the
# right dimension (2D or 3D from the deck). Builds in <out-dir> (scratch); AMReX objects are seeded as in run_regression.sh.
# <out-dir> has the layout of the repository, Problems/<problem>.<dim> and chemistry (a link), so that a deck finds the files that
# it names relative to its directory, such as ../../chemistry/hhe_deuterium.chem.
#   tests/check_decks.sh <out-dir> [problem ...]
set -u
here=$(cd "$(dirname "$0")/.." && pwd)
out=${1:?usage: check_decks.sh <out-dir> [problem ...]}; shift
mkdir -p "$out/Problems"; out=$(cd "$out" && pwd)
ln -sfn "$here/chemistry" "$out/chemistry"
export AMREX_HOME=${AMREX_HOME:-$here/amrex} SUNDIALS_ROOT=${SUNDIALS_ROOT:-$here/sundials}
seed2=${SEED_BUILD:-$here/Problems/blast_2d/tmp_build_dir}
seed3=${SEED_BUILD_3D:-$here/Problems/orszag_tang_3d/tmp_build_dir}
status=0
list="$*"; [ -z "$list" ] && list=$(cd "$here/Problems" && ls -d */ | tr -d /)
for p in $list; do
    [ -f "$here/Problems/$p/GNUmakefile" ] || continue
    for deck in "$here/Problems/$p"/*.params; do
        [ -f "$deck" ] || continue
        # dimension from n_cell: two values, or three with a last value of 1, is a 2D deck
        dim=$(awk -F= '/^[[:space:]]*(n_cell|amr.n_cell)[[:space:]]*=/ {sub(/#.*/,"",$2); n=split($2,a," "); print (n==2 || (n==3 && a[3]==1)) ? 2 : 3; exit}' "$deck")
        [ "$dim" = 2 ] || [ "$dim" = 3 ] || dim=2
        w="$out/Problems/$p.$dim"
        if [ ! -d "$w" ]; then
            mkdir -p "$w"
            (cd "$here/Problems/$p" && tar cf - --exclude tmp_build_dir --exclude 'plt*' --exclude '*.ex' --exclude 'tulip@' --exclude '*.png' --exclude '*.params' .) | (cd "$w" && tar xf -)
            seed=$seed2; [ "$dim" = 3 ] && seed=$seed3
            mkdir -p "$w/tmp_build_dir"; cp -R "$seed/." "$w/tmp_build_dir/"
            find "$w/tmp_build_dir/o" "$w/tmp_build_dir/d" -type f ! -name 'AMReX*' ! -name 'amrex_*' ! -name '*.mod' ! -name f90.depends -delete
            find "$w/tmp_build_dir" -name '*.d' -exec sed -i.orig "s#\.\./\.\./amrex#$AMREX_HOME#g" {} +
            find "$w/tmp_build_dir" -name '*.d.orig' -delete
            if ! (cd "$w" && make -j6 DIM=$dim TULIP_ROOT="$here" > build.log 2>&1); then echo "[decks] $p ($dim D): BUILD FAILED ($w/build.log)"; status=1; continue; fi
        fi
        [ -x "$w/tulip" ] || continue
        if (cd "$w" && mpirun -np 1 ./tulip --check "$deck" > "chk_$(basename "$deck").log" 2>&1); then
            echo "[decks] $p/$(basename "$deck") (${dim}D): ok"
        else
            echo "[decks] $p/$(basename "$deck") (${dim}D): FAILED"; grep -a -m3 -A3 "Abort::" "$w/chk_$(basename "$deck").log" | cut -c1-230; status=1
        fi
    done
done
exit $status
