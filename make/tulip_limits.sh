#!/bin/sh
# Compile-time limits of the per-cell arrays (called by Tulip.mak when make reads the makefile).
#
#   make/tulip_limits.sh <problem-dir> <MAX_SPECIES> <MAX_PHOTO_CHANNELS>
#
# The limits are passed to every file of the build (-DTULIP_MAX_SPECIES, -DTULIP_MAX_PHOTO_CHANNELS; src/Core/Types.H,
# src/Physics/Radiation/PhotoChemistry.H). Objects compiled with different limits must never be linked together: their
# per-cell arrays would have different sizes. The script records the limits of the last build in
# <problem-dir>/tmp_build_dir/tulip_limits.last and, if they changed, removes the object files of the build directory that
# are not AMReX's (AMReX does not use the limits), so that TULIP and the problem are recompiled. A build directory without a
# record was built before the limits were options, with the defaults 16 and 32.
prob=$1; nsp=$2; nch=$3
last="$prob/tmp_build_dir/tulip_limits.last"
for v in "$nsp" "$nch"; do
    case "$v" in
        ''|*[!0-9]*|0*) echo "TULIP: MAX_SPECIES and MAX_PHOTO_CHANNELS must be positive integers (got '$nsp', '$nch')" >&2; exit 1 ;;
    esac
done
now="MAX_SPECIES=$nsp MAX_PHOTO_CHANNELS=$nch"
old=$(cat "$last" 2>/dev/null)
[ -n "$old" ] || old="MAX_SPECIES=16 MAX_PHOTO_CHANNELS=32"
if [ "$now" != "$old" ]; then
    if [ -d "$prob/tmp_build_dir/o" ]; then
        find "$prob/tmp_build_dir/o" "$prob/tmp_build_dir/d" -type f ! -name 'AMReX*' ! -name 'amrex_*' ! -name '*.mod' ! -name f90.depends -delete 2>/dev/null
        echo "TULIP: limits changed ($old -> $now): the TULIP and problem objects are rebuilt" >&2
    fi
fi
mkdir -p "$prob/tmp_build_dir" 2>/dev/null
[ "$now" = "$(cat "$last" 2>/dev/null)" ] || echo "$now" > "$last"
[ "$nsp" = 16 ] && [ "$nch" = 32 ] || echo "TULIP: compile-time limits $now" >&2
exit 0
