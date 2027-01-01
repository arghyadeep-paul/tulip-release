#!/bin/bash
# Builds and runs the unit tests of the parameter handling (shell only).
#   tests/run_unit_tests.sh            uses AMReX objects of SEED_BUILD (default: Problems/blast_2d/tmp_build_dir, built by `make` there)
#   environment: AMREX_HOME, SUNDIALS_ROOT (default: the links in the Tulip root), FC (Fortran compiler, default gfortran),
#   FLIBS (link flags of the Fortran runtime, default detected from $FC), UNIT_TEST_OUT (keep the executables and logs there)
# Also checks the rejections that end in amrex::Abort (unknown problem key, bad value, missing required key) with a deck that
# a scratch problem reads, and the consistency of the core parameter table with the code.
set -u
cd "$(dirname "$0")/.." || exit 2
root=$PWD
seed=${SEED_BUILD:-$root/Problems/blast_2d/tmp_build_dir}
amrex=${AMREX_HOME:-$root/amrex}
sundials=${SUNDIALS_ROOT:-$root/sundials}
# UNIT_TEST_OUT: keep the executables and logs in that folder (the verification drivers read the logs); otherwise a temporary one
if [ -n "${UNIT_TEST_OUT:-}" ]; then out=$UNIT_TEST_OUT; mkdir -p "$out"
else out=${TMPDIR:-/tmp}/tulip_unit_tests.$$; mkdir -p "$out"; trap 'rm -rf "$out"' EXIT; fi
status=0

tests/check_parameter_table.sh || status=1

# the 2D MPI build directory of the seed (any compiler suite: 2d.llvm.MPI.EXE, 2d.gnu.MPI.EXE, ...)
bdir=$(ls -d "$seed"/o/2d.*.MPI.EXE 2>/dev/null | head -1); bname=$(basename "${bdir:-none}")
objs=$(ls "$bdir"/AMReX*.o "$bdir"/amrex_*.o 2>/dev/null)
[ -n "$objs" ] || { echo "no AMReX objects in $seed/o/2d.*.MPI.EXE (run make in Problems/blast_2d first)"; exit 2; }
os=$(uname -s)
flags="-O1 -std=c++20 -pthread -DAMREX_EXPORT_DYNAMIC -DBL_USE_MPI -DAMREX_USE_MPI -DAMREX_GPU_MAX_THREADS=0 -DBL_SPACEDIM=2 -DAMREX_SPACEDIM=2 \
  -DBL_FORT_USE_UNDERSCORE -DAMREX_FORT_USE_UNDERSCORE -DBL_$os -DAMREX_$os -DNDEBUG -DOMPI_SKIP_MPICXX \
  -I$root -I$out/s -I$amrex/Src/Base -I$amrex/Src/Base/Parser -I$amrex/Src/AmrCore -I$amrex/Src/Boundary -I$sundials/include"
mkdir -p "$out/s"; cp "$seed"/s/$bname/AMReX_Config.H "$seed"/s/$bname/AMReX_Version.H "$out/s/" 2>/dev/null
# the Fortran runtime that the AMReX objects need (FLIBS overrides the detection)
gf_dir=$(cd "$(dirname "$(${FC:-gfortran} -print-file-name=libgfortran.a 2>/dev/null)")" 2>/dev/null && pwd -P)
LINK=${FLIBS:-"-L$gf_dir -Wl,-rpath,$gf_dir -lgfortran -lquadmath"}
[ "$os" = Darwin ] && LINK="$LINK -Wl,-flat_namespace"
mpicxx $flags tests/test_parameters.cpp src/Core/CoreParameters.cpp $objs $LINK -o "$out/test_parameters" 2>"$out/build.log" \
    || { echo "test_parameters: BUILD FAILED"; tail -20 "$out/build.log"; exit 1; }
(cd "$out" && ./test_parameters) 2>&1 | grep -vE "^$" | tail -8 ; [ "${PIPESTATUS[0]}" = 0 ] || status=1
# physics unit tests (state conversions, split formulation, photoionization engine, electron model, ray transport)
SUN="-L$sundials/lib -Wl,-rpath,$sundials/lib -lsundials_cvode -lsundials_core -lsundials_nvecserial -lsundials_sunmatrixdense -lsundials_sunlinsoldense"
run_physics_test() {   # name, extra sources, extra libs, launcher
    local name=$1 srcs=$2 libs=$3 launcher=${4:-}
    if ! mpicxx $flags tests/$name.cpp $srcs $objs $libs $LINK -o "$out/$name" 2>"$out/$name.build.log"; then
        echo "  [FAIL] $name: BUILD FAILED"; tail -8 "$out/$name.build.log"; status=1; return
    fi
    if $launcher "$out/$name" > "$out/$name.log" 2>&1; then
        echo "  [PASS] $name ($(grep -c 'PASS' "$out/$name.log") checks printed PASS)"
    else
        echo "  [FAIL] $name"; grep -E "FAIL" "$out/$name.log" | head -5; status=1
    fi
}
run_physics_test test_engine_registry "" ""
run_physics_test test_trace_species "src/Core/MultifluidState.cpp" ""
run_physics_test test_reaction_parser "" ""
run_physics_test test_hooks "src/Core/DefaultProblemHooks.cpp src/Physics/Chemistry/ChemistryFile.cpp src/Physics/Chemistry/ChemistryModel.cpp" ""
run_physics_test test_invariants "src/Core/MultifluidState.cpp" ""
run_physics_test test_split_formulation "src/Core/MultifluidState.cpp" ""
run_physics_test test_photo_engine "src/Core/DefaultProblemHooks.cpp src/Numerics/SundialsOdeSolver.cpp src/Physics/Chemistry/ChemistryFile.cpp src/Physics/Chemistry/ChemistryModel.cpp" "$SUN"
run_physics_test test_electron_model "src/Core/DefaultProblemHooks.cpp src/Numerics/SundialsOdeSolver.cpp src/Physics/Chemistry/ChemistryFile.cpp src/Physics/Chemistry/ChemistryModel.cpp" "$SUN"
run_physics_test test_chemistry_file "src/Core/DefaultProblemHooks.cpp src/Physics/Chemistry/ChemistryFile.cpp src/Physics/Chemistry/ChemistryModel.cpp" ""
run_physics_test test_ray_transport "" "" "mpirun -np 2"

for c in "unknown:unknown problem parameter" "range:must be >=" "integer:must be an integer" "choice:must be one of" "required:is required but not" "undeclared:declares none" \
         "core_range:tulip.boundary_slopes = 2: must be <= 1" "core_above:tulip.cfl = .*must be > 0" "core_integer:must be an integer" \
         "line:neither 'key = value' nor a .section. header"; do
    name=${c%%:*}; want=${c#*:}
    if (cd "$out" && ./test_parameters --reject "$name") > "$out/rej.log" 2>&1; then
        echo "  [FAIL] rejection case '$name': the run was not stopped"; status=1
    elif grep -q "$want" "$out/rej.log"; then
        echo "  [PASS] rejection case '$name'"
    else
        echo "  [FAIL] rejection case '$name': message lacks '$want'"; status=1
    fi
done
for c in "noref:has no reference" "element:does not conserve the element" "charge:does not conserve the charge" "law:unknown rate law" \
         "nparams:takes 4 parameters" "rule:state how the products share" "name:unknown name 'nonsense'" "temp:temperature is required" \
         "key:unknown key 'temp'" "twice:is given twice" "line:is key = value" "block:unknown block" "format:format 2" \
         "clamp:clamp_T is a numerical choice" "drpairs:takes pairs c_i E_i" "kfrange:needs 0 < T1 < T2" "vernerzn:VERNER_TOTAL Z N: integers"; do
    name=${c%%:*}; want=${c#*:}
    if (cd "$out" && "$out/test_chemistry_file" --reject "$name") > "$out/rej.log" 2>&1; then
        echo "  [FAIL] chemistry file rejection case '$name': the run was not stopped"; status=1
    elif grep -q "$want" "$out/rej.log"; then
        echo "  [PASS] chemistry file rejection case '$name'"
    else
        echo "  [FAIL] chemistry file rejection case '$name': message lacks '$want'"; status=1
    fi
done
for c in "unknown:unknown species 'Xe'" "arrow:needs exactly one" "coefficient:must be >= 1" "charge:does not balance" "term:coefficient is written with a space" \
         "ambiguous:must be stated" "inherit_unknown:inherit: unknown species 'Xe'" "inherit_side:the first must be a reactant" \
         "inherit_mass:cannot be made of the particles" "inherit_twice:appears in two pairs"; do
    name=${c%%:*}; want=${c#*:}
    if "$out/test_reaction_parser" --reject "$name" > "$out/rej.log" 2>&1; then
        echo "  [FAIL] parser rejection case '$name': the run was not stopped"; status=1
    elif grep -q "$want" "$out/rej.log"; then
        echo "  [PASS] parser rejection case '$name'"
    else
        echo "  [FAIL] parser rejection case '$name': message lacks '$want'"; status=1
    fi
done
if "$out/test_engine_registry" --reject duplicate > "$out/rej.log" 2>&1; then
    echo "  [FAIL] engine registry: a duplicate id was accepted"; status=1
elif grep -q "registered twice" "$out/rej.log"; then
    echo "  [PASS] engine registry: duplicate id rejected"
else
    echo "  [FAIL] engine registry: message lacks 'registered twice'"; status=1
fi
exit $status
