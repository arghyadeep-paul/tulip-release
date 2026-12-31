#!/bin/bash
# The wind with and without the shell, field-free and with the dipole; two runs at a time on 3 ranks each
#   ./run.sh && python3 compare.py
cd "$(dirname "$0")"; mkdir -p runs
one() { mkdir -p "runs/$1"; (cd "runs/$1" && mpirun --oversubscribe -n 3 ../../tulip "../../$2" problem.dipole="$3" tulip.plot_file=plt tulip.plot_dt="${DT:-1.0}" "${@:4}" > log 2>&1); echo "$1 exit $?"; }
one shell_nofield tulip.params 0 & one shell_dipole tulip.params 1 & wait
one cart_nofield tulip_cartesian.params 0 & one cart_dipole tulip_cartesian.params 1 & wait
