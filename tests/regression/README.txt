Regression harness
==================

Shell only, no Python. Byte-for-byte comparison of plotfiles between two Tulip trees.

    # reference from main (a git worktree, so main is never touched)
    git worktree add --detach /tmp/main_tree main
    export AMREX_HOME=<amrex>  SUNDIALS_ROOT=<sundials>        # a worktree has no amrex / sundials links
    tests/regression/run_regression.sh run /tmp/main_tree /tmp/ref
    # this tree
    tests/regression/run_regression.sh run . /tmp/new
    tests/regression/run_regression.sh compare /tmp/ref /tmp/new      # exit 0 = every plotfile identical

Eight 2D problems run, 2 MPI ranks each, about one minute in total after the first build. Runs of the same tree are
bit-reproducible (checked: two runs of main compare identical), so any difference is a real change.
A change that is allowed to alter the numerics must not use this comparison.
