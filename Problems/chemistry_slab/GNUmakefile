# ==============================================================================
# chemistry_slab: a closed box of gas irradiated by the star of a chemistry file, for checking a network in the solver
# (any file of chemistry/; README.txt).
#
#   make -j8                 - 2D build with MPI (default)
#   mpirun -np 2 ./tulip2d.llvm.MPI.ex tulip.params
# ==============================================================================

TULIP_ROOT  ?= ../..
DIM         ?= 2
USE_MPI     ?= TRUE
USE_OMP     ?= FALSE
USE_CUDA    ?= FALSE
USE_HIP     ?= FALSE
USE_SYCL    ?= FALSE
MAX_SPECIES ?= 16

include $(TULIP_ROOT)/make/Tulip.mak
