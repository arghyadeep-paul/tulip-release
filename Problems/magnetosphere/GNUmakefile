# ==============================================================================
# Solar wind - magnetosphere interaction (HLL + background dipole field)
#
#   make -j6                 - 3D build (default)  -> run with tulip.params
#   make -j6 DIM=2           - 2D meridional-plane build -> run with tulip_2d.params
#   mpirun -np 6 ./tulip tulip.params
# ==============================================================================

TULIP_ROOT ?= ../..
DIM        ?= 3
USE_MPI    ?= TRUE
USE_OMP    ?= FALSE
USE_CUDA   ?= FALSE
USE_HIP    ?= FALSE
USE_SYCL   ?= FALSE

include $(TULIP_ROOT)/make/Tulip.mak
