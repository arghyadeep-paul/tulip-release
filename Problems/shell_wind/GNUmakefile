# ==============================================================================
# Magnetised wind of a planet, the base on the spherical shell ([shell], 3D)
#
#   make -j8
#   mpirun -np 8 ./tulip tulip.params            - base on the shell
#   mpirun -np 8 ./tulip tulip_cartesian.params  - the same planet on Cartesian levels alone
# ==============================================================================

TULIP_ROOT ?= ../..
DIM         = 3
USE_MPI    ?= TRUE

include $(TULIP_ROOT)/make/Tulip.mak
