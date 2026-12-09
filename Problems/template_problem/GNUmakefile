# ==============================================================================
# Tulip Problem GNUmakefile
#
# HARDWARE & EXECUTION MODES:
#   make                     - Multi-core distributed CPU with MPI (default)
#   make USE_MPI=FALSE       - Single-core serial CPU (zero MPI dependencies, no mpirun)
#   make USE_CUDA=TRUE       - NVIDIA GPU acceleration via nvcc (CUDA)
#   make USE_HIP=TRUE        - AMD GPU acceleration via hipcc (ROCm)
#   make USE_SYCL=TRUE       - Intel GPU acceleration via icpx -fsycl (OneAPI)
#   make DIM=3               - 3D spatial simulation
#   make MAX_SPECIES=20      - more than 16 fluid species (compile-time limit; also MAX_PHOTO_CHANNELS, default 32)
#   make -j8                 - Parallel build with 8 compilation threads
#   make clean               - Remove object files and executables
#   make run                 - Build and run simulation with tulip.params
# ==============================================================================

TULIP_ROOT ?= ../..
DIM        ?= 2
USE_MPI    ?= TRUE
USE_OMP    ?= FALSE
USE_CUDA   ?= FALSE
USE_HIP    ?= FALSE
USE_SYCL   ?= FALSE

include $(TULIP_ROOT)/make/Tulip.mak
