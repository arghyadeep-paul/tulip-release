TULIP_ROOT ?= ../..
DIM        ?= 2
USE_MPI    ?= TRUE
USE_OMP    ?= FALSE
USE_CUDA   ?= FALSE
USE_HIP    ?= FALSE
USE_SYCL   ?= FALSE

# The electron model is fixed when the problem is built (physics.cpp): the default is Evolved; the variants are built with
#   make ELECTRON_MODEL=None          (no electrons)
#   make ELECTRON_MODEL=EqualTemperature
# Each variant has its own build directory and executable (tulip2d.llvm.MPI.<Model>.ex, link ./tulip.<Model>).
ifdef ELECTRON_MODEL
  DEFINES += -DELECTRON_TEST_MODEL=$(ELECTRON_MODEL)
  USERSuffix = .$(ELECTRON_MODEL)
endif

include $(TULIP_ROOT)/make/Tulip.mak
