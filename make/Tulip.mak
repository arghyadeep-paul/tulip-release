# ==============================================================================
# TULIP build driver (included by the GNUmakefile of every problem)
# ==============================================================================
#
# Targets and options:
#   make                     - Multi-core distributed CPU with MPI (default)
#   make USE_MPI=FALSE       - Serial build (no mpirun)
#   make USE_CUDA=TRUE       - NVIDIA GPU acceleration via nvcc (CUDA)
#   make USE_HIP=TRUE        - AMD GPU acceleration via hipcc (ROCm)
#   make USE_SYCL=TRUE       - Intel GPU acceleration via icpx -fsycl (OneAPI)
#   make DIM=2 / make DIM=3  - 2D or 3D spatial dimensions
#   make COMP=llvm/gnu/intel - Compiler suite selection
#   make DEBUG=TRUE          - Debug symbols and assertion checks
#   make MAX_SPECIES=20      - Compile-time limit of the fluid species (default 16)
#   make MAX_PHOTO_CHANNELS=64 - Compile-time limit of the photoionization absorption channels (default 32)
#   make -j<N>               - Parallel build using N compilation threads
#   make clean               - Remove object files and executables
#   make run                 - Build and run with local tulip.params
#
# ==============================================================================

TULIP_ROOT ?= $(abspath $(dir $(lastword $(MAKEFILE_LIST)))/..)

# AMReX and SUNDIALS: the links amrex/ and sundials/ in the TULIP directory, unless AMREX_HOME / SUNDIALS_ROOT are set
AMREX_HOME    ?= $(TULIP_ROOT)/amrex
SUNDIALS_ROOT ?= $(TULIP_ROOT)/sundials

# Fallback to sundials_install inside tulip root if sundials is absent
ifeq ($(wildcard $(SUNDIALS_ROOT)/include),)
  ifneq ($(wildcard $(TULIP_ROOT)/sundials_install/include),)
    SUNDIALS_ROOT := $(TULIP_ROOT)/sundials_install
  endif
endif

# Default hardware and dimensional settings
DIM      ?= 2
USE_MPI  ?= TRUE
USE_OMP  ?= FALSE
USE_CUDA ?= FALSE
USE_HIP  ?= FALSE
USE_SYCL ?= FALSE
DEBUG    ?= FALSE

ifeq ($(shell uname -s),Darwin)
  COMP ?= llvm
endif

# Executable base name (e.g. tulip2d.gnu.MPI.ex or tulip3d.llvm.MPI.ex)
EBASE = tulip
# Library directory of SUNDIALS: lib/ if it holds the CVODE library, else lib64/ (the default install directory of CMake on many Linux systems)
ifneq ($(wildcard $(SUNDIALS_ROOT)/lib/libsundials_cvode.*),)
  SUNDIALS_LIB := $(SUNDIALS_ROOT)/lib
else ifneq ($(wildcard $(SUNDIALS_ROOT)/lib64/libsundials_cvode.*),)
  SUNDIALS_LIB := $(SUNDIALS_ROOT)/lib64
else
  SUNDIALS_LIB := $(SUNDIALS_ROOT)/lib
endif
LIBRARY_LOCATIONS += $(SUNDIALS_ROOT)/lib
ifneq ($(wildcard $(SUNDIALS_ROOT)/lib64),)
  LIBRARY_LOCATIONS += $(SUNDIALS_ROOT)/lib64
endif
INCLUDE_LOCATIONS += $(SUNDIALS_ROOT)/include

# Include AMReX definitions
include $(AMREX_HOME)/Tools/GNUMake/Make.defs

# Compile-time limits of the per-cell arrays (a GPU thread cannot allocate memory): the number of fluid species and the number
# of absorption channels of the photoionization (not the number of spectral bins, which is not limited). Set them in the
# GNUmakefile of the problem (MAX_SPECIES = 17) or on the command line (make MAX_SPECIES=17). They are passed to every file of
# the build; make/tulip_limits.sh rebuilds the TULIP and problem objects when they change (objects with different array sizes
# must never be linked together).
MAX_SPECIES        ?= 16
MAX_PHOTO_CHANNELS ?= 32
ifneq ($(shell $(TULIP_ROOT)/make/tulip_limits.sh $(CURDIR) '$(MAX_SPECIES)' '$(MAX_PHOTO_CHANNELS)' && echo ok),ok)
  $(error MAX_SPECIES and MAX_PHOTO_CHANNELS must be positive integers (got '$(MAX_SPECIES)', '$(MAX_PHOTO_CHANNELS)'))
endif
DEFINES += -DTULIP_MAX_SPECIES=$(MAX_SPECIES) -DTULIP_MAX_PHOTO_CHANNELS=$(MAX_PHOTO_CHANNELS)

# AMReX core packages (Base, AmrCore, Boundary)
include $(AMREX_HOME)/Src/Base/Make.package
include $(AMREX_HOME)/Src/AmrCore/Make.package
include $(AMREX_HOME)/Src/Boundary/Make.package

# Search paths for Tulip core and problem files
VPATH_LOCATIONS += $(CURDIR) $(TULIP_ROOT)
INCLUDE_LOCATIONS += $(CURDIR) $(TULIP_ROOT) $(SUNDIALS_ROOT)/include

# If SUNDIALS was compiled with MPI, its headers/symbols require MPI even when USE_MPI=FALSE
ifeq ($(USE_MPI),FALSE)
  MPI_SHOWME_INC := $(shell mpicxx --showme:incdirs 2>/dev/null)
  ifneq ($(MPI_SHOWME_INC),)
    INCLUDE_LOCATIONS += $(MPI_SHOWME_INC)
  else ifneq ($(wildcard /opt/homebrew/include/mpi.h),)
    INCLUDE_LOCATIONS += /opt/homebrew/include
  else ifneq ($(wildcard /opt/homebrew/Cellar/open-mpi/*/include),)
    INCLUDE_LOCATIONS += $(firstword $(wildcard /opt/homebrew/Cellar/open-mpi/*/include))
  endif

  MPI_SHOWME_LINK := $(shell mpicxx --showme:link 2>/dev/null)
  ifneq ($(MPI_SHOWME_LINK),)
    LIBRARIES += $(MPI_SHOWME_LINK)
  else ifneq ($(wildcard /opt/homebrew/lib/libmpi*),)
    LIBRARY_LOCATIONS += /opt/homebrew/lib
    LIBRARIES += -lmpi
  else ifneq ($(wildcard /opt/homebrew/Cellar/open-mpi/*/lib),)
    LIBRARY_LOCATIONS += $(firstword $(wildcard /opt/homebrew/Cellar/open-mpi/*/lib))
    LIBRARIES += -lmpi
  endif
endif

# Tulip core source files
# Core sources: main.cpp and EVERY .cpp under src/ (a new core file, e.g. an engine of src/Physics/Sources, is compiled without
# editing this makefile). A file of the same name in the problem directory is compiled instead (VPATH: CURDIR comes first).
TULIP_CORE_SRC_PATHS := $(shell cd $(TULIP_ROOT) && find src -name '*.cpp' | sort)
TULIP_CORE_CPP := main.cpp $(notdir $(TULIP_CORE_SRC_PATHS))
VPATH_LOCATIONS += $(sort $(addprefix $(TULIP_ROOT)/,$(dir $(TULIP_CORE_SRC_PATHS))))
CEXE_sources += $(TULIP_CORE_CPP)

# The capability switches of Config.H were removed: they are fields of PhysicsConfig, set in ProblemSetupPhysics (physics.cpp)
ifneq ($(shell grep -E -l 'constexpr[[:space:]]+bool[[:space:]]+(ENABLE_[A-Z_]+|HAS_[A-Z_]+)' $(CURDIR)/Config.H 2>/dev/null),)
  $(error Config.H defines capability switches (ENABLE_* / HAS_*) that were removed. Switch the features on in ProblemSetupPhysics (physics.cpp), e.g. config.enable_photoionization = true; config.has_obstacle = true; Config.H keeps only macros such as TULIP_POSITIVITY_FLOOR)
endif

# Core files that the problem directory overrides: reported here and in the log of the run; tulip_overrides_generated.cpp is
# (re)written for the log, and the objects are cleaned when the set of overridden files changes (make/tulip_overrides.sh)
TULIP_OVERRIDE_REPORT := $(shell $(TULIP_ROOT)/make/tulip_overrides.sh $(TULIP_ROOT) $(CURDIR) $(TULIP_CORE_CPP))   # the report goes to stderr

# Problem-specific sources: automatically collects all .cpp in local problem dir.
# If a core source file (e.g. AmrMultifluidSolver.cpp) is copied to the problem directory,
# it overrides the core version via VPATH precedence without duplicate symbols.
# (the listing comes from the shell: make caches directory contents read earlier, so a file that the script above wrote or
# removed would not be seen by $(wildcard))
PROBLEM_CPP_FILES := $(filter-out $(CEXE_sources), $(notdir $(shell ls $(CURDIR)/*.cpp 2>/dev/null)))
CEXE_sources += $(PROBLEM_CPP_FILES)

# Hook signature check on the files of the problem directory. A function of a problem file that has no previous declaration is
# either a helper (make it static, put it in an anonymous namespace, or declare it in a header) or a hook whose signature differs
# from src/Core/ProblemInterface.H / PhotoHooks.H: the weak default of the hook would then stay in use without any message.
# Core files (and copies of core files that override them) are not checked.
ifeq ($(COMP),gnu)
  TULIP_HOOK_CHECK = -Werror=missing-declarations
else ifeq ($(COMP),llvm)
  TULIP_HOOK_CHECK = -Werror=missing-prototypes
endif
TULIP_PROBLEM_OBJS = $(addprefix $(objEXETempDir)/,$(PROBLEM_CPP_FILES:.cpp=.o))

# SUNDIALS library linkage: every library before the ones it uses (cvode -> linear solver -> matrix -> vector -> core), so
# that static SUNDIALS libraries (BUILD_SHARED_LIBS=OFF) link as well as shared ones
LIBRARIES += -L$(SUNDIALS_LIB) -lsundials_cvode -lsundials_sunlinsoldense -lsundials_sunmatrixdense -lsundials_nvecserial
ifneq ($(wildcard $(SUNDIALS_LIB)/libsundials_core.*),)
  LIBRARIES += -lsundials_core
else ifneq ($(wildcard $(SUNDIALS_LIB)/libsundials_generic.*),)
  LIBRARIES += -lsundials_generic
endif

# Dynamic loader rpath configuration for macOS and Linux. The path is made absolute: a relative run path (the default
# ../../sundials/lib) would be resolved from the directory where the executable is STARTED, so that a run outside the problem
# directory (a run directory on a cluster, tests/verify_electron_model.py) would not find a shared SUNDIALS library
ifeq ($(shell uname -s),Darwin)
  LIBRARIES += -Wl,-rpath,$(abspath $(SUNDIALS_LIB))
  ifneq ($(wildcard /usr/local/gfortran/lib),)
    LIBRARIES += -Wl,-rpath,/usr/local/gfortran/lib
  endif
else
  LIBRARIES += -Wl,-rpath=$(abspath $(SUNDIALS_LIB))
endif

# Default target (first target in makefile)
default: tulip

# Include AMReX build rules
include $(AMREX_HOME)/Tools/GNUMake/Make.rules

$(TULIP_PROBLEM_OBJS): CXXFLAGS += $(TULIP_HOOK_CHECK)

# Symlink rule: creates/updates ./tulip -> $(executable)
tulip: $(executable)
	@ln -sf $(executable) tulip$(USERSuffix)
	@echo "========================================================"
	@echo " Build successful: $(executable)"
	@echo " Local binary:     ./tulip$(USERSuffix) -> $(executable)"
	@echo " Run with:         ./tulip$(USERSuffix) tulip.params"
	@echo "========================================================"

run: tulip
	@./tulip$(USERSuffix) tulip.params

clean::
	@rm -f tulip$(USERSuffix)

.PHONY: default run
