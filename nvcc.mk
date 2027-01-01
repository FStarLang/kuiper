# Must be included after .common.mk, .configure.mk, and defininig OUTDIR

NVCC_FLAGS += -O3
NVCC_FLAGS += -I include
NVCC_FLAGS += -I obj # needed for files in test/ only..
NVCC_ARCH ?= $(if $(KUIPER_NVCC_ARCH),$(KUIPER_NVCC_ARCH),native)
NVCC_FLAGS += -arch=$(NVCC_ARCH)
NVCC_FLAGS += -DKUIPER_CFG_TENSORCORES=$(KUIPER_CFG_TENSORCORES)

%.o: %.cu %.h include/*.h include/*/*.h
	$(call msg,"NVCC")
	$(Q)nvcc $(NVCC_FLAGS) -o $@ -c $<

# PyTorch compiles every C++/CUDA extension with these, which take away the
# implicit conversions and operators of CUDA's 16-bit float types.  Extracted
# kernels are meant to be usable there, so every one of them is also compiled
# with the flags.
TORCH_NVCC_FLAGS := -D__CUDA_NO_HALF_OPERATORS__ -D__CUDA_NO_HALF_CONVERSIONS__ \
                    -D__CUDA_NO_BFLOAT16_CONVERSIONS__ -D__CUDA_NO_HALF2_OPERATORS__

%.torch.o: %.cu %.h include/*.h include/*/*.h
	$(call msg,"NVCC TORCH")
	$(Q)nvcc $(NVCC_FLAGS) $(TORCH_NVCC_FLAGS) -o $@ -c $<

remove__ = $(firstword $(subst __, ,$(patsubst Test_%,%,$1)))

.SECONDEXPANSION:
# We depend on the .h and .cu only because of hacky tests like
# Test_Kuiper_Example_TensorCore. Otherwise the .h should be enough.
$(OUTDIR)/Test_%.o: test/Test_%.cu test/test-common.h test/*.c.inc include/*.h include/*/*.h $(OUTDIR)/$$(call remove__, Test_%).h $(OUTDIR)/$$(call remove__, Test_%).cu
	$(call msg,"NVCC")
	$(Q)nvcc $(NVCC_FLAGS) -o $@ -c $<

# argh
.SECONDEXPANSION:
$(OUTDIR)/%.exe: $(OUTDIR)/%.o $(OUTDIR)/$$(call remove__, %).o
	$(call msg,"NVLD")
	$(Q)nvcc $(NVCC_FLAGS) $(NVLD_CFLAGS) -o $@ $^

.PHONY: nvidia-smi-check
nvidia-smi-check:
	@out=$$(nvidia-smi 2>&1) || { printf '%s\n*** nvidia-smi failed! Is CUDA set up properly?\n' "$$out" >&2; false; }

$(OUTDIR)/%.output: $(OUTDIR)/%.exe nvidia-smi-check
	timeout -k 1 180 $< > $@

test/%.output.expected:
	$(error You need to create the '$@' file)

$(OUTDIR)/%.test: $(OUTDIR)/%.output test/%.output.expected
	./scripts/diff.sh $^
	$(call msg,"TEST OK")
	@touch $@

$(OUTDIR)/%.accept: $(OUTDIR)/%.output
	$(call msg,"ACCEPT")
	$(Q)cp $< $(patsubst $(OUTDIR)/%,test/%,$<).expected

TESTS+=$(notdir $(basename $(wildcard test/Test_*.cu)))

# WGMMA is architecture-specific. Keep the Hopper runtime test opt-in;
# extraction and verification of its example remain part of the normal build.
ifneq ($(NVCC_ARCH),sm_90a)
NOTEST += Test_Kuiper_Example_TensorCore_WGMMA
endif

# NOTEST += Test_Kuiper_Softmax__F16
ifeq ($(KUIPER_CFG_TENSORCORES),0)
NOTEST += $(foreach f,$(TESTS),$(if $(findstring TensorCore,$(f)),$(f)))
endif

# Disable softmax 16. It works fine locally (outside of docker)
# but fails within in with undefined __hdiv. The nvcc there is slightly
# older. Suprisignly using / just works, but that fails for other
# operators. Forget it for now, but we should be principled about using
# the correct feature flags or whatever.

TESTS := $(filter-out $(NOTEST), $(TESTS))

EXTRACT :=
EXTRACT_MINIMAL :=

# Extract everything in src/examples
EXTRACT += $(wildcard src/examples/*.fst)
# Extract everything in src/klas , they are the C api for the library
EXTRACT += $(wildcard src/klas/*.fst)
EXTRACT += src/lib/graph/Kuiper.GraphDist.fst
# Kuiper.Externs, which declares the C vocabulary the extraction rules emit,
# used to need listing here.  It now lives under src/lib/ and so is never
# picked up by the src/examples wildcard in the first place.
NOEXTRACT :=

# The Inst.fst modules just contain an instantiation function, not to be extracted.
INST_MODULES := $(foreach f,$(EXTRACT),$(if $(findstring Inst.fst,$(f)),$(f)))
EXTRACT := $(filter-out $(INST_MODULES),$(EXTRACT))

EXTRACT := $(filter-out $(NOEXTRACT),$(EXTRACT))

EXTRACTED_CU := $(patsubst %,$(OUTDIR)/%.cu,$(subst .,_,$(basename $(notdir $(EXTRACT)))))
EXTRACTED_H  := $(patsubst %,$(OUTDIR)/%.h, $(subst .,_,$(basename $(notdir $(EXTRACT)))))

extract-all: $(EXTRACTED_CU) $(EXTRACTED_H)

EXTRACT_MINIMAL := $(EXTRACT)
TENSORCORE_EXTRACT := $(foreach f,$(EXTRACT),$(if $(findstring TensorCore,$(f)),$(f)))
EXTRACT_MINIMAL := $(filter-out $(TENSORCORE_EXTRACT), $(EXTRACT_MINIMAL))

extract-minimal: $(patsubst %,obj/%.cu,$(subst .,_,$(basename $(notdir $(EXTRACT_MINIMAL)))))
extract-minimal: $(patsubst %,obj/%.h, $(subst .,_,$(basename $(notdir $(EXTRACT_MINIMAL)))))

BUILD :=
BUILD_MINIMAL :=

# *Build* every executable in test/, we can do this without a GPU
BUILD += $(patsubst %,obj/%.exe,$(TESTS))
BUILD += obj/Kuiper_Example2.o
BUILD += $(patsubst %.cu,%.torch.o,$(EXTRACTED_CU))
ifeq ($(KUIPER_CFG_TENSORCORES),0)
TENSORCORE_BUILD := $(foreach f,$(BUILD),$(if $(findstring TensorCore,$(f)),$(f)))
BUILD := $(filter-out $(TENSORCORE_BUILD),$(BUILD))
endif

build-all: $(BUILD)

BUILD_MINIMAL := $(BUILD)
# For minimal, filter out everything mentioning tensorcore
TENSORCORE_BUILD := $(foreach f,$(BUILD),$(if $(findstring TensorCore,$(f)),$(f)))
BUILD_MINIMAL := $(filter-out $(TENSORCORE_BUILD),$(BUILD_MINIMAL))

build-minimal: $(BUILD_MINIMAL)

.PHONY: test
test: $(patsubst %,$(OUTDIR)/%.test,$(TESTS))

.PHONY: accept
accept: $(patsubst %,$(OUTDIR)/%.accept,$(TESTS))
