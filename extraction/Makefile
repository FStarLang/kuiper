# The Kuiper extraction plugin: KuiperCustard registers Kuiper's Custard
# rules in top-level effects, and the CUDA extraction (custard.mk) loads it.
#
# --codegen Plugin extracts it as the compiler's own kind of code (F*'s
# doc/ref/custard.md, sections 13.6 and 13.8): C compiled into a .so for a
# Cherry fstar.exe (the default build, and F*'s binary packages), or OCaml
# compiled into a .cmxs for an OCaml one.  fstar.exe compiles it.

FSTAR_EXE ?= ../inst/bin/fstar.exe
FSTAR_LIBDIR := $(shell $(FSTAR_EXE) --locate_lib)

ifeq ($(shell $(FSTAR_EXE) --version | grep -c '^compiler=Cherry'),1)
PLUGIN_SRC     := c
PLUGIN_LIB     := so
PLUGIN_COMPILE := --cc_plugin
else
PLUGIN_SRC     := ml
PLUGIN_LIB     := cmxs
PLUGIN_COMPILE := --ocamlopt_plugin
endif

CACHE_DIR  := _cache
OUTPUT_DIR := out

# KuiperCustard names FStarC.Custard's types, so it is checked with the
# compiler's modules in scope.  --with_fstarc also brings the compiler's
# prelude, whose bundle hashes are not the ones ulib's checked files were
# written against, so ulib's come last and win.
FSTAR_OPTIONS += --with_fstarc
FSTAR_OPTIONS += --include $(FSTAR_LIBDIR)/ulib.checked
FSTAR_OPTIONS += --already_cached Prims,FStar,FStarC
FSTAR_OPTIONS += --lax
FSTAR_OPTIONS += --cache_dir $(CACHE_DIR) --odir $(OUTPUT_DIR)
# 328: spurious warning about let rec.  272: top-level effects, which is how
# the rules are registered.  377: the C names of types in the unit's
# interface are generated; nothing links against this unit.
FSTAR_OPTIONS += --warn_error -328-272-377
FSTAR := $(FSTAR_EXE) $(FSTAR_OPTIONS) $(OTHERFLAGS)

# The unit is named after the file, and a Cherry plugin must be: loading
# X.so runs X_init_globals.
PLUGIN_NAME := KuiperCustard

.DEFAULT_GOAL := build

$(CACHE_DIR)/$(PLUGIN_NAME).fst.checked: $(PLUGIN_NAME).fst $(FSTAR_EXE)
	@mkdir -p $(CACHE_DIR)
	$(FSTAR) -c $< -o $@

$(OUTPUT_DIR)/$(PLUGIN_NAME).$(PLUGIN_SRC): $(CACHE_DIR)/$(PLUGIN_NAME).fst.checked
	@mkdir -p $(OUTPUT_DIR)
	$(FSTAR) --codegen Plugin $(PLUGIN_NAME).fst

$(OUTPUT_DIR)/$(PLUGIN_NAME).$(PLUGIN_LIB): $(OUTPUT_DIR)/$(PLUGIN_NAME).$(PLUGIN_SRC)
	$(FSTAR_EXE) $(PLUGIN_COMPILE) -o $@ $<

extract: $(OUTPUT_DIR)/$(PLUGIN_NAME).$(PLUGIN_SRC)
build: $(OUTPUT_DIR)/$(PLUGIN_NAME).$(PLUGIN_LIB)
clean:
	rm -rf $(CACHE_DIR) $(OUTPUT_DIR)
.PHONY: extract build clean
