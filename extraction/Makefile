# The Kuiper extraction plugin: KuiperCustard registers Kuiper's Custard
# rules in top-level effects, and the CUDA extraction (custard.mk) loads it.
#
# --codegen Plugin extracts it as the compiler's own kind of code (F*'s
# doc/ref/custard.md, sections 13.6 and 13.8): C compiled into a .so for a
# Cherry fstar.exe (the default build), or OCaml compiled into a .cmxs for an
# OCaml one.  FStar/mk/plugin.mk says which, and fstar.exe compiles it.

FSTAR_EXE ?= ../inst/bin/fstar.exe
FSTAR_ROOT ?= ../FStar
PULSE_ROOT ?= ../FStar/pulse
# ^ should not be required

TAG := extraction
SRC := .
CACHE_DIR := _cache
OUTPUT_DIR := out
ROOTS := $(shell find $(SRC) -name '*.fst' -o -name '*.fsti')
# KuiperCustard names FStarC.Custard's types, so it is checked with the
# compiler's modules in scope.  --with_fstarc also brings the compiler's
# prelude, whose bundle hashes are not the ones ulib's checked files were
# written against, so ulib's come last and win.
FSTAR_OPTIONS += --with_fstarc
FSTAR_OPTIONS += --include $(FSTAR_LIBDIR)/ulib.checked
FSTAR_OPTIONS += --lax
FSTAR_OPTIONS += --warn_error -328 # spurious warn about let rec
FSTAR_OPTIONS += --warn_error -272 # top-level effects

OTHERFLAGS += --already_cached 'Prims,FStarC'

include $(PULSE_ROOT)/mk/boot.mk
include $(FSTAR_ROOT)/mk/plugin.mk

.DEFAULT_GOAL := all
all: build

# 377: the C names of types in the unit's interface are generated; nothing
# links against this unit, so they need not be stable.
#
# The unit is named after the file, and a Cherry plugin must be: loading
# X.so runs X_init_globals.
PLUGIN_NAME := KuiperCustard

$(OUTPUT_DIR)/$(PLUGIN_NAME).$(PLUGIN_SRC): $(PLUGIN_NAME).fst $(ALL_CHECKED_FILES)
	$(call msg, "EXTRACT PLUGIN", $(PLUGIN_NAME))
	$(FSTAR) --codegen Plugin --warn_error -377 $<

$(OUTPUT_DIR)/$(PLUGIN_NAME).$(PLUGIN_LIB): $(OUTPUT_DIR)/$(PLUGIN_NAME).$(PLUGIN_SRC)
	$(call msg, "COMPILE PLUGIN", $(notdir $<))
	$(FSTAR_EXE) $(PLUGIN_COMPILE) -o $@ $<

extract: $(OUTPUT_DIR)/$(PLUGIN_NAME).$(PLUGIN_SRC)
build: $(OUTPUT_DIR)/$(PLUGIN_NAME).$(PLUGIN_LIB)
.PHONY: extract build
