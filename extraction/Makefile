# This makefile is not great and will repeat some work by checking ulib modules.

FSTAR_EXE ?= ../inst/bin/fstar.exe
FSTAR_ROOT ?= ../FStar
PULSE_ROOT ?= ../FStar/pulse
# ^ should not be required

TAG := extraction
SRC := .
CACHE_DIR := _cache
OUTPUT_DIR := dune/generated
ROOTS := $(shell find $(SRC) -name '*.fst' -o -name '*.fsti')
FSTAR_OPTIONS += --with_fstarc
FSTAR_OPTIONS += --lax
FSTAR_OPTIONS += --warn_error -328 # spurious warn about let rec
FSTAR_OPTIONS += --warn_error -272 # top-level effects

OTHERFLAGS += --already_cached 'Prims,FStarC'

# Extracted by a single Custard pass into one link unit, against the
# compiler's own (as F*'s pulse/mk/plugin.mk does). ExtractKuiper registers
# its rules in top-level effects, so it is an entry.
#
# A Cherry-built F* (`fstar.exe --version` says compiler=Cherry) loads C
# plugins instead: the unit is extracted to a single .c file and compiled to
# a shared object with --cc_plugin.  --load_cmxs dune/_build/default/kuiper_extr
# then loads kuiper_extr.so, and runs the initializer named after the *file*,
# kuiper_extr_init_globals -- so the unit has to be called kuiper_extr, or the
# plugin loads silently without registering any rule.
FSTAR_IS_CHERRY := $(shell $(FSTAR_EXE) --version 2>/dev/null | grep -q '^compiler=Cherry' && echo 1)
ifeq ($(FSTAR_IS_CHERRY),1)
CUSTARD_UNIT    := kuiper_extr
CUSTARD_CODEGEN := --codegen Plugin
# As in F*'s tests/custard/plugin: ulib's checked files come last, so that
# the prelude found is ulib's and not the compiler's (Error 317).
# NB: deferred (=), FSTAR_LIBDIR is defined by boot.mk.
FSTAR_OPTIONS += --include $(FSTAR_LIBDIR)/ulib.checked
OTHERFLAGS += --already_cached 'Prims,FStar,FStarC'
else
CUSTARD_UNIT    := KuiperExtr
endif
CUSTARD_ROOT    := ExtractKuiper.fst
CUSTARD_ENTRIES := --custard_entry ExtractKuiper
# NB: deferred (=), FSTARC_CUI is defined by boot.mk.
CUSTARD_LINK     = $(FSTARC_CUI)

include $(PULSE_ROOT)/mk/boot.mk

ifeq ($(FSTAR_IS_CHERRY),1)
# A C plugin is one .c file, which --cc_plugin compiles; split output is for
# the OCaml backend's one-module-per-file.
CUSTARD_FLAGS := $(filter-out --custard_split,$(CUSTARD_FLAGS))
endif

.DEFAULT_GOAL := all
all: build

extract: custard

ifeq ($(FSTAR_IS_CHERRY),1)
build: extract
	mkdir -p dune/_build/default
	$(FSTAR_EXE) --cc_plugin -o dune/_build/default/kuiper_extr.so $(OUTPUT_DIR)/kuiper_extr.c
else
build: extract
	$(FSTAR_EXE) --ocamlenv dune build --root=dune
	dune install --root=dune
endif
