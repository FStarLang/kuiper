default: all
include .common.mk

all: verify-all
all: extract-all
all: check-no-admits

minimal: verify-minimal
minimal: extract-minimal
minimal: build-minimal

.PHONY: .force
.force:

.configure.output: ./configure $(shell which nvcc 2>/dev/null)
	./configure $@

include .configure.output

ifeq (1, $(KUIPER_HAVE_NVCC))
all: build-all
endif

# I HATE MAKE!
.SUFFIXES:
# .SECONDARY:
# ^ Don't ask me why, but SECONDARY makes this makefile very slow on
# no-ops. NOTINTERMEDIATE has a similar effect.
.NOTINTERMEDIATE:
.DELETE_ON_ERROR:
MAKEFLAGS += --no-builtin-rules

# FSTAR_EXE, set in the environment or on the command line, selects an F*
# installation to use as it is: Kuiper's makefiles then neither download nor
# build F* (inst/ is left alone).  Otherwise F* is the one in inst/, managed
# below.
ifeq ($(origin FSTAR_EXE),undefined)
FSTAR_EXE := $(CURDIR)/inst/bin/fstar.exe
else
CUSTOM_FSTAR := 1
override FSTAR_EXE := $(shell command -v '$(FSTAR_EXE)')
ifeq ($(FSTAR_EXE),)
$(error FSTAR_EXE: fstar.exe not found)
endif
override FSTAR_EXE := $(abspath $(FSTAR_EXE))
endif

export FSTAR_EXE

# The C compiler fstar.exe builds the extraction plugin with.  Left to itself
# it runs the one recorded where it was built, e.g. clang-21 for a nightly,
# which is rarely installed here (FStarLang/FStar#5051).
ifeq ($(origin FSTAR_CC),undefined)
ifneq ($(shell command -v clang),)
export FSTAR_CC := clang
endif
endif

# Hack to print a newline in the $(error ...)
define newline


endef

# In a binary package (see scripts/mk-package.sh) the toolchain (inst/), the
# Kuiper checked files (obj/), and the extraction plugin all ship prebuilt, and
# there is no F* source tree. The `.packaged` marker file disables
# the rules below that would otherwise try to (re)build them from source. The
# accompanying touch files ship in the package and are already up to date, so
# these no-op recipes never actually run unless a source becomes newer.
PACKAGED := $(wildcard .packaged)

# The F* commit Kuiper is pinned to.  F* is not a submodule: the default build
# downloads that commit's nightly binary package, and the targets that need
# F*'s source (FSTAR_FROM_SOURCE=1, lint-fstar, depgraph) clone it into FStar/
# on demand.  An existing FStar/ is used as it is, whatever its commit, so that
# it can carry an F* change being tested.
FSTAR_PIN := $(shell tr -d '[:space:]' < fstar-commit 2>/dev/null)
FSTAR_REPO ?= https://github.com/FStarLang/FStar

FStar/Makefile:
	$(call msg,"CLONE","FStar $(FSTAR_PIN)")
	$(Q)rm -rf FStar.tmp
	$(Q)git clone -q --filter=blob:none --no-checkout $(FSTAR_REPO) FStar.tmp
	$(Q)git -C FStar.tmp checkout -q --detach $(FSTAR_PIN)
	$(Q)mv FStar.tmp FStar

ifneq ($(CUSTOM_FSTAR),)

.fstar.src.touch .fstar.touch:
	@touch $@

else ifeq ($(PACKAGED),)

# By default F* is not built: inst/ gets F*'s nightly binary package for the
# commit pinned in fstar-commit (scripts/get-fstar-nightly.sh), and is
# replaced when the pin moves.  FSTAR_FROM_SOURCE=1 builds the F* source tree
# in FStar/ instead, which needs OCaml, and is what a pin without a nightly
# (an F* change being tested, say) needs.
ifeq ($(FSTAR_FROM_SOURCE),)

.fstar.src.touch: .force
	[ -f $@ ] || touch $@
	$(FSTAR_EXE) --version 2>/dev/null | grep -q "^commit=$(FSTAR_PIN)" || touch $@

.fstar.touch: .fstar.src.touch
	@echo FSTAR
	./scripts/get-fstar-nightly.sh
	@touch $@

else

.fstar.src.touch: FStar/Makefile .force
	[ -f $@ ] || touch $@
	find FStar/ -type f -newer $@ -exec touch $@ \; -quit

# F*'s `make install` does not install the Cherry compiler (the default) and
# fails on a clean tree (FStarLang/FStar#5049); __do-install-stage3, which F*'s
# packages use, does.  Kuiper needs no karamel, the only other thing it adds.
.fstar.touch: .fstar.src.touch
	@echo FSTAR
	git -C FStar submodule init
	git -C FStar submodule update
	$(MAKE) -C FStar ADMIT=1
	$(MAKE) -C FStar ADMIT=1 PREFIX=$(CURDIR)/inst __do-install-stage3
	@touch .fstar.src.touch # building will change files
	@touch $@

endif

else

# Package mode: the toolchain and plugin are prebuilt and their touch files ship
# with the package. Provide trivial recipes so that if make ever considers these
# targets it simply refreshes the marker instead of rebuilding from source.
.fstar.src.touch .fstar.touch:
	@touch $@

endif

# Which F* is in use, so that the plugin is rebuilt when switching between F*s
# (FSTAR_EXE, the nightly, a source build), even when no touch file moves.
.fstar.id: .fstar.touch .force
	@id="$(FSTAR_EXE) $$($(FSTAR_EXE) --version | tr '\n' ' ')"; \
	[ "$$id" = "$$(cat $@ 2>/dev/null)" ] || echo "$$id" > $@

.PHONY: prepare
prepare: .fstar.touch .plugin.touch $(CLANG_FORMAT)

AUTOGEN_SCRIPTS := $(shell find src -name '*.fst.sh')
AUTOGEND := $(patsubst %.fst.sh,%.fst,$(AUTOGEN_SCRIPTS))

%.fst: %.fst.sh
	@$(call msg,"GEN",$@)
	./$< > $@

ROOTS := $(shell find src/ -name '*.fst' -o -name '*.fsti')
ROOTS += $(AUTOGEND)

FILTER_OUT = $(foreach v,$(2),$(if $(findstring $(1),$(v)),,$(v)))

CACHEDIR := obj
OUTDIR   := obj

ifneq ($(D),)
FSTAR_DEBUG := --debug $D
endif
ifneq ($(ADMIT),)
OTHERFLAGS += --admit_smt_queries true
endif
OTHERFLAGS += $O

FSTAR_FLAGS += --include $(CURDIR)/$(CACHEDIR)
# ^ The --cache_dir is included by default, but this is here for
# when the script is being run out-of-tree, like from a package.
FSTAR_FLAGS += --cache_dir $(CACHEDIR)
FSTAR_FLAGS += --odir $(OUTDIR)
FSTAR_FLAGS += --warn_error -274 # shadowing when opening, bogus
FSTAR_FLAGS += --warn_error -291 # inspect_ln warnings, benign
FSTAR_FLAGS += --warn_error -249-321
FSTAR_FLAGS += --warn_error @242@250 # 242, 250: abort if could not extract something
Z3_VERSION ?= $(shell cat .z3-version)
FSTAR_FLAGS += --z3version $(Z3_VERSION)
FSTAR_FLAGS += --ext kuiper
FSTAR_FLAGS += --ext __unrefine
FSTAR_FLAGS += --ext no_krml_private
# FSTAR_FLAGS += --ext core_phase2
FSTAR_FLAGS += --ext pulse:extra_simplify
FSTAR_FLAGS += --warn_error -288 # using has_type (we only use it in SMT patterns)
FSTAR_FLAGS += --warn_error -271 # arithmetic (+,-,*,/) in SMT patterns, benign & unavoidable in foundational lemmas
# FSTAR_FLAGS += --ext krml_inline_all
# FSTAR_FLAGS += --error_contexts true
FSTAR_FLAGS += --ext context_pruning_no_ambients
FSTAR_FLAGS += --ext freshen
FSTAR_FLAGS += $(OTHERFLAGS)
FSTAR_FLAGS += $(FSTAR_DEBUG)

# abspath is important so the fstar.sh script can be run from anywhere
FSTAR = $(RAMON) $(FSTAR_EXE)						\
	$(SIL)								\
	--include $(abspath src)					\
	$(FSTAR_FLAGS)

# This sandwich is needed so all is the first rule (and not
# something in the include), and verify-all can refer to ALL_CHECKED_FILES,
# which is empty before including .depend. Sigh.
ifneq ($(MAKECMDGOALS),clean)
ifneq ($(MAKECMDGOALS),echo-fstar)
ifneq ($(MAKECMDGOALS),.fstar.touch)
include .depend
endif
endif
endif
# verify-all: $(ALL_CHECKED_FILES)
	# ^ This is a bit excessive since it will traverse interfaces and
	# add them too. Instead, I'm using this expression below to turn the
	# $(ROOTS) into .checked. I don't like this since it involves choosing
	# the directory too and that is the job of --dep.

MY_CHECKED_FILES := $(foreach f, $(ROOTS), obj/$(notdir $(f)).checked)
verify-all: $(MY_CHECKED_FILES)

TENSORCORE_CHECKED_FILES := $(foreach f,$(MY_CHECKED_FILES),$(if $(findstring TensorCore,$(f)),$(f)))
MINIMAL_CHECKED_FILES := $(filter-out $(TENSORCORE_CHECKED_FILES),$(MY_CHECKED_FILES))
verify-minimal: $(MINIMAL_CHECKED_FILES)

$(CACHEDIR)/%.checked: | .fstar.touch
	@$(call msg,"CHECK")
	$(Q)$(FSTAR) --already_cached '*' -c $< -o $@
	@touch -c $@

# Without its extension: .so for a Cherry fstar.exe, .cmxs for an OCaml one.
PLUGIN=extraction/out/KuiperCustard

ifeq ($(PACKAGED),)
.plugin.touch: .fstar.id $(shell find extraction -type f)
	+$(MAKE) -C extraction build FSTAR_EXE=$(FSTAR_EXE)
	touch $@
else
# Package mode: the plugin ships prebuilt; its touch file is already up to date.
.plugin.touch:
	@touch $@
endif

.PHONY: echo-fstar
echo-fstar:
	@echo $(FSTAR)

.depend: $(ROOTS) .fstar.touch
	$(call msg,"DEPEND",$@)
	$(Q)$(FSTAR) --codegen C --already_cached 'FStar,LowStar,Prims,Pulse,PulseCore' --dep full $(ROOTS) -o $@

depgraph: depend.pdf
depend.pdf: .depend FStar/Makefile .force
	$(call msg, "DEPEND GRAPH", $(SRC))
	$(FSTAR) --dep graph --codegen C --already_cached 'FStar,LowStar,Prims,Pulse,PulseCore' $(ROOTS) $(DEPFLAGS) -o .depend.graph
	./FStar/.scripts/simpl_graph.py .depend.graph > .depend.simpl
	# Tweak ratio
	$(sed) -i 's/^digraph{/& ratio=1;/' .depend.simpl
	dot -Tpdf -o $@ .depend.simpl
	echo "Wrote $@"

# Postprocess via sed and generate the actual target
# Do NOT use a wildcard without an extension or this can match
# objects files and whatnot.
$(OUTDIR)/%.cu: $(OUTDIR)/pre/%.cu .clang-format $(CLANG_FORMAT)
	$(call msg,"FORMAT")
	$(Q)$(CLANG_FORMAT) $(CLANG_FORMAT_FLAGS) --assume-filename=$@ < $< > $@
$(OUTDIR)/%.h: $(OUTDIR)/pre/%.h .clang-format $(CLANG_FORMAT)
	$(call msg,"FORMAT")
	$(Q)$(CLANG_FORMAT) $(CLANG_FORMAT_FLAGS) --assume-filename=$@ < $< > $@

include nvcc.mk
include custard.mk
