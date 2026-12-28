PROJ_DIR := $(dir $(abspath $(lastword $(MAKEFILE_LIST))))

# Configuration of extension
EXT_NAME=rp
EXT_CONFIG=${PROJ_DIR}extension_config.cmake

# DuckDB 2.0 takes its version from this; without it the build is stamped with the commit hash and
# only loads into a DuckDB built from the same tree.
OVERRIDE_GIT_DESCRIBE ?= v2.0.1

# Include the Makefile from extension-ci-tools
include extension-ci-tools/makefiles/duckdb_extension.Makefile

.PHONY: test_core test_threads crap crap_selftest help

CXX ?= c++
CORE_SOURCES := $(wildcard src/core/*.cpp)
CORE_CXXFLAGS := -std=c++17 -g -O1 -fno-omit-frame-pointer -Wall -Wextra -Werror -Isrc/include

# Standalone tests of src/core under AddressSanitizer + UndefinedBehaviorSanitizer (no DuckDB needed). With clang,
# also unsigned-integer-overflow: unsigned wraps are not undefined behaviour, so UBSan alone would not flag a count
# that wraps. Code that wraps on purpose (hashing) says so with RP_WRAPS_ON_PURPOSE.
WRAP_SANITIZER := $(if $(findstring clang,$(shell $(CXX) --version 2>/dev/null)),\
	-fsanitize=unsigned-integer-overflow -fno-sanitize-recover=unsigned-integer-overflow)
test_core:
	@mkdir -p build
	$(CXX) $(CORE_CXXFLAGS) -fsanitize=address,undefined -fno-sanitize-recover=undefined $(WRAP_SANITIZER) -pthread \
		test/core/test_core.cpp test/core/test_hist.cpp test/core/test_distance.cpp $(CORE_SOURCES) -o build/test_core
	build/test_core

# The core on 8 threads under ThreadSanitizer, compared with a single-threaded pass (no DuckDB needed).
test_threads:
	@mkdir -p build
	$(CXX) $(CORE_CXXFLAGS) -fsanitize=thread -pthread test/core/test_threads.cpp $(CORE_SOURCES) -o build/test_threads
	TSAN_OPTIONS=halt_on_error=1 build/test_threads

# CRAP < 10 for every C++ function in src/: complexity from lizard, line coverage from clang over test_core,
# test_threads and the SQL tests (an instrumented DuckDB in build/crap/duckdb, kept between runs). Exit 2 fails.
crap:
	python3 tools/crap/crap.py

# The scorer's own tests (no lizard, no coverage build).
crap_selftest:
	uvx --quiet pytest -q tools/crap

help:
	@echo "make release | debug  - build DuckDB v2.0.1 and build/{release,debug}/extension/rp/rp.duckdb_extension"
	@echo "make test             - SQL logic tests (test/sql) against the release build"
	@echo "make test_core        - core tests under ASan/UBSan (no DuckDB)"
	@echo "make test_threads     - core on 8 threads under ThreadSanitizer (no DuckDB)"
	@echo "make crap             - CRAP < 10 per C++ function (lizard + llvm-cov over all tests); exit 2 fails"
	@echo "make test_interrupt   - rp_histogram, rp_select, rp_histogram_stream stop on con.interrupt() (uv, Python 3.15)"
	@echo "make test_leaks       - no memory leaks in the extension (LeakSanitizer on Linux, leaks on macOS)"
	@echo "make notebook         - the marimo notebook against this build, exported to build/notebook/index.html"
	@echo "make anomaly          - the anomaly detection notebook against this build, to build/anomaly/index.html"
	@echo "make odds_data        - download the 14 ODDS datasets for the notebook's real-data section"
	@echo "make provenance       - weight provenance: GPT-2's layers in DialoGPT-small and DistilGPT2 (downloads 1.25 GB; manual)"
	@echo "make vectors          - against SparkDensityTree v0.2.0's shared test vectors (labels, root boxes, SEB trees)"
	@echo "make compare_reference - against the SparksInTheDark reference (sbt, Spark, Java 17; manual);"
	@echo "                         RP_REFERENCE=sdt against SparkDensityTree v0.2.0 (the 2026 fixes)"
	@echo "make examples         - the SparkDensityTree-examples notebooks on rp, to build/examples/index.html (manual)"
	@echo "make examples_fullsize - uniform-mde (1e8) and three 1 TB examples at full size, ~1 h 15 min (manual)"
	@echo "make social_preview   - .github/social-preview.png, the repository's preview image, from a real histogram"

# rp_histogram, rp_select and rp_histogram_stream stop on con.interrupt() (Python via uv; CI).
REFERENCE_PYTHON := uv run --quiet --no-project --python 3.15 --with duckdb==2.0.1 python -I
EXTENSION_BINARY := build/release/extension/rp/rp.duckdb_extension
.PHONY: test_interrupt
test_interrupt: release
	$(REFERENCE_PYTHON) test/python/interrupt.py $(EXTENSION_BINARY)

# No memory leaks in the extension: test/leaks/workload.sql in the release CLI under LeakSanitizer (Linux) or
# leaks (macOS), after checking that a deliberate leak is caught.
.PHONY: test_leaks
test_leaks: release
	test/leaks/run.sh build/release/duckdb $(EXTENSION_BINARY)

# rp against the SparksInTheDark reference (Scala/Spark, checked out into build/reference at a pinned commit):
# SEB leaves exactly, coarsening paths (SEB, SPC) to 1e-9. Needs sbt and Java 17 (JAVA_HOME_17). Manual.
.PHONY: compare_reference
compare_reference: release
	$(REFERENCE_PYTHON) tools/reference/compare.py $(EXTENSION_BINARY)

# rp against SparkDensityTree v0.2.0's shared test vectors (NOTES.md, Section 17): rp_cell against L0/label,
# rp_root_box against L0/root-box, the SEB tree against L1/thresholds and L1/merge. Downloads the four files
# (pinned, SHA-256 checked) into build/vectors.
.PHONY: vectors
vectors: release
	scripts/fetch_vectors.sh build/vectors
	$(REFERENCE_PYTHON) tools/vectors/check.py $(EXTENSION_BINARY) build/vectors

# The marimo notebook (notebooks/rp_explained.py): every formula recomputed in Python and asserted against this
# build, exported to static HTML. A failing assertion fails the export. CI runs it; pages.yml publishes it.
NOTEBOOK_HTML ?= build/notebook/index.html
.PHONY: notebook
notebook: release
	RP_EXTENSION=$(PROJ_DIR)$(EXTENSION_BINARY) uvx marimo@0.25.2 export html --sandbox notebooks/rp_explained.py -o $(NOTEBOOK_HTML)

# Anomaly detection with rp against k-means and Isolation Forest, 2 to 50 dimensions and with PCA
# (notebooks/anomaly_detection.py); its assertions check the main results. CI runs it; pages.yml publishes it.
ANOMALY_HTML ?= build/anomaly/index.html
.PHONY: anomaly
anomaly: release
	RP_EXTENSION=$(PROJ_DIR)$(EXTENSION_BINARY) uvx marimo@0.25.2 export html --sandbox notebooks/anomaly_detection.py -o $(ANOMALY_HTML)

# Weight provenance (notebooks/weight_provenance.py): which layers of DialoGPT-small and DistilGPT2 come from which
# GPT-2 layers, by hashes, correlation and rp's dependence. Downloads three models (about 1.25 GB, pinned revisions,
# SHA-256 checked) into notebooks/data/models on first run. Not in the tests; pages.yml publishes it (models cached).
PROVENANCE_HTML ?= build/provenance/index.html
.PHONY: provenance
provenance: release
	RP_EXTENSION=$(PROJ_DIR)$(EXTENSION_BINARY) uvx marimo@0.25.2 export html --sandbox notebooks/weight_provenance.py -o $(PROVENANCE_HTML)

# The 14 ODDS datasets for the notebook's real-data section (pinned, SHA-256 checked; without them it is skipped)
.PHONY: odds_data
odds_data:
	scripts/fetch_odds.sh notebooks/data/odds

# The SparkDensityTree-examples notebooks run on rp, next to their published results
# (notebooks/sparkdensitytree_examples.py). 10^7 points per example; RP_EXAMPLES_N=1000000 is quicker.
EXAMPLES_HTML ?= build/examples/index.html
.PHONY: examples
examples: release
	RP_EXTENSION=$(PROJ_DIR)$(EXTENSION_BINARY) uvx marimo@0.25.2 export html --sandbox notebooks/sparkdensitytree_examples.py -o $(EXAMPLES_HTML)

# Four of the examples at full size: uniform-mde at 10^8 points, Uniform10D-1TB at 8.75e9 + 3.75e9, and
# Uniform2D-1TB and 2D-LineMixtures-1TB at 4.375e10 + 1.875e10, generated in SQL and streamed into rp_histogram
# (a dense array for D <= 26, flat tables merged in parallel up to 63). About 1 h 15 min on 18 threads, up to 27 GB.
# The results go to notebooks/data/sparkdensitytree-examples/fullsize_results.json, which the examples notebook
# shows, or to $RP_FULLSIZE_RESULTS. FULLSIZE_FLAGS=--no-cells builds the training histograms with
# keep_cells := false: the same results, with 11 GB instead of 27.
FULLSIZE_FLAGS ?=
FULLSIZE := uv run --quiet --python 3.15 --with duckdb==2.0.1 --with numpy --with pyarrow python -I \
	notebooks/sparkdensitytree_fullsize.py $(PROJ_DIR)$(EXTENSION_BINARY)
.PHONY: examples_fullsize
examples_fullsize: release
	$(FULLSIZE) umde 1 1e8 $(FULLSIZE_FLAGS)
	$(FULLSIZE) umde 10 1e8 $(FULLSIZE_FLAGS)
	$(FULLSIZE) umde 100 1e8 $(FULLSIZE_FLAGS)
	$(FULLSIZE) umde 1000 1e8 $(FULLSIZE_FLAGS)
	$(FULLSIZE) utb 10 8.75e9 3.75e9 20 $(FULLSIZE_FLAGS)
	$(FULLSIZE) utb 2 4.375e10 1.875e10 20 $(FULLSIZE_FLAGS)
	$(FULLSIZE) cross2d 4.375e10 1.875e10 23 $(FULLSIZE_FLAGS)

# The social preview image (1280 x 640) from a real histogram, for the docs site, the playground and the repository;
# upload it for the last in Settings > General > Social preview (GitHub has no API for it).
.PHONY: social_preview
social_preview: release
	uv run --quiet --no-project --python 3.15 --with duckdb==2.0.1 --with matplotlib python -I \
		tools/social/preview.py $(EXTENSION_BINARY) .github/social-preview.png
	cp .github/social-preview.png website/static/img/social-card.png
