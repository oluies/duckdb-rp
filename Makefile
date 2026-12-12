PROJ_DIR := $(dir $(abspath $(lastword $(MAKEFILE_LIST))))

# Configuration of extension
EXT_NAME=rp
EXT_CONFIG=${PROJ_DIR}extension_config.cmake

# DuckDB 2.0 takes its version from this; without it the build is stamped with the commit hash and
# only loads into a DuckDB built from the same tree.
OVERRIDE_GIT_DESCRIBE ?= v2.0.1

# Include the Makefile from extension-ci-tools
include extension-ci-tools/makefiles/duckdb_extension.Makefile