cmake_minimum_required(VERSION 3.5)

# Set extension name here
set(TARGET_NAME rp)

set(EXTENSION_NAME ${TARGET_NAME}_extension)
set(LOADABLE_EXTENSION_NAME ${TARGET_NAME}_loadable_extension)

project(${TARGET_NAME})

set(CMAKE_CXX_STANDARD
    "17"
    CACHE STRING "C++ standard to enforce")
set(CMAKE_CXX_STANDARD_REQUIRED ON)

include_directories(src/include)

# Explicit source list, grouped by layer (NOTES.md, Section 10).
set(EXTENSION_SOURCES
    # core: no DuckDB headers
    src/core/rp_label.cpp
    src/core/rp_tree.cpp
    src/core/rp_format.cpp
    src/core/rp_coarsen.cpp
    src/core/rp_mde.cpp
    src/core/rp_mde_exact.cpp
    src/core/rp_axisrule.cpp
    src/core/rp_distance.cpp
    src/core/rp_rootbox.cpp
    # bindings on the stable C API (duckdb.h)
    src/functions/rp_cell.cpp
    src/functions/rp_struct.cpp
    src/functions/rp_blob.cpp
    src/functions/rp_settings.cpp
    src/functions/rp_density.cpp
    src/functions/rp_leaves.cpp
    src/functions/rp_root_box.cpp
    # C++ API: entry point
    src/cpp/rp_extension.cpp
    src/cpp/rp_histogram.cpp
    src/cpp/rp_density_scan.cpp
    src/cpp/rp_l1.cpp
    src/cpp/rp_macros.cpp
    src/cpp/rp_select.cpp
    src/cpp/rp_stream.cpp)

build_static_extension(${TARGET_NAME} ${EXTENSION_SOURCES})
build_loadable_extension(${TARGET_NAME} " " ${EXTENSION_SOURCES})

foreach(_target ${EXTENSION_NAME} ${LOADABLE_EXTENSION_NAME})
  # duckdb.h would declare the C API dllimport on Windows; this extension links
  # DuckDB statically.
  target_compile_definitions(${_target} PRIVATE "DUCKDB_C_API=")
  if(RP_COVERAGE)
    target_compile_options(${_target} PRIVATE -fprofile-instr-generate
                                              -fcoverage-mapping -O0 -g)
  endif()
endforeach()

install(
  TARGETS ${EXTENSION_NAME}
  EXPORT "${DUCKDB_EXPORT_SET}"
  LIBRARY DESTINATION "${INSTALL_LIB_DIR}"
  ARCHIVE DESTINATION "${INSTALL_LIB_DIR}")
