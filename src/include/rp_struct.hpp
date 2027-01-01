// The histogram STRUCT on DuckDB's C API (src/functions/rp_struct.cpp), shared by the aggregate's finalize
// (src/cpp) and the scalars that take or return a histogram (src/functions). No DuckDB C++ headers.
//
// STRUCT(dim INTEGER, max_depth INTEGER, lo DOUBLE[], hi DOUBLE[], priority VARCHAR, threshold DOUBLE,
//        n BIGINT, n_skipped BIGINT, cells STRUCT(label UHUGEINT, count BIGINT)[],
//        leaves STRUCT(label UHUGEINT, depth INTEGER, count BIGINT, volume DOUBLE, density DOUBLE)[])
//
// `dim`/`max_depth` stand for the API's d/D: DuckDB STRUCT field names are case-insensitive.
#pragma once

#include "duckdb.h"
#include "rp_hist.hpp"

//! A new logical type for the histogram STRUCT; the caller destroys it.
duckdb_logical_type rp_histogram_type();

//! Writes `h` at `row` of a histogram STRUCT vector. Rows must be written in increasing order (lists append).
void rp_write_histogram(duckdb_vector out, idx_t row, const rp::Histogram &h);

//! Writes NULL at `row` (with empty lists, so later rows' list offsets stay consistent).
void rp_write_histogram_null(duckdb_vector out, idx_t row);

//! Reads and validates the histogram at `row` of a flat histogram STRUCT vector (the row must be valid).
//! Derived fields (leaf depth, volume, density) are recomputed, not trusted. Throws rp::Error. With cells NULL
//! (keep_cells := false) only the tree is validated, and has_cells is false.
rp::Histogram rp_read_histogram(duckdb_vector in, idx_t row);

//! Whether `row` of the vector is NULL.
bool rp_row_is_null(duckdb_vector v, idx_t row);

//! Reads the histogram at `row` without its cells (left empty) and validates only its tree (rp::ValidateTree):
//! for functions that read no cells (rp_density), so a histogram of millions of cells costs only its leaves.
rp::Histogram rp_read_histogram_tree(duckdb_vector in, idx_t row);

//! Whether `row` of a flat histogram STRUCT vector holds h's tree: the same header, root box, leaves and rule (cells
//! are not compared; derived fields are ignored). A sequential read without allocation, to reuse a histogram read with
//! rp_read_histogram_tree across chunks. False on any NULL.
bool rp_histogram_row_same_tree(duckdb_vector in, idx_t row, const rp::Histogram &h);

//! LIST(STRUCT(label UHUGEINT, depth INTEGER, count BIGINT, volume DOUBLE, density DOUBLE)); caller destroys it.
duckdb_logical_type rp_leaf_list_type();

//! LIST(STRUCT(label UHUGEINT, axis UTINYINT)), the histogram's axis rule; caller destroys it.
duckdb_logical_type rp_rule_list_type();

//! Writes h's leaves (with derived depth, volume, density) as the list at `row` of a leaf list vector.
void rp_write_leaf_list(duckdb_vector list, idx_t row, const rp::Histogram &h);

//! Whether the header fields (dim, max_depth, priority, threshold, n, n_skipped) at `row` equal h's: a cheap check.
bool rp_histogram_header_equals(duckdb_vector in, idx_t row, const rp::Histogram &h);
