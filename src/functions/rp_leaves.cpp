// rp_leaf_list(h) -> LIST(STRUCT(label, depth, count, volume, density)), on DuckDB's stable C API: the leaves of a
// validated histogram, left to right, with depth, volume and density recomputed (never trusted from the input).
// NULL in, NULL out. The table function rp_leaves(h) is a table macro over it (src/cpp/rp_macros.cpp).
#include "duckdb.h"
#include "rp_functions.h"
#include "rp_struct.hpp"

namespace {

void LeafListRow(duckdb_vector in, duckdb_vector out, idx_t row) {
	if (rp_row_is_null(in, row)) {
		duckdb_list_vector_reserve(out, duckdb_list_vector_get_size(out));
		static_cast<duckdb_list_entry *>(duckdb_vector_get_data(out))[row] =
		    duckdb_list_entry {duckdb_list_vector_get_size(out), 0};
		duckdb_vector_ensure_validity_writable(out);
		duckdb_validity_set_row_invalid(duckdb_vector_get_validity(out), row);
		return;
	}
	rp_write_leaf_list(out, row, rp_read_histogram(in, row));
}

void LeafList(duckdb_function_info info, duckdb_data_chunk input, duckdb_vector output) {
	duckdb_vector in = duckdb_data_chunk_get_vector(input, 0);
	try {
		for (idx_t row = 0; row < duckdb_data_chunk_get_size(input); row++) {
			LeafListRow(in, output, row);
		}
	} catch (const rp::Error &e) {
		duckdb_scalar_function_set_error(info, e.what());
	}
}

} // namespace

bool rp_register_leaves(duckdb_connection con) {
	duckdb_scalar_function f = duckdb_create_scalar_function();
	duckdb_scalar_function_set_name(f, "rp_leaf_list");
	duckdb_logical_type h = rp_histogram_type();
	duckdb_logical_type ret = rp_leaf_list_type();
	duckdb_scalar_function_add_parameter(f, h);
	duckdb_scalar_function_set_return_type(f, ret);
	duckdb_scalar_function_set_function(f, LeafList);
	const bool ok = duckdb_register_scalar_function(con, f) == DuckDBSuccess;
	duckdb_destroy_logical_type(&h);
	duckdb_destroy_logical_type(&ret);
	duckdb_destroy_scalar_function(&f);
	return ok;
}
