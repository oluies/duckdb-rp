// rp_to_blob(h) -> BLOB, rp_from_blob(b) -> histogram STRUCT and rp_merge_states(a BLOB, b BLOB) -> BLOB, on
// DuckDB's stable C API: fixed-type scalars over the shared STRUCT codec (rp_struct.hpp) and the core's binary
// format (FORMAT.md). NULL in, NULL out; rp_merge_states treats a NULL side as an empty histogram.
#include "duckdb.h"
#include "rp_functions.h"
#include "rp_struct.hpp"

#include <string>

namespace {

void SetNull(duckdb_vector out, idx_t row) {
	duckdb_vector_ensure_validity_writable(out);
	duckdb_validity_set_row_invalid(duckdb_vector_get_validity(out), row);
}

void ToBlobRow(duckdb_vector in, duckdb_vector out, idx_t row) {
	if (rp_row_is_null(in, row)) {
		SetNull(out, row);
		return;
	}
	const std::string blob = rp::Serialize(rp_read_histogram(in, row));
	duckdb_vector_assign_string_element_len(out, row, blob.data(), blob.size());
}

void ToBlob(duckdb_function_info info, duckdb_data_chunk input, duckdb_vector output) {
	duckdb_vector in = duckdb_data_chunk_get_vector(input, 0);
	try {
		for (idx_t row = 0; row < duckdb_data_chunk_get_size(input); row++) {
			ToBlobRow(in, output, row);
		}
	} catch (const rp::Error &e) {
		duckdb_scalar_function_set_error(info, e.what());
	}
}

void FromBlobRow(duckdb_vector in, duckdb_vector out, idx_t row) {
	if (rp_row_is_null(in, row)) {
		rp_write_histogram_null(out, row);
		return;
	}
	duckdb_string_t *s = &static_cast<duckdb_string_t *>(duckdb_vector_get_data(in))[row];
	const auto *bytes = reinterpret_cast<const uint8_t *>(duckdb_string_t_data(s));
	rp_write_histogram(out, row, rp::Deserialize(bytes, duckdb_string_t_length(*s)));
}

void FromBlob(duckdb_function_info info, duckdb_data_chunk input, duckdb_vector output) {
	duckdb_vector in = duckdb_data_chunk_get_vector(input, 0);
	try {
		for (idx_t row = 0; row < duckdb_data_chunk_get_size(input); row++) {
			FromBlobRow(in, output, row);
		}
	} catch (const rp::Error &e) {
		duckdb_scalar_function_set_error(info, e.what());
	}
}

rp::Histogram ReadBlob(duckdb_vector in, idx_t row) {
	duckdb_string_t *s = &static_cast<duckdb_string_t *>(duckdb_vector_get_data(in))[row];
	return rp::Deserialize(reinterpret_cast<const uint8_t *>(duckdb_string_t_data(s)), duckdb_string_t_length(*s));
}

void WriteBlob(duckdb_vector out, idx_t row, const rp::Histogram &h) {
	const std::string blob = rp::Serialize(h);
	duckdb_vector_assign_string_element_len(out, row, blob.data(), blob.size());
}

void MergeRow(duckdb_vector a, duckdb_vector b, duckdb_vector out, idx_t row) {
	const bool null_a = rp_row_is_null(a, row), null_b = rp_row_is_null(b, row);
	if (null_a && null_b) {
		SetNull(out, row);
	} else if (null_a || null_b) {
		// merging with nothing: the other side's threshold tree, rebuilt as a real merge would (selection dropped)
		const rp::Histogram h = ReadBlob(null_a ? b : a, row);
		WriteBlob(out, row, rp::MakeHistogram(h.paving, h.params, h.cells, h.skipped));
	} else {
		WriteBlob(out, row, rp::MergeHistograms(ReadBlob(a, row), ReadBlob(b, row)));
	}
}

void Merge(duckdb_function_info info, duckdb_data_chunk input, duckdb_vector output) {
	duckdb_vector a = duckdb_data_chunk_get_vector(input, 0), b = duckdb_data_chunk_get_vector(input, 1);
	try {
		for (idx_t row = 0; row < duckdb_data_chunk_get_size(input); row++) {
			MergeRow(a, b, output, row);
		}
	} catch (const rp::Error &e) {
		duckdb_scalar_function_set_error(info, e.what());
	}
}

bool Register(duckdb_connection con, const char *name, duckdb_logical_type arg, duckdb_logical_type ret,
              duckdb_scalar_function_t fn) {
	duckdb_scalar_function f = duckdb_create_scalar_function();
	duckdb_scalar_function_set_name(f, name);
	duckdb_scalar_function_add_parameter(f, arg);
	duckdb_scalar_function_set_return_type(f, ret);
	duckdb_scalar_function_set_function(f, fn);
	const bool ok = duckdb_register_scalar_function(con, f) == DuckDBSuccess;
	duckdb_destroy_scalar_function(&f);
	duckdb_destroy_logical_type(&arg);
	duckdb_destroy_logical_type(&ret);
	return ok;
}

bool RegisterMerge(duckdb_connection con) {
	duckdb_scalar_function f = duckdb_create_scalar_function();
	duckdb_scalar_function_set_name(f, "rp_merge_states");
	duckdb_logical_type blob = duckdb_create_logical_type(DUCKDB_TYPE_BLOB);
	duckdb_scalar_function_add_parameter(f, blob);
	duckdb_scalar_function_add_parameter(f, blob);
	duckdb_scalar_function_set_return_type(f, blob);
	duckdb_scalar_function_set_special_handling(f); // NULL sides reach MergeRow
	duckdb_scalar_function_set_function(f, Merge);
	const bool ok = duckdb_register_scalar_function(con, f) == DuckDBSuccess;
	duckdb_destroy_logical_type(&blob);
	duckdb_destroy_scalar_function(&f);
	return ok;
}

} // namespace

bool rp_register_blob(duckdb_connection con) {
	return Register(con, "rp_to_blob", rp_histogram_type(), duckdb_create_logical_type(DUCKDB_TYPE_BLOB), ToBlob) &&
	       Register(con, "rp_from_blob", duckdb_create_logical_type(DUCKDB_TYPE_BLOB), rp_histogram_type(), FromBlob) &&
	       RegisterMerge(con);
}
