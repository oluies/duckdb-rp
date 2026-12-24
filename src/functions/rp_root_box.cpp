// rp_root_box(mins DOUBLE[], maxs DOUBLE[] [, kind VARCHAR]) -> STRUCT(lo DOUBLE[], hi DOUBLE[], unit_depth INTEGER),
// on DuckDB's stable C API: the root box of a sample's hull (rp::RootBoxOfHull; NOTES.md, Section 18). kind is 'R'
// (the default: SparkDensityTree v0.2.0's Dfn-RootBoxR) or 'centred', either case. NULL mins, maxs or kind gives
// NULL; a NULL bound, a length mismatch, an unknown kind or a hull rp::RootBoxOfHull refuses is an error.
#include "duckdb.h"
#include "rp_core.hpp"
#include "rp_functions.h"

#include <cctype>
#include <string>
#include <vector>

namespace {

enum Field : idx_t { LO, HI, UNIT_DEPTH };

//! One flat LIST(DOUBLE) argument.
struct DoubleLists {
	const duckdb_list_entry *entries;
	uint64_t *validity, *child_validity;
	const double *child;

	explicit DoubleLists(duckdb_vector v)
	    : entries(static_cast<duckdb_list_entry *>(duckdb_vector_get_data(v))), validity(duckdb_vector_get_validity(v)),
	      child_validity(duckdb_vector_get_validity(duckdb_list_vector_get_child(v))),
	      child(static_cast<double *>(duckdb_vector_get_data(duckdb_list_vector_get_child(v)))) {
	}
	bool Valid(idx_t row) const {
		return duckdb_validity_row_is_valid(validity, row);
	}
	//! The row's list; throws rp::Error on a NULL element.
	std::vector<double> Get(idx_t row, const char *name) const {
		const duckdb_list_entry e = entries[row];
		for (idx_t i = 0; i < e.length; i++) {
			if (!duckdb_validity_row_is_valid(child_validity, e.offset + i)) {
				throw rp::Error(std::string("rp_root_box: ") + name + " must not contain NULL");
			}
		}
		return std::vector<double>(child + e.offset, child + e.offset + e.length);
	}
};

rp::RootKind KindOf(duckdb_string_t s) {
	const std::string given(duckdb_string_t_data(&s), duckdb_string_t_length(s));
	std::string k = given;
	for (auto &c : k) {
		c = char(std::tolower(static_cast<unsigned char>(c)));
	}
	if (k == "r") {
		return rp::RootKind::R;
	}
	if (k == "centred") {
		return rp::RootKind::Centred;
	}
	throw rp::Error("rp_root_box: kind must be 'R' or 'centred', got '" + given + "'");
}

//! Appends `values` as the list at `row` of a LIST(DOUBLE) vector.
void WriteDoubles(duckdb_vector list, idx_t row, const std::vector<double> &values) {
	const idx_t offset = duckdb_list_vector_get_size(list);
	duckdb_list_vector_reserve(list, offset + values.size());
	duckdb_list_vector_set_size(list, offset + values.size());
	static_cast<duckdb_list_entry *>(duckdb_vector_get_data(list))[row] = duckdb_list_entry {offset, values.size()};
	double *out = static_cast<double *>(duckdb_vector_get_data(duckdb_list_vector_get_child(list)));
	for (idx_t i = 0; i < values.size(); i++) {
		out[offset + i] = values[i];
	}
}

void WriteBox(duckdb_vector out, idx_t row, const rp::RootBox &box) {
	WriteDoubles(duckdb_struct_vector_get_child(out, LO), row, box.lo);
	WriteDoubles(duckdb_struct_vector_get_child(out, HI), row, box.hi);
	static_cast<int32_t *>(duckdb_vector_get_data(duckdb_struct_vector_get_child(out, UNIT_DEPTH)))[row] =
	    box.unit_depth;
}

void WriteNull(duckdb_vector out, idx_t row) {
	WriteBox(out, row, rp::RootBox {});
	duckdb_vector_ensure_validity_writable(out);
	duckdb_validity_set_row_invalid(duckdb_vector_get_validity(out), row);
}

//! One row: NULL, or the box. Throws rp::Error.
void BoxRow(const DoubleLists &mins, const DoubleLists &maxs, duckdb_vector kinds, idx_t row, duckdb_vector out) {
	uint64_t *kind_validity = kinds ? duckdb_vector_get_validity(kinds) : nullptr;
	if (!mins.Valid(row) || !maxs.Valid(row) || (kinds && !duckdb_validity_row_is_valid(kind_validity, row))) {
		WriteNull(out, row);
		return;
	}
	const std::vector<double> lo = mins.Get(row, "mins"), hi = maxs.Get(row, "maxs");
	if (lo.size() != hi.size()) {
		throw rp::Error("rp_root_box: mins and maxs must have the same length (got " + std::to_string(lo.size()) +
		                ", " + std::to_string(hi.size()) + ")");
	}
	const rp::RootKind kind =
	    kinds ? KindOf(static_cast<duckdb_string_t *>(duckdb_vector_get_data(kinds))[row]) : rp::RootKind::R;
	WriteBox(out, row, rp::RootBoxOfHull(lo.data(), hi.data(), int(lo.size()), kind));
}

void RootBoxFunction(duckdb_function_info info, duckdb_data_chunk input, duckdb_vector output) {
	const DoubleLists mins(duckdb_data_chunk_get_vector(input, 0)), maxs(duckdb_data_chunk_get_vector(input, 1));
	duckdb_vector kinds =
	    duckdb_data_chunk_get_column_count(input) > 2 ? duckdb_data_chunk_get_vector(input, 2) : nullptr;
	const idx_t n = duckdb_data_chunk_get_size(input);
	try {
		for (idx_t row = 0; row < n; row++) {
			BoxRow(mins, maxs, kinds, row, output);
		}
	} catch (const rp::Error &e) {
		duckdb_scalar_function_set_error(info, e.what());
	}
}

duckdb_logical_type DoubleList() {
	duckdb_logical_type dbl = duckdb_create_logical_type(DUCKDB_TYPE_DOUBLE);
	duckdb_logical_type list = duckdb_create_list_type(dbl);
	duckdb_destroy_logical_type(&dbl);
	return list;
}

duckdb_logical_type BoxType() {
	duckdb_logical_type types[3] = {DoubleList(), DoubleList(), duckdb_create_logical_type(DUCKDB_TYPE_INTEGER)};
	const char *names[3] = {"lo", "hi", "unit_depth"};
	duckdb_logical_type s = duckdb_create_struct_type(types, names, 3);
	for (auto &t : types) {
		duckdb_destroy_logical_type(&t);
	}
	return s;
}

//! rp_root_box with two DOUBLE[] parameters and, with `with_kind`, a VARCHAR.
duckdb_scalar_function Overload(bool with_kind) {
	duckdb_scalar_function f = duckdb_create_scalar_function();
	duckdb_scalar_function_set_name(f, "rp_root_box");
	for (int i = 0; i < 2; i++) {
		duckdb_logical_type list = DoubleList();
		duckdb_scalar_function_add_parameter(f, list);
		duckdb_destroy_logical_type(&list);
	}
	if (with_kind) {
		duckdb_logical_type varchar = duckdb_create_logical_type(DUCKDB_TYPE_VARCHAR);
		duckdb_scalar_function_add_parameter(f, varchar);
		duckdb_destroy_logical_type(&varchar);
	}
	duckdb_logical_type ret = BoxType();
	duckdb_scalar_function_set_return_type(f, ret);
	duckdb_destroy_logical_type(&ret);
	duckdb_scalar_function_set_function(f, RootBoxFunction);
	return f;
}

} // namespace

bool rp_register_root_box(duckdb_connection con) {
	duckdb_scalar_function_set set = duckdb_create_scalar_function_set("rp_root_box");
	bool ok = true;
	for (bool with_kind : {false, true}) {
		duckdb_scalar_function f = Overload(with_kind);
		ok = ok && duckdb_add_scalar_function_to_set(set, f) == DuckDBSuccess;
		duckdb_destroy_scalar_function(&f);
	}
	ok = ok && duckdb_register_scalar_function_set(con, set) == DuckDBSuccess;
	duckdb_destroy_scalar_function_set(&set);
	return ok;
}
