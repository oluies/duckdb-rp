// rp_cell(x DOUBLE[], lo DOUBLE[], hi DOUBLE[], D INTEGER) -> UHUGEINT, on DuckDB's stable C API (duckdb.h):
// a plain scalar with positional parameters needs nothing the C API lacks (NOTES.md, Section 10).
// NULL x, lo, hi or D, a NULL element of x, or a point outside the closed root box gives NULL.
// A dimension mismatch, NULL elements in lo/hi, a bad box or D outside 0..127 is an error.
#include "duckdb.h"
#include "rp_core.hpp"
#include "rp_functions.h"

#include <string>
#include <vector>

namespace {

//! One LIST(DOUBLE) argument, flat (the C API flattens scalar inputs).
struct ListArg {
	duckdb_list_entry *entries;
	uint64_t *validity;
	double *child;
	uint64_t *child_validity;

	explicit ListArg(duckdb_vector v)
	    : entries(static_cast<duckdb_list_entry *>(duckdb_vector_get_data(v))), validity(duckdb_vector_get_validity(v)),
	      child(static_cast<double *>(duckdb_vector_get_data(duckdb_list_vector_get_child(v)))),
	      child_validity(duckdb_vector_get_validity(duckdb_list_vector_get_child(v))) {
	}
	bool RowValid(idx_t row) const {
		return duckdb_validity_row_is_valid(validity, row);
	}
	//! True when no element of the row's list is NULL.
	bool ElementsValid(idx_t row) const {
		const auto &e = entries[row];
		for (idx_t i = 0; i < e.length; i++) {
			if (!duckdb_validity_row_is_valid(child_validity, e.offset + i)) {
				return false;
			}
		}
		return true;
	}
	const double *Row(idx_t row) const {
		return child + entries[row].offset;
	}
	idx_t Length(idx_t row) const {
		return entries[row].length;
	}
};

//! The paving of the previous row, rebuilt only when lo, hi or D change.
struct PavingCache {
	bool valid = false;
	rp::Paving paving;
	std::vector<double> work;

	const rp::Paving &Get(const double *lo, const double *hi, idx_t d, int32_t depth) {
		if (!Matches(lo, hi, d, depth)) {
			paving = rp::Paving::Make(lo, hi, static_cast<int>(d), depth, false); // labels need no volume
			work.assign(2 * d, 0.0);
			valid = true;
		}
		return paving;
	}
	bool Matches(const double *lo, const double *hi, idx_t d, int32_t depth) const {
		if (!valid || paving.depth != depth || paving.d != static_cast<int>(d)) {
			return false;
		}
		for (idx_t i = 0; i < d; i++) {
			if (paving.lo[i] != lo[i] || paving.hi[i] != hi[i]) {
				return false;
			}
		}
		return true;
	}
};

struct CellArgs {
	ListArg x, lo, hi;
	int32_t *depth;
	uint64_t *depth_validity;

	explicit CellArgs(duckdb_data_chunk input)
	    : x(duckdb_data_chunk_get_vector(input, 0)), lo(duckdb_data_chunk_get_vector(input, 1)),
	      hi(duckdb_data_chunk_get_vector(input, 2)),
	      depth(static_cast<int32_t *>(duckdb_vector_get_data(duckdb_data_chunk_get_vector(input, 3)))),
	      depth_validity(duckdb_vector_get_validity(duckdb_data_chunk_get_vector(input, 3))) {
	}
	bool AnyNull(idx_t row) const {
		return !x.RowValid(row) || !lo.RowValid(row) || !hi.RowValid(row) ||
		       !duckdb_validity_row_is_valid(depth_validity, row) || !x.ElementsValid(row);
	}
	//! Throws rp::Error on a dimension mismatch or NULL box elements.
	void CheckShape(idx_t row) const {
		if (x.Length(row) != lo.Length(row) || x.Length(row) != hi.Length(row)) {
			throw rp::Error("rp_cell: x, lo and hi must have the same length (got " + std::to_string(x.Length(row)) +
			                ", " + std::to_string(lo.Length(row)) + ", " + std::to_string(hi.Length(row)) + ")");
		}
		if (!lo.ElementsValid(row) || !hi.ElementsValid(row)) {
			throw rp::Error("rp_cell: lo and hi must not contain NULL");
		}
	}
};

void SetNull(duckdb_vector out, idx_t row) {
	duckdb_vector_ensure_validity_writable(out);
	duckdb_validity_set_row_invalid(duckdb_vector_get_validity(out), row);
}

//! The label of one row, or NULL. Throws rp::Error.
void CellRow(const CellArgs &args, PavingCache &cache, idx_t row, duckdb_vector out) {
	if (args.AnyNull(row)) {
		SetNull(out, row);
		return;
	}
	args.CheckShape(row);
	const auto &paving = cache.Get(args.lo.Row(row), args.hi.Row(row), args.x.Length(row), args.depth[row]);
	rp::Label lab;
	if (!rp::CellOf(paving, args.x.Row(row), cache.work.data(), &lab)) {
		SetNull(out, row);
		return;
	}
	auto data = static_cast<duckdb_uhugeint *>(duckdb_vector_get_data(out));
	data[row].lower = lab.lo;
	data[row].upper = lab.hi;
}

void RpCellFunction(duckdb_function_info info, duckdb_data_chunk input, duckdb_vector output) {
	CellArgs args(input);
	PavingCache cache;
	const idx_t n = duckdb_data_chunk_get_size(input);
	try {
		for (idx_t row = 0; row < n; row++) {
			CellRow(args, cache, row, output);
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

void AddParameter(duckdb_scalar_function f, duckdb_logical_type type) {
	duckdb_scalar_function_add_parameter(f, type);
	duckdb_destroy_logical_type(&type);
}

} // namespace

bool rp_register_cell(duckdb_connection con) {
	duckdb_scalar_function f = duckdb_create_scalar_function();
	duckdb_scalar_function_set_name(f, "rp_cell");
	AddParameter(f, DoubleList());
	AddParameter(f, DoubleList());
	AddParameter(f, DoubleList());
	AddParameter(f, duckdb_create_logical_type(DUCKDB_TYPE_INTEGER));
	duckdb_logical_type ret = duckdb_create_logical_type(DUCKDB_TYPE_UHUGEINT);
	duckdb_scalar_function_set_return_type(f, ret);
	duckdb_destroy_logical_type(&ret);
	duckdb_scalar_function_set_function(f, RpCellFunction);
	bool ok = duckdb_register_scalar_function(con, f) == DuckDBSuccess;
	duckdb_destroy_scalar_function(&f);
	return ok;
}
