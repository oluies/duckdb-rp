// rp_density_tree(h, x DOUBLE[]) -> DOUBLE, on DuckDB's stable C API. rp_density(h, x) is a macro over it
// (src/cpp/rp_macros.cpp) that passes h field by field with its cells NULL, so the cells never cross the join.
// The density of the histogram's leaf holding x, 0 in empty regions and outside the root box; NULL for a NULL h or
// x, a NULL or NaN coordinate. Through the macro a NULL h arrives as a STRUCT whose fields are all NULL, so that is
// read as NULL too (as is a non-NULL STRUCT of all-NULL fields).
// A dimension mismatch is an error.
//
// The density depends on the root box, n and the leaves only, so rp_density reads and validates only those
// (rp_read_histogram_tree, rp::ValidateTree), never the depth-D cells, which can number in the millions. A
// histogram whose cells are malformed but whose tree is valid gets its densities here; rp_leaves, rp_select and
// rp_to_blob, which read the cells, reject it.
//
// h is usually one histogram for all rows (a constant, or a scalar subquery joined in). Each thread keeps the
// histogram it read last (scalar function init state) and, per chunk, only compares the row's header, root box
// and leaves with it (rp_histogram_row_same_tree); it reads and validates again only when the tree changes.
// There is no bind-time fold: the C API's bind copies the argument expression, which fails for a scalar
// subquery ("Cannot copy BoundSubqueryExpression").
#include "duckdb.h"
#include "rp_functions.h"
#include "rp_struct.hpp"

#include <algorithm>
#include <memory>
#include <string>
#include <vector>

namespace {

//! The last histogram this thread parsed, its leaf index and scratch space.
struct LocalState {
	std::unique_ptr<rp::Histogram> h;
	std::unique_ptr<rp::LeafIndex> index;
	std::vector<double> work;
	//! The list entries (lo, hi, leaves, rule) of the row it was last matched on, within the current chunk.
	duckdb_list_entry entries[4] {};
	bool matched_in_chunk = false;

	void NewChunk() {
		matched_in_chunk = false;
	}
	//! The histogram at `row`, parsed only when it differs from the cached one.
	const rp::Histogram &Get(duckdb_vector hv, idx_t row) {
		static const idx_t kLists[4] = {2, 3, 9, 10}; // lo, hi, leaves, rule
		duckdb_list_entry now[4];
		bool same = matched_in_chunk;
		for (idx_t f = 0; f < 4; f++) {
			now[f] = Entry(hv, kLists[f], row);
			same = same && Same(now[f], entries[f]);
		}
		// the same list data as the previous row, and the same header: the same histogram (a flattened constant)
		if (!(same && rp_histogram_header_equals(hv, row, *h)) && (!h || !rp_histogram_row_same_tree(hv, row, *h))) {
			// parse into locals first: if this row is malformed and throws, the cache keeps the previous histogram
			// and its index together (TRY() re-runs the state row by row after an error)
			std::unique_ptr<rp::Histogram> parsed(new rp::Histogram(rp_read_histogram_tree(hv, row)));
			std::unique_ptr<rp::LeafIndex> parsed_index(new rp::LeafIndex(*parsed));
			index = std::move(parsed_index);
			h = std::move(parsed);
		}
		std::copy(now, now + 4, entries);
		matched_in_chunk = true;
		return *h;
	}
	//! A NULL list reads as {UINT64_MAX, 0}: its entry need not be stable, and it differs from any present list.
	static duckdb_list_entry Entry(duckdb_vector hv, idx_t field, idx_t row) {
		duckdb_vector child = duckdb_struct_vector_get_child(hv, field);
		if (rp_row_is_null(child, row)) {
			return duckdb_list_entry {UINT64_MAX, 0};
		}
		return static_cast<duckdb_list_entry *>(duckdb_vector_get_data(child))[row];
	}
	static bool Same(duckdb_list_entry a, duckdb_list_entry b) {
		return a.offset == b.offset && a.length == b.length;
	}
};

void Init(duckdb_init_info info) {
	duckdb_scalar_function_init_set_state(info, new LocalState(), [](void *p) { delete static_cast<LocalState *>(p); });
}

//! The histogram STRUCT's eleven fields; cells is the ninth (rp_struct.hpp)
constexpr idx_t kFields = 11, kCells = 8;

struct Args {
	duckdb_vector h, x;
	duckdb_list_entry *x_entries;
	double *x_child;
	uint64_t *x_child_validity;

	explicit Args(duckdb_data_chunk input)
	    : h(duckdb_data_chunk_get_vector(input, 0)), x(duckdb_data_chunk_get_vector(input, 1)),
	      x_entries(static_cast<duckdb_list_entry *>(duckdb_vector_get_data(x))),
	      x_child(static_cast<double *>(duckdb_vector_get_data(duckdb_list_vector_get_child(x)))),
	      x_child_validity(duckdb_vector_get_validity(duckdb_list_vector_get_child(x))) {
	}
	//! A NULL h, as itself or as the macro's STRUCT of its fields, all NULL (cells, always NULL there, aside).
	bool HistogramNull(idx_t row) const {
		if (rp_row_is_null(h, row)) {
			return true;
		}
		for (idx_t f = 0; f < kFields; f++) {
			if (f != kCells && !rp_row_is_null(duckdb_struct_vector_get_child(h, f), row)) {
				return false;
			}
		}
		return true;
	}
	bool AnyNull(idx_t row) const {
		if (HistogramNull(row) || rp_row_is_null(x, row)) {
			return true;
		}
		const auto e = x_entries[row];
		for (idx_t i = 0; i < e.length; i++) {
			if (!duckdb_validity_row_is_valid(x_child_validity, e.offset + i)) {
				return true;
			}
		}
		return false;
	}
};

void SetNull(duckdb_vector out, idx_t row) {
	duckdb_vector_ensure_validity_writable(out);
	duckdb_validity_set_row_invalid(duckdb_vector_get_validity(out), row);
}

void DensityRow(const Args &args, LocalState &state, idx_t row, duckdb_vector out) {
	if (args.AnyNull(row)) {
		SetNull(out, row);
		return;
	}
	const rp::Histogram &h = state.Get(args.h, row);
	const auto e = args.x_entries[row];
	if (e.length != size_t(h.paving.d)) {
		throw rp::Error("rp_density: x has " + std::to_string(e.length) + " coordinates, the histogram " +
		                std::to_string(h.paving.d));
	}
	state.work.resize(2 * e.length);
	double d;
	if (!rp::DensityAt(h, *state.index, args.x_child + e.offset, state.work.data(), &d)) {
		SetNull(out, row);
		return;
	}
	static_cast<double *>(duckdb_vector_get_data(out))[row] = d;
}

void Density(duckdb_function_info info, duckdb_data_chunk input, duckdb_vector output) {
	auto &state = *static_cast<LocalState *>(duckdb_scalar_function_get_state(info));
	state.NewChunk();
	Args args(input);
	try {
		for (idx_t row = 0; row < duckdb_data_chunk_get_size(input); row++) {
			DensityRow(args, state, row, output);
		}
	} catch (const rp::Error &e) {
		duckdb_scalar_function_set_error(info, e.what());
	}
}

} // namespace

bool rp_register_density(duckdb_connection con) {
	duckdb_scalar_function f = duckdb_create_scalar_function();
	duckdb_scalar_function_set_name(f, "rp_density_tree");
	duckdb_logical_type h = rp_histogram_type();
	duckdb_logical_type dbl = duckdb_create_logical_type(DUCKDB_TYPE_DOUBLE);
	duckdb_logical_type list = duckdb_create_list_type(dbl);
	duckdb_scalar_function_add_parameter(f, h);
	duckdb_scalar_function_add_parameter(f, list);
	duckdb_scalar_function_set_return_type(f, dbl);
	duckdb_scalar_function_set_init(f, Init);
	duckdb_scalar_function_set_function(f, Density);
	const bool ok = duckdb_register_scalar_function(con, f) == DuckDBSuccess;
	duckdb_destroy_logical_type(&h);
	duckdb_destroy_logical_type(&list);
	duckdb_destroy_logical_type(&dbl);
	duckdb_destroy_scalar_function(&f);
	return ok;
}
