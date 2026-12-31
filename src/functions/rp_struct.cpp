// The histogram STRUCT, written and read through DuckDB's C API (rp_struct.hpp).
#include "rp_struct.hpp"

#include <string>
#include <vector>

namespace {

enum Field : idx_t { DIM, MAX_DEPTH, LO, HI, PRIORITY, THRESHOLD, N, N_SKIPPED, CELLS, LEAVES, RULE, FIELD_COUNT };
enum CellField : idx_t { CELL_LABEL, CELL_COUNT };
enum LeafField : idx_t { LEAF_LABEL, LEAF_DEPTH, LEAF_COUNT, LEAF_VOLUME, LEAF_DENSITY };
enum RuleField : idx_t { RULE_LABEL, RULE_AXIS };

duckdb_logical_type Type(duckdb_type t) {
	return duckdb_create_logical_type(t);
}

//! A STRUCT of the given member types, taking ownership of them.
duckdb_logical_type Struct(std::vector<duckdb_logical_type> types, std::vector<const char *> names) {
	duckdb_logical_type s = duckdb_create_struct_type(types.data(), names.data(), types.size());
	for (auto &t : types) {
		duckdb_destroy_logical_type(&t);
	}
	return s;
}

//! LIST of `child`, taking ownership of it.
duckdb_logical_type List(duckdb_logical_type child) {
	duckdb_logical_type l = duckdb_create_list_type(child);
	duckdb_destroy_logical_type(&child);
	return l;
}

duckdb_vector Child(duckdb_vector v, idx_t i) {
	return duckdb_struct_vector_get_child(v, i);
}

template <class T>
T *Data(duckdb_vector v) {
	return static_cast<T *>(duckdb_vector_get_data(v));
}

//! Row j of a validity mask (NULL: all valid), read inline: the C API's accessors cost a call per element, which
//! dominated reading and comparing lists of millions of cells.
bool Valid(const uint64_t *mask, idx_t j) {
	return !mask || ((mask[j / 64] >> (j % 64)) & 1u) != 0;
}

//! The (label, count) columns of a list of structs, fetched once for a loop over its entries.
struct PairColumns {
	const uint64_t *valid_s, *valid_l, *valid_c;
	const duckdb_uhugeint *labels;
	const int64_t *counts;

	PairColumns(duckdb_vector s, idx_t count_field) {
		duckdb_vector l = duckdb_struct_vector_get_child(s, 0), c = duckdb_struct_vector_get_child(s, count_field);
		valid_s = duckdb_vector_get_validity(s);
		valid_l = duckdb_vector_get_validity(l);
		valid_c = duckdb_vector_get_validity(c);
		labels = static_cast<const duckdb_uhugeint *>(duckdb_vector_get_data(l));
		counts = static_cast<const int64_t *>(duckdb_vector_get_data(c));
	}
	//! Entry j is not NULL, nor its label or count.
	bool Present(idx_t j) const {
		return Valid(valid_s, j) && Valid(valid_l, j) && Valid(valid_c, j);
	}
	template <class ENTRY>
	bool Equals(idx_t j, const ENTRY &e) const {
		return Present(j) && labels[j].lower == e.label.lo && labels[j].upper == e.label.hi &&
		       counts[j] == int64_t(e.count);
	}
};

//! The (label, axis) columns of a rule list, fetched once for a loop over its entries.
struct RuleColumns {
	const uint64_t *valid_s, *valid_l, *valid_a;
	const duckdb_uhugeint *labels;
	const uint8_t *axes;

	explicit RuleColumns(duckdb_vector s) {
		duckdb_vector l = duckdb_struct_vector_get_child(s, RULE_LABEL),
		              a = duckdb_struct_vector_get_child(s, RULE_AXIS);
		valid_s = duckdb_vector_get_validity(s);
		valid_l = duckdb_vector_get_validity(l);
		valid_a = duckdb_vector_get_validity(a);
		labels = static_cast<const duckdb_uhugeint *>(duckdb_vector_get_data(l));
		axes = static_cast<const uint8_t *>(duckdb_vector_get_data(a));
	}
	bool Present(idx_t j) const {
		return Valid(valid_s, j) && Valid(valid_l, j) && Valid(valid_a, j);
	}
	std::pair<rp::Label, int> Entry(idx_t j) const {
		return {rp::Label {labels[j].upper, labels[j].lower}, int(axes[j])};
	}
};

//! Appends a list of `len` elements at `row`; returns the child offset of its first element.
idx_t AppendList(duckdb_vector list, idx_t row, idx_t len) {
	const idx_t offset = duckdb_list_vector_get_size(list);
	duckdb_list_vector_reserve(list, offset + len);
	duckdb_list_vector_set_size(list, offset + len);
	Data<duckdb_list_entry>(list)[row] = duckdb_list_entry {offset, len};
	return offset;
}

void SetRowNull(duckdb_vector v, idx_t row) {
	duckdb_vector_ensure_validity_writable(v);
	duckdb_validity_set_row_invalid(duckdb_vector_get_validity(v), row);
}

void WriteDoubles(duckdb_vector list, idx_t row, const std::vector<double> &values) {
	const idx_t offset = AppendList(list, row, values.size());
	double *out = Data<double>(duckdb_list_vector_get_child(list));
	for (idx_t i = 0; i < values.size(); i++) {
		out[offset + i] = values[i];
	}
}

void WriteLabel(duckdb_vector v, idx_t i, const rp::Label &l) {
	Data<duckdb_uhugeint>(v)[i] = duckdb_uhugeint {l.lo, l.hi};
}

void WriteCells(duckdb_vector list, idx_t row, const std::vector<rp::Cell> &cells) {
	const idx_t offset = AppendList(list, row, cells.size());
	duckdb_vector s = duckdb_list_vector_get_child(list);
	for (idx_t i = 0; i < cells.size(); i++) {
		WriteLabel(Child(s, CELL_LABEL), offset + i, cells[i].label);
		Data<int64_t>(Child(s, CELL_COUNT))[offset + i] = int64_t(cells[i].count);
	}
}

void WriteLeaves(duckdb_vector list, idx_t row, const rp::Histogram &h) {
	const idx_t offset = AppendList(list, row, h.leaves.size());
	duckdb_vector s = duckdb_list_vector_get_child(list);
	for (idx_t i = 0; i < h.leaves.size(); i++) {
		const auto &leaf = h.leaves[i];
		WriteLabel(Child(s, LEAF_LABEL), offset + i, leaf.label);
		Data<int32_t>(Child(s, LEAF_DEPTH))[offset + i] = leaf.Depth();
		Data<int64_t>(Child(s, LEAF_COUNT))[offset + i] = int64_t(leaf.count);
		Data<double>(Child(s, LEAF_VOLUME))[offset + i] = h.Volume(leaf);
		Data<double>(Child(s, LEAF_DENSITY))[offset + i] = h.Density(leaf);
	}
}

//! The axis rule; NULL when empty (no rule: rho_0's axis everywhere), so it reads like a STRUCT stored before rules.
void WriteRule(duckdb_vector list, idx_t row, const rp::Histogram &h) {
	const idx_t offset = AppendList(list, row, h.rule.size());
	duckdb_vector s = duckdb_list_vector_get_child(list);
	for (idx_t i = 0; i < h.rule.size(); i++) {
		WriteLabel(Child(s, RULE_LABEL), offset + i, h.rule[i].first);
		Data<uint8_t>(Child(s, RULE_AXIS))[offset + i] = uint8_t(h.rule[i].second);
	}
	if (h.rule.empty()) {
		SetRowNull(list, row);
	}
}

//! The axis rule of a row: NULL or empty is no rule. Throws on a NULL entry, label or axis.
std::vector<std::pair<rp::Label, int>> ReadRule(duckdb_vector list, idx_t row) {
	std::vector<std::pair<rp::Label, int>> out;
	if (rp_row_is_null(list, row)) {
		return out;
	}
	const auto e = Data<duckdb_list_entry>(list)[row];
	const RuleColumns cols(duckdb_list_vector_get_child(list));
	out.reserve(e.length);
	for (idx_t i = 0; i < e.length; i++) {
		if (!cols.Present(e.offset + i)) {
			throw rp::Error("rp: histogram field rule has a NULL entry");
		}
		out.push_back(cols.Entry(e.offset + i));
	}
	return out;
}

//! A LIST(DOUBLE) field of a row; throws on NULLs.
std::vector<double> ReadDoubles(duckdb_vector list, idx_t row, const char *name) {
	if (rp_row_is_null(list, row)) {
		throw rp::Error(std::string("rp: histogram field ") + name + " is NULL");
	}
	const auto e = Data<duckdb_list_entry>(list)[row];
	duckdb_vector child = duckdb_list_vector_get_child(list);
	std::vector<double> out(e.length);
	for (idx_t i = 0; i < e.length; i++) {
		if (rp_row_is_null(child, e.offset + i)) {
			throw rp::Error(std::string("rp: histogram field ") + name + " contains NULL");
		}
		out[i] = Data<double>(child)[e.offset + i];
	}
	return out;
}

//! The (label, count) pairs of a list of structs whose first two fields are label and `count_field`.
template <class ENTRY>
std::vector<ENTRY> ReadPairs(duckdb_vector list, idx_t row, idx_t count_field, const char *name) {
	if (rp_row_is_null(list, row)) {
		throw rp::Error(std::string("rp: histogram field ") + name + " is NULL");
	}
	const auto e = Data<duckdb_list_entry>(list)[row];
	const PairColumns cols(duckdb_list_vector_get_child(list), count_field);
	std::vector<ENTRY> out(e.length);
	for (idx_t i = 0; i < e.length; i++) {
		const idx_t j = e.offset + i;
		if (!cols.Present(j) || cols.counts[j] <= 0) {
			throw rp::Error(std::string("rp: histogram field ") + name + " has a NULL or non-positive entry");
		}
		out[i].label = rp::Label {cols.labels[j].upper, cols.labels[j].lower};
		out[i].count = uint64_t(cols.counts[j]);
	}
	return out;
}

template <class T>
T ReadScalar(duckdb_vector v, idx_t row, const char *name) {
	if (rp_row_is_null(v, row)) {
		throw rp::Error(std::string("rp: histogram field ") + name + " is NULL");
	}
	return Data<T>(v)[row];
}

std::string ReadString(duckdb_vector v, idx_t row, const char *name) {
	if (rp_row_is_null(v, row)) {
		throw rp::Error(std::string("rp: histogram field ") + name + " is NULL");
	}
	duckdb_string_t *s = &Data<duckdb_string_t>(v)[row];
	return std::string(duckdb_string_t_data(s), duckdb_string_t_length(*s));
}

rp::Paving ReadPaving(duckdb_vector in, idx_t row) {
	const int32_t dim = ReadScalar<int32_t>(Child(in, DIM), row, "dim");
	const int32_t depth = ReadScalar<int32_t>(Child(in, MAX_DEPTH), row, "max_depth");
	const auto lo = ReadDoubles(Child(in, LO), row, "lo");
	const auto hi = ReadDoubles(Child(in, HI), row, "hi");
	if (dim < 1 || size_t(dim) != lo.size() || size_t(dim) != hi.size()) {
		throw rp::Error("rp: histogram dim does not match the lengths of lo and hi");
	}
	return rp::Paving::Make(lo.data(), hi.data(), dim, depth);
}

int64_t ReadCount(duckdb_vector in, idx_t row, Field f, const char *name) {
	const int64_t v = ReadScalar<int64_t>(Child(in, f), row, name);
	if (v < 0) {
		throw rp::Error(std::string("rp: histogram field ") + name + " is negative");
	}
	return v;
}

} // namespace

bool rp_row_is_null(duckdb_vector v, idx_t row) {
	return !duckdb_validity_row_is_valid(duckdb_vector_get_validity(v), row);
}

duckdb_logical_type rp_leaf_list_type() {
	return List(Struct({Type(DUCKDB_TYPE_UHUGEINT), Type(DUCKDB_TYPE_INTEGER), Type(DUCKDB_TYPE_BIGINT),
	                    Type(DUCKDB_TYPE_DOUBLE), Type(DUCKDB_TYPE_DOUBLE)},
	                   {"label", "depth", "count", "volume", "density"}));
}

void rp_write_leaf_list(duckdb_vector list, idx_t row, const rp::Histogram &h) {
	WriteLeaves(list, row, h);
}

duckdb_logical_type rp_rule_list_type() {
	return List(Struct({Type(DUCKDB_TYPE_UHUGEINT), Type(DUCKDB_TYPE_UTINYINT)}, {"label", "axis"}));
}

duckdb_logical_type rp_histogram_type() {
	auto cell = Struct({Type(DUCKDB_TYPE_UHUGEINT), Type(DUCKDB_TYPE_BIGINT)}, {"label", "count"});
	return Struct(
	    {Type(DUCKDB_TYPE_INTEGER), Type(DUCKDB_TYPE_INTEGER), List(Type(DUCKDB_TYPE_DOUBLE)),
	     List(Type(DUCKDB_TYPE_DOUBLE)), Type(DUCKDB_TYPE_VARCHAR), Type(DUCKDB_TYPE_DOUBLE), Type(DUCKDB_TYPE_BIGINT),
	     Type(DUCKDB_TYPE_BIGINT), List(cell), rp_leaf_list_type(), rp_rule_list_type()},
	    {"dim", "max_depth", "lo", "hi", "priority", "threshold", "n", "n_skipped", "cells", "leaves", "rule"});
}

void rp_write_histogram(duckdb_vector out, idx_t row, const rp::Histogram &h) {
	Data<int32_t>(Child(out, DIM))[row] = h.paving.d;
	Data<int32_t>(Child(out, MAX_DEPTH))[row] = h.paving.depth;
	WriteDoubles(Child(out, LO), row, h.paving.lo);
	WriteDoubles(Child(out, HI), row, h.paving.hi);
	duckdb_vector_assign_string_element(Child(out, PRIORITY), row, rp::PriorityName(h.params.priority));
	Data<double>(Child(out, THRESHOLD))[row] = h.params.threshold;
	Data<int64_t>(Child(out, N))[row] = int64_t(h.n);
	Data<int64_t>(Child(out, N_SKIPPED))[row] = int64_t(h.skipped);
	WriteCells(Child(out, CELLS), row, h.cells);
	if (!h.has_cells) { // NULL, not an empty list: that means no point in the box
		SetRowNull(Child(out, CELLS), row);
	}
	WriteLeaves(Child(out, LEAVES), row, h);
	WriteRule(Child(out, RULE), row, h);
}

void rp_write_histogram_null(duckdb_vector out, idx_t row) {
	for (idx_t f : {LO, HI, CELLS, LEAVES, RULE}) {
		AppendList(Child(out, f), row, 0); // empty entries keep the later rows' list offsets in order
	}
	// every field NULL too, as DuckDB's own NULL STRUCTs have: h.field reads the child alone, and rp_density's
	// macro sees a NULL h only as all fields NULL
	for (idx_t f = 0; f < FIELD_COUNT; f++) {
		SetRowNull(Child(out, f), row);
	}
	SetRowNull(out, row);
}

namespace {

//! Every field but the cells.
rp::Histogram ReadTree(duckdb_vector in, idx_t row) {
	rp::Histogram h;
	h.paving = ReadPaving(in, row);
	h.params.priority = rp::ParsePriority(ReadString(Child(in, PRIORITY), row, "priority"));
	h.params.threshold = ReadScalar<double>(Child(in, THRESHOLD), row, "threshold");
	h.n = uint64_t(ReadCount(in, row, N, "n"));
	h.skipped = uint64_t(ReadCount(in, row, N_SKIPPED, "n_skipped"));
	h.leaves = ReadPairs<rp::Leaf>(Child(in, LEAVES), row, LEAF_COUNT, "leaves");
	h.rule = ReadRule(Child(in, RULE), row);
	return h;
}

} // namespace

rp::Histogram rp_read_histogram(duckdb_vector in, idx_t row) {
	rp::Histogram h = ReadTree(in, row);
	if (rp_row_is_null(Child(in, CELLS), row)) { // made with keep_cells := false
		h.DropCells();
		rp::ValidateTree(h);
		return h;
	}
	h.cells = ReadPairs<rp::Cell>(Child(in, CELLS), row, CELL_COUNT, "cells");
	rp::Validate(h);
	return h;
}

rp::Histogram rp_read_histogram_tree(duckdb_vector in, idx_t row) {
	rp::Histogram h = ReadTree(in, row);
	rp::ValidateTree(h);
	return h;
}

namespace {

bool DoublesEqual(duckdb_vector list, idx_t row, const std::vector<double> &values) {
	if (rp_row_is_null(list, row)) {
		return false;
	}
	const auto e = Data<duckdb_list_entry>(list)[row];
	duckdb_vector child = duckdb_list_vector_get_child(list);
	if (e.length != values.size()) {
		return false;
	}
	const uint64_t *valid = duckdb_vector_get_validity(child);
	const double *data = Data<double>(child);
	for (idx_t i = 0; i < e.length; i++) {
		if (!Valid(valid, e.offset + i) || data[e.offset + i] != values[i]) {
			return false;
		}
	}
	return true;
}

template <class ENTRY>
bool PairsEqual(duckdb_vector list, idx_t row, idx_t count_field, const std::vector<ENTRY> &entries) {
	if (rp_row_is_null(list, row)) {
		return false;
	}
	const auto e = Data<duckdb_list_entry>(list)[row];
	if (e.length != entries.size()) {
		return false;
	}
	const PairColumns cols(duckdb_list_vector_get_child(list), count_field);
	for (idx_t i = 0; i < e.length; i++) {
		if (!cols.Equals(e.offset + i, entries[i])) {
			return false;
		}
	}
	return true;
}

//! NULL or empty matches no rule; NULL entries match nothing.
bool RuleEqual(duckdb_vector list, idx_t row, const std::vector<std::pair<rp::Label, int>> &rule) {
	if (rp_row_is_null(list, row)) {
		return rule.empty();
	}
	const auto e = Data<duckdb_list_entry>(list)[row];
	if (e.length != rule.size()) {
		return false;
	}
	const RuleColumns cols(duckdb_list_vector_get_child(list));
	for (idx_t i = 0; i < e.length; i++) {
		if (!cols.Present(e.offset + i) || cols.Entry(e.offset + i) != rule[i]) {
			return false;
		}
	}
	return true;
}

template <class T>
bool ScalarEqual(duckdb_vector v, idx_t row, T expected) {
	return !rp_row_is_null(v, row) && Data<T>(v)[row] == expected;
}

bool HeaderEqual(duckdb_vector in, idx_t row, const rp::Histogram &h) {
	duckdb_vector prio = Child(in, PRIORITY);
	if (rp_row_is_null(prio, row)) {
		return false;
	}
	duckdb_string_t *s = &Data<duckdb_string_t>(prio)[row];
	const std::string name(duckdb_string_t_data(s), duckdb_string_t_length(*s));
	return ScalarEqual<int32_t>(Child(in, DIM), row, h.paving.d) &&
	       ScalarEqual<int32_t>(Child(in, MAX_DEPTH), row, h.paving.depth) &&
	       name == rp::PriorityName(h.params.priority) &&
	       ScalarEqual<double>(Child(in, THRESHOLD), row, h.params.threshold) &&
	       ScalarEqual<int64_t>(Child(in, N), row, int64_t(h.n)) &&
	       ScalarEqual<int64_t>(Child(in, N_SKIPPED), row, int64_t(h.skipped));
}

} // namespace

bool rp_histogram_row_same_tree(duckdb_vector in, idx_t row, const rp::Histogram &h) {
	return !rp_row_is_null(in, row) && HeaderEqual(in, row, h) && DoublesEqual(Child(in, LO), row, h.paving.lo) &&
	       DoublesEqual(Child(in, HI), row, h.paving.hi) && PairsEqual(Child(in, LEAVES), row, LEAF_COUNT, h.leaves) &&
	       RuleEqual(Child(in, RULE), row, h.rule);
}

bool rp_histogram_header_equals(duckdb_vector in, idx_t row, const rp::Histogram &h) {
	return !rp_row_is_null(in, row) && HeaderEqual(in, row, h);
}
