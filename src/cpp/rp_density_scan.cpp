// rp_density_scan(input TABLE, h, x := 'x') -> the input's columns and `density` (NOTES.md, Section 19).
//
// rp_density(h, x) gets h through a cross product that re-reads it for every chunk of rows. Here h is a table
// function parameter, evaluated before bind: a query string returning h (run on an internal connection and read
// from its result, the cells left in storage), or h itself (a constant or getvariable('h'); not a scalar subquery:
// DuckDB allows one subquery per table function, and the input is it). It is read and indexed once; the rows stream
// through an in-out table function, which the C API has no counterpart for. Densities are rp_density's.
#include "duckdb.h"
#include "duckdb.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/vector/list_vector.hpp"
#include "duckdb/common/vector_operations/vector_operations.hpp"
#include "duckdb/common/vector/struct_vector.hpp"
#include "duckdb/function/function_set.hpp"
#include "duckdb/function/table_function.hpp"
#include "duckdb/main/connection.hpp"
#include "duckdb/main/extension/extension_loader.hpp"
#include "rp_extension.hpp"
#include "rp_hist.hpp"
#include "rp_query.hpp"
#include "rp_struct.hpp"

#include <memory>

namespace duckdb {

LogicalType HistogramLogicalType();

namespace {

//! The histogram read once, and its leaf index.
struct Tree {
	std::shared_ptr<const rp::Histogram> h; //!< null for a NULL h: every density NULL
	std::shared_ptr<const rp::LeafIndex> index;
};

struct ScanBind : public TableFunctionData {
	Tree tree; //!< h given as a value: read at bind (a query string is run at global init)
	bool from_query = false;
	string query; //!< h given as a query: run when the query executes (global init), not at bind
	idx_t x_col = 0;
	bool cast_x = false; //!< x is a list of another numeric type ([0.3] is DECIMAL[]): cast per chunk
};

//! The histogram one execution scores against.
struct ScanState : public GlobalTableFunctionState {
	Tree tree;
	//! The default is 1, and a pipeline runs as its least parallel operator: the tree is read-only after Init and
	//! Run's buffers are its own, so the rows may be scored on every thread the input's scan gives them.
	idx_t MaxThreads() const override {
		return GlobalTableFunctionState::MAX_THREADS;
	}
};

idx_t FindColumn(const vector<Identifier> &names, const string &want) {
	for (idx_t i = 0; i < names.size(); i++) {
		if (StringUtil::CIEquals(names[i].GetIdentifierName(), want)) {
			return i;
		}
	}
	throw BinderException("rp_density_scan: the input has no column \"%s\" (x := names the points' column)", want);
}

//! Unique output names: a repeated name, or `density` already in the input (two scans chained), gets _1, _2, ...
//! as a FROM subquery's columns would; names that do not collide stay as they are.
vector<Identifier> UniqueNames(const vector<Identifier> &in) {
	vector<Identifier> out;
	case_insensitive_set_t seen;
	for (const auto &id : in) {
		string name = id.GetIdentifierName();
		for (idx_t k = 1; seen.count(name); k++) {
			name = id.GetIdentifierName() + "_" + std::to_string(k);
		}
		seen.insert(name);
		out.emplace_back(name);
	}
	return out;
}

string XName(TableFunctionBindInput &input) {
	auto it = input.named_parameters.find("x");
	if (it == input.named_parameters.end()) {
		return "x";
	}
	if (it->second.IsNull()) {
		throw BinderException("rp_density_scan: x must not be NULL");
	}
	return StringValue::Get(it->second);
}

//! The histogram STRUCT's cells field in the result of the wrapped histogram query (rp_struct.hpp's order).
constexpr idx_t kCells = 8;

//! Whether field `f` of a STRUCT value h is its cells, found by name: a literal may order its fields otherwise.
bool IsCells(const Value &hv, idx_t f) {
	return StringUtil::CIEquals(StructType::GetChildName(hv.type(), f).GetIdentifierName(), "cells");
}

//! h without its cells: copying millions of cell Values at bind would buy nothing.
Value TreeOnly(const Value &hv) {
	const auto &fields = StructValue::GetChildren(hv);
	vector<Value> kept;
	for (idx_t f = 0; f < fields.size(); f++) {
		kept.push_back(IsCells(hv, f) ? Value(fields[f].type()) : fields[f]);
	}
	return Value::STRUCT(hv.type(), std::move(kept));
}

//! A NULL h, or a STRUCT whose fields are all NULL (cells aside): NULL densities, as rp_density gives.
bool HistogramNull(const Value &hv) {
	if (hv.IsNull()) {
		return true;
	}
	const auto &fields = StructValue::GetChildren(hv);
	for (idx_t f = 0; f < fields.size(); f++) {
		if (!IsCells(hv, f) && !fields[f].IsNull()) {
			return false;
		}
	}
	return true;
}

//! Reads the histogram value once, only its tree (as rp_density), and indexes its leaves.
void ReadHistogram(const Value &hv, Tree &bind) {
	const auto type = HistogramLogicalType();
	Vector vec(type, 1);
	vec.SetValue(0, TreeOnly(hv).DefaultCastAs(type));
	try {
		auto h = std::make_shared<rp::Histogram>(rp_read_histogram_tree(reinterpret_cast<duckdb_vector>(&vec), 0));
		bind.index = std::make_shared<rp::LeafIndex>(*h);
		bind.h = std::move(h);
	} catch (const rp::Error &e) {
		throw InvalidInputException("%s", e.what());
	}
}

//! The histogram row of a query's result: NULL, or every field NULL (cells aside), counts as a NULL h.
bool RowNull(Vector &v) {
	if (FlatVector::IsNull(v, 0)) {
		return true;
	}
	auto &fields = StructVector::GetEntries(v);
	for (idx_t f = 0; f < fields.size(); f++) {
		if (f != kCells && !FlatVector::IsNull(fields[f], 0)) {
			return false;
		}
	}
	return true;
}

//! h from a query of one row and one column, run on an internal connection (committed tables only, as
//! rp_histogram_stream). The query is wrapped to select the tree's fields, so projection pushdown leaves the cells
//! in storage, and the histogram is read from the result vector: no DuckDB Value of its leaves is built.
void ReadHistogramQuery(ClientContext &context, const string &query, Tree &bind) {
	// every field cast to the histogram's type: the reader takes the buffers as they are (a literal's [0.0] is
	// DECIMAL[], a histogram read back from Parquet has DOUBLE labels); rp_rule_of reads a STRUCT stored before
	// axis rules, without the field, as no rule
	const string wrapped =
	    "SELECT {'dim': h.dim::INTEGER, 'max_depth': h.max_depth::INTEGER, 'lo': h.lo::DOUBLE[], "
	    "'hi': h.hi::DOUBLE[], 'priority': h.priority::VARCHAR, 'threshold': h.threshold::DOUBLE, 'n': h.n::BIGINT, "
	    "'n_skipped': h.n_skipped::BIGINT, 'cells': NULL::STRUCT(label UHUGEINT, count BIGINT)[], "
	    "'leaves': h.leaves::STRUCT(label UHUGEINT, depth INTEGER, count BIGINT, volume DOUBLE, density DOUBLE)[], "
	    "'rule': rp_rule_of(h)} "
	    "FROM (" +
	    query + ") rp_q(h)";
	auto con = InternalConnection(context, Preferred {}); // the caller's interrupt and deadline reach it
	CheckOneColumn(con, query, "rp_density_scan", "the histogram query must return one column");
	auto prepared = con.Prepare(wrapped);
	if (prepared->HasError()) {
		throw InvalidInputException("rp_density_scan: the histogram query failed: %s", prepared->GetError());
	}
	vector<Value> none;
	auto result = prepared->Submit(none);
	RunToEnd(context, con, *result);
	ThrowIfFailed(*result, "rp_density_scan: the histogram query failed");
	auto chunk = result->Fetch();
	const idx_t rows = chunk ? chunk->size() : 0;
	if (rows > 1 || (rows == 1 && result->Fetch())) {
		throw InvalidInputException("rp_density_scan: the histogram query must return one row");
	}
	if (rows == 0) {
		return; // no histogram: NULL densities
	}
	auto &v = chunk->data[0];
	v.Flatten();
	if (RowNull(v)) {
		return;
	}
	try {
		auto h = std::make_shared<rp::Histogram>(rp_read_histogram_tree(reinterpret_cast<duckdb_vector>(&v), 0));
		bind.index = std::make_shared<rp::LeafIndex>(*h);
		bind.h = std::move(h);
	} catch (const rp::Error &e) {
		throw InvalidInputException("%s", e.what());
	}
}

//! The rows' side of bind: the points column, and the output columns (the input's, then density).
unique_ptr<ScanBind> BindRows(TableFunctionBindInput &input, vector<LogicalType> &return_types,
                              vector<Identifier> &names) {
	auto bind = make_uniq<ScanBind>();
	const string x_name = XName(input);
	bind->x_col = FindColumn(input.input_table_names, x_name);
	const auto &x_type = input.input_table_types[bind->x_col];
	const bool list = x_type.id() == LogicalTypeId::LIST && ListType::GetChildType(x_type).IsNumeric();
	const bool array = x_type.id() == LogicalTypeId::ARRAY && ArrayType::GetChildType(x_type).IsNumeric();
	if (!list && !array) {
		throw BinderException("rp_density_scan: column \"%s\" must be a list or array of numbers (DOUBLE[])", x_name);
	}
	bind->cast_x = x_type != LogicalType::LIST(LogicalType::DOUBLE);
	return_types = input.input_table_types;
	return_types.push_back(LogicalType::DOUBLE);
	auto all = input.input_table_names;
	all.emplace_back("density");
	names = UniqueNames(all);
	return bind;
}

//! h is a histogram value (a variable or a literal) or, as a string, a query returning it. DuckDB allows no
//! overloads beside a TABLE parameter, so h is typed ANY and told apart here.
unique_ptr<FunctionData> Bind(ClientContext &, TableFunctionBindInput &input, vector<LogicalType> &return_types,
                              vector<Identifier> &names) {
	auto bind = BindRows(input, return_types, names);
	const Value &hv = input.inputs.back(); // evaluated before bind
	if (!hv.IsNull() && hv.type().id() != LogicalTypeId::VARCHAR && hv.type().id() != LogicalTypeId::STRUCT) {
		throw BinderException("rp_density_scan: h must be a histogram or a query string, not %s", hv.type().ToString());
	}
	if (hv.type().id() == LogicalTypeId::VARCHAR) {
		if (hv.IsNull()) {
			throw BinderException("rp_density_scan: the histogram query must not be NULL");
		}
		bind->from_query = true;
		bind->query = StringValue::Get(hv);
	} else if (!HistogramNull(hv)) {
		ReadHistogram(hv, bind->tree);
	}
	return std::move(bind);
}

//! A query for h runs here, once per execution: the caller's interrupt and max_execution_time apply (they do not
//! at bind), and a prepared statement reads the histogram as it is when it executes.
unique_ptr<GlobalTableFunctionState> Init(ClientContext &context, TableFunctionInitInput &input) {
	const auto &bind = input.bind_data->Cast<ScanBind>();
	auto state = make_uniq<ScanState>();
	if (bind.from_query) {
		ReadHistogramQuery(context, bind.query, state->tree);
	} else {
		state->tree = bind.tree;
	}
	return std::move(state);
}

//! The flat points column of one chunk.
struct Points {
	const Vector &xs;
	const list_entry_t *entries;
	const Vector &child;
	const double *coords;

	explicit Points(Vector &v)
	    : xs((v.Flatten(), v)), entries(FlatVector::GetData<list_entry_t>(v)),
	      child((ListVector::GetChildMutable(v).Flatten(), ListVector::GetChild(v))),
	      coords(FlatVector::GetData<double>(child)) {
	}
	//! Row `row` is NULL, or one of its coordinates is.
	bool AnyNull(idx_t row) const {
		if (FlatVector::IsNull(xs, row)) {
			return true;
		}
		const auto e = entries[row];
		for (idx_t i = 0; i < e.length; i++) {
			if (FlatVector::IsNull(child, e.offset + i)) {
				return true;
			}
		}
		return false;
	}
};

//! The density at `row`, or false for NULL (a NULL row or coordinate, NaN). A dimension mismatch is an error.
bool DensityRow(const Tree &bind, const Points &pts, idx_t row, double *work, double *out) {
	if (pts.AnyNull(row)) {
		return false;
	}
	const auto e = pts.entries[row];
	if (e.length != idx_t(bind.h->paving.d)) {
		throw InvalidInputException("rp_density_scan: x has %llu coordinates, the histogram %llu", e.length,
		                            idx_t(bind.h->paving.d));
	}
	return rp::DensityAt(*bind.h, *bind.index, pts.coords + e.offset, work, out);
}

OperatorResultType Run(ExecutionContext &, TableFunctionInput &data, DataChunk &input, DataChunk &output) {
	const auto &bind = data.bind_data->Cast<ScanBind>();
	const auto &tree = data.global_state->Cast<ScanState>().tree;
	const idx_t n = input.size();
	auto &out = output.data[input.ColumnCount()];
	auto result = FlatVector::GetDataMutable<double>(out);
	if (!tree.h) {
		for (idx_t row = 0; row < n; row++) {
			FlatVector::SetNull(out, row, true);
		}
	} else {
		unique_ptr<Vector> cast; // only for x of another type: no list buffers per chunk otherwise
		if (bind.cast_x) {
			cast = make_uniq<Vector>(LogicalType::LIST(LogicalType::DOUBLE), n);
			VectorOperations::DefaultCast(input.data[bind.x_col], *cast, n);
		}
		const Points pts(cast ? *cast : input.data[bind.x_col]);
		vector<double> work(2 * idx_t(tree.h->paving.d));
		for (idx_t row = 0; row < n; row++) {
			if (!DensityRow(tree, pts, row, work.data(), &result[row])) {
				FlatVector::SetNull(out, row, true);
			}
		}
	}
	for (idx_t c = 0; c < input.ColumnCount(); c++) {
		output.data[c].Reference(input.data[c]);
	}
	output.SetChildCardinality(n);
	return OperatorResultType::NEED_MORE_INPUT;
}

} // namespace

void RegisterDensityScan(ExtensionLoader &loader) {
	TableFunction fun("rp_density_scan",
	                  FunctionSignature()
	                      .AddPositionalOnly("input", LogicalType::TABLE)
	                      .AddPositionalOnly("h", LogicalType::ANY)
	                      .AddKeywordOnly("x", LogicalType::VARCHAR, Value("x")),
	                  nullptr, Bind, Init);
	fun.in_out_function = Run;
	loader.RegisterFunction(fun);
}

} // namespace duckdb
