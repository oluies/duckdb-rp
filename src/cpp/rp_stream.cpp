// rp_histogram_stream(query VARCHAR, lo DOUBLE[], hi DOUBLE[], D INTEGER, priority := 'seb', threshold := NULL)
//   -> TABLE(h histogram STRUCT), one row.
//
// The large-data path (NOTES.md, Section 13): instead of a hash map of cells in an aggregate state (heap memory,
// invisible to memory_limit), DuckDB itself counts the cells,
//   SELECT rp_cell(x, lo, hi, D) AS label, count(*) FROM (<query>) q(x) WHERE x IS NOT NULL
//   GROUP BY label ORDER BY label NULLS LAST
// which spills to temp_directory when the distinct cells do not fit, and the sorted counts are streamed into the
// tree build. The query must return one column of points; NULL points are left out, NULL labels are n_skipped.
//
// C++ API (NOTES.md, Section 10): running a query from inside a function needs a Connection on the caller's
// database; the C API's table functions cannot reach one. The query runs on an internal connection of the
// caller's (Connection::CreateInternal), so the caller's interrupts stop it; it has its own transaction, so it
// sees committed tables, not the caller's temporary tables or uncommitted changes.
#include "duckdb.h"
#include "duckdb.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/function/table_function.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/main/connection.hpp"
#include "duckdb/main/extension/extension_loader.hpp"
#include "rp_extension.hpp"
#include "rp_struct.hpp"

namespace duckdb {

namespace {

struct StreamBind : public TableFunctionData {
	string query;
	Value lo, hi;
	rp::Paving paving;
	rp::Params params;
};

struct StreamState : public GlobalTableFunctionState {
	bool done = false;
};

vector<double> Doubles(const Value &list, const char *name) {
	if (list.IsNull()) {
		throw BinderException("rp_histogram_stream: %s must not be NULL", name);
	}
	vector<double> out;
	for (auto &v : ListValue::GetChildren(list)) {
		if (v.IsNull()) {
			throw BinderException("rp_histogram_stream: %s must not contain NULL", name);
		}
		out.push_back(v.GetValue<double>());
	}
	return out;
}

Value Named(TableFunctionBindInput &input, const char *name) {
	auto it = input.named_parameters.find(name);
	return it == input.named_parameters.end() ? Value() : it->second;
}

rp::Params StreamParams(TableFunctionBindInput &input) {
	rp::Params params;
	const Value prio = Named(input, "priority");
	params.priority = rp::ParsePriority(prio.IsNull() ? "seb" : prio.GetValue<string>());
	const Value threshold = Named(input, "threshold");
	params.threshold = threshold.IsNull() ? rp::DefaultThreshold(params.priority) : threshold.GetValue<double>();
	if (std::isnan(params.threshold)) {
		throw rp::Error("rp: threshold must not be NaN");
	}
	return params;
}

unique_ptr<FunctionData> Bind(ClientContext &context, TableFunctionBindInput &input, vector<LogicalType> &types,
                              vector<Identifier> &names) {
	auto bind = make_uniq<StreamBind>();
	if (input.inputs[0].IsNull() || input.inputs[3].IsNull()) {
		throw BinderException("rp_histogram_stream: query and D must not be NULL");
	}
	bind->query = input.inputs[0].GetValue<string>();
	bind->lo = input.inputs[1];
	bind->hi = input.inputs[2];
	const auto lo = Doubles(bind->lo, "lo"), hi = Doubles(bind->hi, "hi");
	if (lo.size() != hi.size()) {
		throw BinderException("rp_histogram_stream: lo and hi must have the same length");
	}
	try {
		bind->paving = rp::Paving::Make(lo.data(), hi.data(), int(lo.size()), input.inputs[3].GetValue<int32_t>());
		bind->params = StreamParams(input);
	} catch (const rp::Error &e) {
		throw BinderException("rp_histogram_stream: %s", e.what());
	}
	types.push_back(HistogramLogicalType());
	names.emplace_back("h");
	return std::move(bind);
}

unique_ptr<GlobalTableFunctionState> Init(ClientContext &, TableFunctionInitInput &) {
	return make_uniq<StreamState>();
}

string CountQuery(const string &query) {
	return "SELECT rp_cell(x, $1, $2, $3) AS label, count(*) AS c FROM (" + query +
	       ") AS q(x) WHERE x IS NOT NULL GROUP BY label ORDER BY label NULLS LAST";
}

//! Fails unless the user's query returns exactly one column.
void CheckOneColumn(Connection &con, const string &query) {
	auto shape = con.Prepare("SELECT * FROM (" + query + ") LIMIT 0");
	if (shape->HasError()) {
		throw InvalidInputException("rp_histogram_stream: %s", shape->GetError());
	}
	if (shape->ColumnCount() != 1) {
		throw InvalidInputException("rp_histogram_stream: the query must return one column of points, not %llu",
		                            shape->ColumnCount());
	}
}

//! Adds one fetched chunk of (label, count) rows to the cells, NULL labels to `skipped`.
void AddChunk(DataChunk &chunk, vector<rp::Cell> &cells, uint64_t &skipped) {
	chunk.Flatten();
	auto labels = FlatVector::GetData<uhugeint_t>(chunk.data[0]);
	auto counts = FlatVector::GetData<int64_t>(chunk.data[1]);
	for (idx_t i = 0; i < chunk.size(); i++) {
		if (FlatVector::IsNull(chunk.data[0], i)) {
			skipped += uint64_t(counts[i]);
			continue;
		}
		cells.push_back(rp::Cell {rp::Label {labels[i].upper, labels[i].lower}, uint64_t(counts[i])});
	}
}

//! An interrupted counting query (the caller's interrupt, or its max_execution_time deadline, both of which reach
//! the internal connection) is rethrown as it is; any other failure becomes an error naming the function.
void ThrowIfFailed(QueryResult &result) {
	if (!result.HasError()) {
		return;
	}
	if (result.GetErrorType() == ExceptionType::INTERRUPT) {
		result.ThrowError();
	}
	throw InvalidInputException("rp_histogram_stream: %s", result.GetError());
}

//! Overload priority for InternalConnection: the first viable overload wins.
struct Preferred {};
struct Fallback {
	Fallback(Preferred) { // NOLINT(google-explicit-constructor): the conversion ranks the overloads
	}
};

//! DuckDB 2.0.1+: an internal connection of the caller's, so its interrupts and deadline reach the query.
template <class CONTEXT>
auto InternalConnection(CONTEXT &context, Preferred) -> decltype(Connection::CreateInternal(context)) {
	return Connection::CreateInternal(context);
}

//! DuckDB 2.0.0 has only CreateInternal(DatabaseInstance &): the query does not see the caller's interrupts, which
//! are then checked between the fetched chunks only.
template <class CONTEXT>
Connection InternalConnection(CONTEXT &context, Fallback) {
	return Connection::CreateInternal(*context.db);
}

//! Runs the counting query on its own connection; the result arrives sorted by label.
rp::Histogram Count(ClientContext &context, const StreamBind &bind) {
	// an internal connection of the caller's: it runs its own transaction, but the caller's interrupts and deadline
	// reach it (Execute blocks until the counting is done, so the query itself has to see them)
	auto con = InternalConnection(context, Preferred {});
	CheckOneColumn(con, bind.query);
	auto prepared = con.Prepare(CountQuery(bind.query));
	if (prepared->HasError()) {
		throw InvalidInputException("rp_histogram_stream: %s", prepared->GetError());
	}
	vector<Value> values {bind.lo, bind.hi, Value::INTEGER(bind.paving.depth)};
	auto result = prepared->Execute(values);
	ThrowIfFailed(*result);
	vector<rp::Cell> cells;
	uint64_t skipped = 0;
	for (auto chunk = result->Fetch(); chunk && chunk->size() > 0; chunk = result->Fetch()) {
		if (context.IsInterrupted()) {
			throw InterruptException();
		}
		AddChunk(*chunk, cells, skipped);
	}
	ThrowIfFailed(*result);
	rp::Interrupted interrupted = [&context]() {
		return context.IsInterrupted();
	};
	try {
		return rp::MakeHistogram(bind.paving, bind.params, std::move(cells), skipped, interrupted);
	} catch (const rp::InterruptedError &) {
		throw InterruptException();
	}
}

void Scan(ClientContext &context, TableFunctionInput &input, DataChunk &output) {
	auto &state = input.global_state->Cast<StreamState>();
	if (state.done) {
		output.SetChildCardinality(0);
		return;
	}
	state.done = true;
	const auto h = Count(context, input.bind_data->Cast<StreamBind>());
	auto out = reinterpret_cast<duckdb_vector>(&output.data[0]);
	if (h.n == 0 && h.skipped == 0) { // no rows: NULL, as the aggregate
		rp_write_histogram_null(out, 0);
	} else {
		rp_write_histogram(out, 0, h);
	}
	output.SetChildCardinality(1);
}

} // namespace

void RegisterStream(ExtensionLoader &loader) {
	const auto list = LogicalType::LIST(LogicalType::DOUBLE);
	const vector<LogicalType> args {LogicalType::VARCHAR, list, list, LogicalType::INTEGER};
	TableFunction fun("rp_histogram_stream", args, Scan, Bind, Init);
	auto &sig = fun.GetSignature();
	sig.GetParameter(0).SetName("query");
	sig.GetParameter(1).SetName("lo");
	sig.GetParameter(2).SetName("hi");
	sig.GetParameter(3).SetName("D");
	sig.AddKeywordOnly("priority", LogicalType::VARCHAR, Value("seb"));
	sig.AddKeywordOnly("threshold", LogicalType::DOUBLE, Value(LogicalType::DOUBLE));
	loader.RegisterFunction(fun);
}

} // namespace duckdb
