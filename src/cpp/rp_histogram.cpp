// rp_histogram(x DOUBLE[], lo DOUBLE[], hi DOUBLE[], D INTEGER, priority VARCHAR := 'seb',
//              threshold DOUBLE := NULL, keep_cells BOOLEAN := true) -> histogram STRUCT (rp_struct.hpp). NULL
//              threshold = the priority's default. keep_cells := false returns cells NULL: the tree alone.
//
// C++ API (NOTES.md, Section 10): the C API has no parameter names or defaults for aggregates, no aggregate
// bind (to fold lo, hi, D, priority and threshold once and reject bad ones before the scan), and no way to
// check for query interrupts. The STRUCT is still written by the C-API codec, as in duck-emeans.
//
// State: depth-D label -> count (rp::CellCounts), heap-allocated: a hash map that becomes a dense array of 2^D
// counters once it holds 2^D / 8 cells (D <= 26). Combine adds counts per label, so the result is the same on any
// number of threads; finalize sorts the cells and builds the tree.
#include "duckdb.h"
#include "duckdb.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/function/aggregate_function.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/parallel/task_scheduler.hpp"
#include "duckdb/main/extension/extension_loader.hpp"
#include "rp_extension.hpp"
#include "rp_struct.hpp"

namespace duckdb {

namespace {

struct HistBindData : public FunctionData {
	HistBindData(rp::Paving paving_p, rp::Params params_p, uint64_t max_cells_p, bool keep_cells_p,
	             ClientContext &context_p)
	    : paving(std::move(paving_p)), params(params_p), max_cells(max_cells_p), keep_cells(keep_cells_p),
	      context(context_p) {
	}
	unique_ptr<FunctionData> Copy() const override {
		return make_uniq<HistBindData>(paving, params, max_cells, keep_cells, context);
	}
	bool Equals(const FunctionData &other_p) const override {
		auto &other = other_p.Cast<HistBindData>();
		return paving.SameGeometry(other.paving) && params.priority == other.params.priority &&
		       params.threshold == other.params.threshold && max_cells == other.max_cells &&
		       keep_cells == other.keep_cells;
	}

	rp::Paving paving;
	rp::Params params;
	uint64_t max_cells;
	bool keep_cells;
	ClientContext &context;
};

struct HistState {
	rp::CellCounts *counts;
};

const HistBindData &Bound(AggregateInputData &input) {
	return input.bind_data->Cast<HistBindData>();
}

vector<double> DoubleList(const Value &v, const char *name) {
	vector<double> out;
	for (auto &child : ListValue::GetChildren(v)) {
		if (child.IsNull()) {
			throw BinderException("rp_histogram: %s must not contain NULL", name);
		}
		out.push_back(child.GetValue<double>());
	}
	return out;
}

rp::Params BindParams(BindAggregateFunctionInput &input) {
	rp::Params params;
	params.priority = rp::ParsePriority(input.GetNonNullConstant(4).GetValue<string>());
	auto threshold = input.GetConstant(5);
	params.threshold = threshold.IsNull() ? rp::DefaultThreshold(params.priority) : threshold.GetValue<double>();
	if (std::isnan(params.threshold)) {
		throw BinderException("rp_histogram: threshold must not be NaN");
	}
	return params;
}

uint64_t MaxCells(ClientContext &context) {
	Value v;
	if (context.TryGetCurrentSetting("rp_max_cells", v) && !v.IsNull()) {
		return v.GetValue<uint64_t>();
	}
	return 0;
}

unique_ptr<FunctionData> Bind(BindAggregateFunctionInput &input) {
	auto lo = DoubleList(input.GetNonNullConstant(1), "lo");
	auto hi = DoubleList(input.GetNonNullConstant(2), "hi");
	auto depth = input.GetNonNullConstant(3).GetValue<int32_t>();
	if (lo.size() != hi.size()) {
		throw BinderException("rp_histogram: lo and hi must have the same length");
	}
	try {
		auto paving = rp::Paving::Make(lo.data(), hi.data(), int(lo.size()), depth);
		auto params = BindParams(input);
		auto &context = input.GetClientContext();
		const bool keep_cells = input.GetNonNullConstant(6).GetValue<bool>();
		return make_uniq<HistBindData>(std::move(paving), params, MaxCells(context), keep_cells, context);
	} catch (const rp::Error &e) {
		throw BinderException("rp_histogram: %s", e.what());
	}
}

idx_t StateSize(AggregateStateInput &) {
	return sizeof(HistState);
}

void Initialize(AggregateStateInput &, data_ptr_t *states, idx_t count) {
	for (idx_t i = 0; i < count; i++) {
		reinterpret_cast<HistState *>(states[i])->counts = nullptr;
	}
}

rp::CellCounts &Counts(HistState &state, const HistBindData &bound) {
	if (!state.counts) {
		state.counts = new rp::CellCounts(bound.paving.depth);
	}
	return *state.counts;
}

void CheckMaxCells(const rp::CellCounts &counts, uint64_t max_cells) {
	if (max_cells && counts.Distinct() > max_cells) {
		throw InvalidInputException("rp_histogram: more than rp_max_cells = %llu distinct depth-D cells; use "
		                            "rp_histogram_stream, a smaller D, or raise rp_max_cells",
		                            max_cells);
	}
}

//! Reads a point into `point`; false if it has a NULL coordinate. Throws on a dimension mismatch.
template <class ENTRY>
bool ReadPoint(const ENTRY &x, vector<double> &point) {
	if (x.GetListLength() != point.size()) {
		throw InvalidInputException("rp_histogram: x has %llu coordinates, the root box %llu", x.GetListLength(),
		                            point.size());
	}
	for (idx_t j = 0; j < point.size(); j++) {
		auto c = x.GetChildValue(j);
		if (!c.IsValid()) {
			return false;
		}
		point[j] = c.GetValue();
	}
	return true;
}

void Update(Vector inputs[], AggregateInputData &aggr, idx_t, Vector &state_vector, idx_t count) {
	const auto &bound = Bound(aggr);
	inputs[0].Flatten(); // the list iterator does not take dictionary vectors
	auto xs = inputs[0].Values<VectorListType<double>>();
	auto states = state_vector.Values<HistState *>();
	vector<double> point(idx_t(bound.paving.d)), work(2 * idx_t(bound.paving.d));
	for (idx_t i = 0; i < count; i++) {
		auto x = xs[i];
		if (!x.IsValid()) {
			continue;
		}
		auto &counts = Counts(*states[i].GetValue(), bound);
		rp::Label label;
		if (ReadPoint(x, point) && rp::CellOf(bound.paving, point.data(), work.data(), &label)) {
			counts.Add(label);
			CheckMaxCells(counts, bound.max_cells);
		} else {
			counts.skipped++;
		}
	}
}

void Combine(Vector &source, Vector &target, AggregateInputData &aggr, idx_t count) {
	auto sources = source.Values<HistState *>();
	auto targets = target.Values<HistState *>();
	const bool destructive = aggr.combine_type == AggregateCombineType::ALLOW_DESTRUCTIVE;
	for (idx_t i = 0; i < count; i++) {
		auto &src = *sources[i].GetValue();
		auto &tgt = *targets[i].GetValue();
		if (!src.counts) {
			continue;
		}
		if (!tgt.counts && destructive) {
			tgt.counts = src.counts; // take it over; the source is not used again
			src.counts = nullptr;
			continue;
		}
		try {
			if (destructive) { // keeps the source's table (depth 27..63) for Finalize to merge in parallel
				Counts(tgt, Bound(aggr)).Absorb(std::move(*src.counts));
			} else {
				Counts(tgt, Bound(aggr)).Merge(*src.counts);
			}
		} catch (const rp::Error &e) {
			throw InvalidInputException("rp_histogram: %s", e.what());
		}
		if (!tgt.counts->HasParts()) { // with kept tables Distinct() is an upper bound: Build checks the true count
			CheckMaxCells(*tgt.counts, Bound(aggr).max_cells);
		}
	}
}

rp::Histogram Build(const HistBindData &bound, const rp::CellCounts &counts) {
	auto &context = bound.context;
	rp::Interrupted interrupted = [&context]() {
		return context.IsInterrupted();
	};
	try {
		auto cells = counts.Sorted(unsigned(TaskScheduler::GetScheduler(context).NumberOfThreads()));
		if (bound.max_cells && cells.size() > bound.max_cells) {
			throw InvalidInputException("rp_histogram: more than rp_max_cells = %llu distinct depth-D cells; use "
			                            "rp_histogram_stream, a smaller D, or raise rp_max_cells",
			                            bound.max_cells);
		}
		auto h = rp::MakeHistogram(bound.paving, bound.params, std::move(cells), counts.skipped, interrupted);
		if (!bound.keep_cells) {
			h.DropCells();
		}
		return h;
	} catch (const rp::InterruptedError &) {
		throw InterruptException();
	} catch (const rp::Error &e) {
		throw InvalidInputException("rp_histogram: %s", e.what());
	}
}

void Finalize(Vector &state_vector, AggregateFinalizeInputData &finalize, Vector &result, idx_t count, idx_t offset) {
	const auto &bound = finalize.bind_data->Cast<HistBindData>();
	auto states = state_vector.Values<HistState *>();
	auto out = reinterpret_cast<duckdb_vector>(&result);
	for (idx_t i = 0; i < count; i++) {
		auto *counts = states[i].GetValue()->counts;
		// no non-NULL row: NULL, as sum() of nothing. Rows with no point in the box give n = 0, keeping n_skipped,
		// so that merges count every skipped row
		if (!counts) {
			rp_write_histogram_null(out, offset + i);
			continue;
		}
		rp_write_histogram(out, offset + i, Build(bound, *counts));
	}
}

void Destroy(Vector &state_vector, AggregateInputData &, idx_t count) {
	auto states = state_vector.Values<HistState *>();
	for (idx_t i = 0; i < count; i++) {
		auto &state = *states[i].GetValue();
		delete state.counts;
		state.counts = nullptr;
	}
}

} // namespace

LogicalType HistogramLogicalType() {
	duckdb_logical_type t = rp_histogram_type();
	LogicalType result = *reinterpret_cast<LogicalType *>(t); // a C-API type handle is a LogicalType *
	duckdb_destroy_logical_type(&t);
	return result;
}

void RegisterHistogram(ExtensionLoader &loader) {
	const auto list = LogicalType::LIST(LogicalType::DOUBLE);
	AggregateFunction fun("rp_histogram", {list, list, list, LogicalType::INTEGER}, HistogramLogicalType(), StateSize,
	                      Initialize, Update, Combine, Finalize, FunctionNullHandling::SPECIAL_HANDLING, nullptr, Bind,
	                      Destroy);
	auto &sig = fun.GetSignature();
	sig.GetParameter(0).SetName("x");
	sig.GetParameter(1).SetName("lo");
	sig.GetParameter(2).SetName("hi");
	sig.GetParameter(3).SetName("D");
	sig.AddParameter("priority", LogicalType::VARCHAR, Value("seb"));
	sig.AddParameter("threshold", LogicalType::DOUBLE, Value(LogicalType::DOUBLE));
	sig.AddParameter("keep_cells", LogicalType::BOOLEAN, Value::BOOLEAN(true));
	loader.RegisterFunction(fun);
}

} // namespace duckdb
