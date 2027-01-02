// rp_histogram(x DOUBLE[], lo DOUBLE[], hi DOUBLE[], D INTEGER, priority VARCHAR := 'seb',
//              threshold DOUBLE := NULL, keep_cells BOOLEAN := true, axes VARCHAR := 'widest',
//              guard INTEGER := 1, noise INTEGER := 9) -> histogram STRUCT (rp_struct.hpp). NULL
//              threshold = the priority's default. keep_cells := false returns cells NULL: the tree alone.
//              axes := 'data' fits an axis rule (NOTES.md, Section 21; SEB only): each node is split along the
//              admissible axis whose halves' counts differ most, under the aspect guard and the noise gate; its
//              state counts each point's key (rp_axisrule.hpp) and it keeps no cells.
//
// C++ API (NOTES.md, Section 10): the C API has no parameter names or defaults for aggregates, no aggregate
// bind (to fold lo, hi, D, priority and threshold once and reject bad ones before the scan), and no way to
// check for query interrupts. The STRUCT is still written by the C-API codec, as in duck-emeans.
//
// State: depth-D label -> count (rp::CellCounts), heap-allocated: a hash map that becomes a dense array of 2^D
// counters once it holds 2^D / 8 cells (D <= 26). Combine adds counts per label, so the result is the same on any
// number of threads; finalize sorts the cells and builds the tree.
//
// Memory: the states and finalize's sorted cells live on the heap, outside DuckDB's buffer pool, which memory_limit
// bounds. So they are reserved in the pool (MemoryTag::EXTENSION, their row in duckdb_memory()) as they grow: the
// pool evicts and other operators spill for them, and a state that does not fit stops the query with an error that
// names rp_histogram_stream (whose GROUP BY spills), instead of the process growing past the limit. As duckdb-acl's
// PoolHeld (hugr-lab/duckdb-acl, acl_pool_bytes.hpp).
#include "duckdb.h"
#include "duckdb.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/function/aggregate_function.hpp"
#include "duckdb/function/cast/default_casts.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/storage/buffer_manager.hpp"
#include "duckdb/parallel/task_scheduler.hpp"
#include "duckdb/main/extension/extension_loader.hpp"
#include "rp_axisrule.hpp"
#include "rp_extension.hpp"
#include "rp_struct.hpp"

#include <numeric>

namespace duckdb {

namespace {

//! axes := 'data': the fit's parameters and the bits of a point's key per axis (empty for 'widest').
struct AxisMode {
	std::vector<int> key_bits;
	rp::AxisRuleParams params;

	bool Data() const {
		return !key_bits.empty();
	}
	//! The depth of a key as a label (its marker bit's position), or the paving's D for 'widest'.
	int CountDepth(const rp::Paving &paving) const {
		return Data() ? std::accumulate(key_bits.begin(), key_bits.end(), 0) : paving.depth;
	}
	bool operator==(const AxisMode &o) const {
		return key_bits == o.key_bits && params.guard == o.params.guard && params.noise == o.params.noise;
	}
};

struct HistBindData : public FunctionData {
	HistBindData(rp::Paving paving_p, rp::Params params_p, uint64_t max_cells_p, bool keep_cells_p, AxisMode axes_p,
	             ClientContext &context_p)
	    : paving(std::move(paving_p)), params(params_p), max_cells(max_cells_p), keep_cells(keep_cells_p),
	      axes(std::move(axes_p)), context(context_p) {
	}
	unique_ptr<FunctionData> Copy() const override {
		return make_uniq<HistBindData>(paving, params, max_cells, keep_cells, axes, context);
	}
	bool Equals(const FunctionData &other_p) const override {
		auto &other = other_p.Cast<HistBindData>();
		return paving.SameGeometry(other.paving) && params.priority == other.params.priority &&
		       params.threshold == other.params.threshold && max_cells == other.max_cells &&
		       keep_cells == other.keep_cells && axes == other.axes;
	}

	rp::Paving paving;
	rp::Params params;
	uint64_t max_cells;
	bool keep_cells;
	AxisMode axes;
	ClientContext &context;
};

//! A state's counts and the bytes of DuckDB's buffer pool held for them; on the heap, so the reservation moves with
//! the counts when Combine takes a state over, and CellCounts' growth hook keeps pointing at it.
struct Counted {
	explicit Counted(int depth) : counts(depth) {
	}
	rp::CellCounts counts;
	idx_t reserved = 0;
};

struct HistState {
	Counted *counts;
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

//! axes, guard and noise (arguments 7-9).
AxisMode BindAxes(BindAggregateFunctionInput &input, const rp::Paving &paving, const rp::Params &params) {
	const auto axes = input.GetNonNullConstant(7).GetValue<string>();
	if (StringUtil::CIEquals(axes, "widest")) {
		return AxisMode {};
	}
	if (!StringUtil::CIEquals(axes, "data")) {
		throw BinderException("rp_histogram: axes must be 'widest' or 'data', not '%s'", axes);
	}
	if (params.priority != rp::Priority::SEB) {
		throw BinderException("rp_histogram: axes := 'data' needs priority 'seb'");
	}
	const auto guard = input.GetNonNullConstant(8).GetValue<int32_t>();
	const auto noise = input.GetNonNullConstant(9).GetValue<int32_t>();
	if (noise < 0) {
		throw BinderException("rp_histogram: noise must not be negative");
	}
	AxisMode mode;
	mode.params.guard = guard;
	mode.params.noise = uint64_t(noise);
	mode.key_bits = rp::AxisKeyBits(paving, guard); // throws for guard < 1 or keys over 127 bits
	return mode;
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
		auto axes = BindAxes(input, paving, params);
		return make_uniq<HistBindData>(std::move(paving), params, MaxCells(context), keep_cells, std::move(axes),
		                               context);
	} catch (const rp::Error &e) {
		throw BinderException("rp_histogram: %s", e.what());
	}
}

//! Bytes held in DuckDB's buffer pool for memory the pool cannot see, given back when it goes out of scope.
class PoolBytes {
public:
	explicit PoolBytes(ClientContext &context) : buffers_(BufferManager::GetBufferManager(context)) {
	}
	PoolBytes(const PoolBytes &) = delete;
	PoolBytes &operator=(const PoolBytes &) = delete;
	~PoolBytes() {
		buffers_.FreeReservedMemory(held_);
	}
	//! Holds `bytes` from now on: reserves more (the pool evicts for it) or gives back the rest.
	void To(idx_t bytes) {
		Move(buffers_, held_, bytes);
	}
	//! held -> bytes; an error naming rp_histogram_stream when the pool has no room.
	static void Move(BufferManager &buffers, idx_t &held, idx_t bytes) {
		if (bytes < held) {
			buffers.FreeReservedMemory(held - bytes);
			held = bytes;
			return;
		}
		try {
			buffers.ReserveMemory(bytes - held);
		} catch (std::exception &ex) { // DuckDB's exception types do not match across the extension's boundary
			ErrorData e(ex);
			if (e.Type() != ExceptionType::OUT_OF_MEMORY) {
				throw;
			}
			throw OutOfMemoryException("rp_histogram: its cell counts need %s, past memory_limit (%s, %s in use): use "
			                           "rp_histogram_stream, whose GROUP BY spills, a smaller D, or a larger "
			                           "memory_limit (%s)",
			                           StringUtil::BytesToHumanReadableString(bytes),
			                           StringUtil::BytesToHumanReadableString(buffers.GetMaxMemory()),
			                           StringUtil::BytesToHumanReadableString(buffers.GetUsedMemory()), e.RawMessage());
		}
		held = bytes;
	}

private:
	BufferManager &buffers_;
	idx_t held_ = 0;
};

//! Brings a reservation to `need` bytes and an eighth (so a deep-label map, which grows by the entry, reserves now
//! and then): when they passed it, or fell below four fifths of it. The growth hook reserved the peak, old and new
//! table (3x the old one, or the table and the dense array), so after it this gives back down to 9/8 of what is held.
void Account(Counted &c, BufferManager &buffers) {
	const idx_t need = c.counts.Bytes();
	if (need > c.reserved || need + need / 4 < c.reserved) {
		PoolBytes::Move(buffers, c.reserved, need + need / 8);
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
		auto *c = new Counted(bound.axes.CountDepth(bound.paving));
		auto *buffers = &BufferManager::GetBufferManager(bound.context);
		c->counts.OnGrow([c, buffers](size_t peak) { // reserved before the table doubles or the array is allocated
			if (peak > c->reserved) {
				PoolBytes::Move(*buffers, c->reserved, peak);
			}
		});
		state.counts = c;
	}
	return state.counts->counts;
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
	auto &buffers = BufferManager::GetBufferManager(bound.context);
	for (idx_t i = 0; i < count; i++) {
		auto x = xs[i];
		if (!x.IsValid()) {
			continue;
		}
		auto &counts = Counts(*states[i].GetValue(), bound);
		rp::Label label;
		const bool in_box = ReadPoint(x, point) &&
		                    (bound.axes.Data() ? rp::AxisKey(bound.paving, bound.axes.key_bits, point.data(), &label)
		                                       : rp::CellOf(bound.paving, point.data(), work.data(), &label));
		if (in_box) {
			counts.Add(label);
			CheckMaxCells(counts, bound.max_cells);
			Account(*states[i].GetValue()->counts, buffers); // deep labels grow without the hook; a peak is past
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
			tgt.counts = src.counts; // take it over, with its reservation; the source is not used again
			src.counts = nullptr;
			continue;
		}
		try {
			if (destructive) { // keeps the source's table (depth 27..63) for Finalize to merge in parallel
				Counts(tgt, Bound(aggr)).Absorb(std::move(src.counts->counts));
			} else {
				Counts(tgt, Bound(aggr)).Merge(src.counts->counts);
			}
		} catch (const rp::Error &e) {
			throw InvalidInputException("rp_histogram: %s", e.what());
		}
		if (!tgt.counts->counts.HasParts()) { // kept tables: Distinct() is an upper bound, Build checks the true count
			CheckMaxCells(tgt.counts->counts, Bound(aggr).max_cells);
		}
		auto &buffers = BufferManager::GetBufferManager(Bound(aggr).context);
		Account(*src.counts, buffers); // Absorb emptied it
		Account(*tgt.counts, buffers);
	}
}

//! axes := 'data': the rule fitted to the keys' counts; no cells (they would be rho_0's, not the rule's).
rp::Histogram FitRule(const HistBindData &bound, std::vector<rp::Cell> keys, uint64_t skipped,
                      const rp::Interrupted &interrupted) {
	rp::Histogram h;
	h.paving = bound.paving;
	h.params = bound.params;
	h.skipped = skipped;
	for (const auto &k : keys) {
		h.n += k.count;
	}
	auto fit = rp::FitAxisRule(bound.paving, bound.axes.key_bits, std::move(keys), bound.params.threshold,
	                           bound.axes.params, interrupted);
	h.leaves = std::move(fit.leaves);
	h.rule = std::move(fit.rule);
	h.DropCells();
	rp::ValidateTree(h);
	return h;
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
		if (bound.axes.Data()) {
			return FitRule(bound, std::move(cells), counts.skipped, interrupted);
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

constexpr idx_t kFinalizeBytesPerCell = 56;

void Finalize(Vector &state_vector, AggregateFinalizeInputData &finalize, Vector &result, idx_t count, idx_t offset) {
	const auto &bound = finalize.bind_data->Cast<HistBindData>();
	auto states = state_vector.Values<HistState *>();
	auto out = reinterpret_cast<duckdb_vector>(&result);
	for (idx_t i = 0; i < count; i++) {
		auto *counts = states[i].GetValue()->counts ? &states[i].GetValue()->counts->counts : nullptr;
		// no non-NULL row: NULL, as sum() of nothing. Rows with no point in the box give n = 0, keeping n_skipped,
		// so that merges count every skipped row
		if (!counts) {
			rp_write_histogram_null(out, offset + i);
			continue;
		}
		// the sorted cells (24 bytes each), the pairs and the radix sort's buffer or the merge's entries (32), then
		// the tree's prefix sums and leaves (32 at most), until the histogram is written
		PoolBytes sorted(bound.context);
		sorted.To(idx_t(counts->Distinct()) * kFinalizeBytesPerCell);
		rp_write_histogram(out, offset + i, Build(bound, *counts));
	}
}

void Destroy(Vector &state_vector, AggregateInputData &aggr, idx_t count) {
	auto states = state_vector.Values<HistState *>();
	for (idx_t i = 0; i < count; i++) {
		auto &state = *states[i].GetValue();
		if (state.counts) {
			PoolBytes::Move(BufferManager::GetBufferManager(Bound(aggr).context), state.counts->reserved, 0);
			delete state.counts;
			state.counts = nullptr;
		}
	}
}

} // namespace

LogicalType HistogramLogicalType() {
	duckdb_logical_type t = rp_histogram_type();
	LogicalType result = *reinterpret_cast<LogicalType *>(t); // a C-API type handle is a LogicalType *
	duckdb_destroy_logical_type(&t);
	return result;
}

namespace {

//! STRUCT -> histogram, by field name: a histogram stored before axis rules (ten fields, no rule) reads with rule
//! NULL, as no rule. DuckDB casts STRUCTs implicitly only between equal field counts, so without this every function
//! taking h would refuse such a histogram. Any other STRUCT (a field the histogram lacks, or one missing besides rule)
//! is refused here, at bind.
BoundCastInfo BindHistogramCast(BindCastInput &input, const LogicalType &source, const LogicalType &target) {
	idx_t matched = 0;
	bool has_rule = false;
	for (const auto &field : StructType::GetChildTypes(source)) {
		has_rule = has_rule || StringUtil::CIEquals(field.first.GetIdentifierName(), "rule");
		bool known = false;
		for (const auto &t : StructType::GetChildTypes(target)) {
			known = known || StringUtil::CIEquals(field.first.GetIdentifierName(), t.first.GetIdentifierName());
		}
		if (!known) {
			throw BinderException("rp: a histogram STRUCT has no field \"%s\"", field.first.GetIdentifierName());
		}
		matched++;
	}
	const idx_t want = StructType::GetChildCount(target);
	if (matched != want && !(matched + 1 == want && !has_rule)) {
		throw BinderException("rp: a histogram STRUCT needs every field but rule; %s has %llu of %llu",
		                      source.ToString(), matched, want);
	}
	return DefaultCasts::GetDefaultCastFunction(input, source, target);
}

} // namespace

void RegisterHistogram(ExtensionLoader &loader) {
	loader.RegisterCastFunction(LogicalType::STRUCT({{"any", LogicalType::ANY}}), HistogramLogicalType(),
	                            BindHistogramCast, 160);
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
	sig.AddParameter("axes", LogicalType::VARCHAR, Value("widest"));
	sig.AddParameter("guard", LogicalType::INTEGER, Value::INTEGER(1));
	sig.AddParameter("noise", LogicalType::INTEGER, Value::INTEGER(9));
	loader.RegisterFunction(fun);
}

} // namespace duckdb
