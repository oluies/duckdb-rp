// rp_select(h, method := 'loocv', tau := 1.0) -> histogram STRUCT, and rp_path_list(h, tau) ->
// LIST(STRUCT(step, n_leaves, loglik, penalty, loocv_score)), the list behind the table macro rp_coarsening_path.
//
// C++ API (NOTES.md, Section 10): the coarsening loop asks ClientContext::IsInterrupted once per merge, which the
// C API cannot; rp_select's method and tau are named parameters with defaults (FunctionSignature). The histogram
// STRUCT is still read and written by the C-API codec (rp_struct.hpp).
#include "duckdb.h"
#include "duckdb.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/vector/list_vector.hpp"
#include "duckdb/common/vector/struct_vector.hpp"
#include "duckdb/function/scalar_function.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/main/extension/extension_loader.hpp"
#include "rp_coarsen.hpp"
#include "rp_mde.hpp"
#include "rp_extension.hpp"
#include "rp_struct.hpp"

namespace duckdb {

namespace {

LogicalType PathListType() {
	child_list_t<LogicalType> members {{"step", LogicalType::BIGINT},
	                                   {"n_leaves", LogicalType::BIGINT},
	                                   {"loglik", LogicalType::DOUBLE},
	                                   {"penalty", LogicalType::DOUBLE},
	                                   {"loocv_score", LogicalType::DOUBLE}};
	return LogicalType::LIST(LogicalType::STRUCT(members));
}

duckdb_vector C(Vector &v) {
	return reinterpret_cast<duckdb_vector>(&v);
}

//! The coarsening path of the histogram at `row`, stopping when the query is interrupted.
vector<rp::PathStep> Path(ExpressionState &state, const rp::Histogram &h, double tau) {
	auto &context = state.GetContext();
	rp::Interrupted interrupted = [&context]() {
		return context.IsInterrupted();
	};
	try {
		auto path = rp::CoarseningPath(h, tau, interrupted);
		return vector<rp::PathStep>(path.begin(), path.end());
	} catch (const rp::InterruptedError &) {
		throw InterruptException();
	}
}

//! A NULL list or histogram row: empty list entry (keeps later offsets consistent), row invalid.
void WriteNullList(Vector &result, idx_t row) {
	auto entries = FlatVector::GetDataMutable<list_entry_t>(result);
	entries[row] = list_entry_t(ListVector::GetListSize(result), 0);
	FlatVector::SetNull(result, row, true);
}

void WritePath(Vector &result, idx_t row, const vector<rp::PathStep> &path) {
	const idx_t offset = ListVector::GetListSize(result);
	ListVector::Reserve(result, offset + path.size());
	auto &fields = StructVector::GetEntries(ListVector::GetChildMutable(result));
	auto step = FlatVector::GetDataMutable<int64_t>(fields[0]);
	auto n_leaves = FlatVector::GetDataMutable<int64_t>(fields[1]);
	auto loglik = FlatVector::GetDataMutable<double>(fields[2]);
	auto penalty = FlatVector::GetDataMutable<double>(fields[3]);
	auto loocv = FlatVector::GetDataMutable<double>(fields[4]);
	for (idx_t i = 0; i < path.size(); i++) {
		const auto &s = path[i];
		step[offset + i] = s.step;
		n_leaves[offset + i] = s.n_leaves;
		loglik[offset + i] = s.loglik;
		penalty[offset + i] = s.penalty;
		loocv[offset + i] = s.loocv;
		if (std::isnan(s.loocv)) {
			FlatVector::SetNull(fields[4], offset + i, true);
		}
	}
	FlatVector::GetDataMutable<list_entry_t>(result)[row] = list_entry_t(offset, path.size());
	ListVector::SetListSize(result, offset + path.size());
}

//! Reads the histogram at `row` (args flattened); converts core errors to InvalidInputException.
rp::Histogram ReadHistogram(Vector &h, idx_t row) {
	try {
		return rp_read_histogram(C(h), row);
	} catch (const rp::Error &e) {
		throw InvalidInputException(e.what());
	}
}

double Tau(Vector &tau, idx_t row) {
	if (FlatVector::IsNull(tau, row)) {
		throw InvalidInputException("rp: tau must not be NULL");
	}
	return FlatVector::GetData<double>(tau)[row];
}

void PathListFunction(DataChunk &args, ExpressionState &state, Vector &result) {
	args.Flatten();
	result.SetVectorType(VectorType::FLAT_VECTOR);
	for (idx_t row = 0; row < args.size(); row++) {
		if (FlatVector::IsNull(args.data[0], row)) {
			WriteNullList(result, row);
			continue;
		}
		try {
			WritePath(result, row, Path(state, ReadHistogram(args.data[0], row), Tau(args.data[1], row)));
		} catch (const rp::Error &e) {
			throw InvalidInputException(e.what());
		}
	}
}

rp::Histogram Select(ExpressionState &state, const rp::Histogram &h, const string &method, double tau) {
	try {
		auto &context = state.GetContext();
		rp::Interrupted interrupted = [&context]() {
			return context.IsInterrupted();
		};
		return rp::SelectHistogram(h, rp::ParseSelectMethod(method), tau, interrupted);
	} catch (const rp::InterruptedError &) {
		throw InterruptException();
	} catch (const rp::Error &e) {
		throw InvalidInputException(e.what());
	}
}

//! The validation histogram for 'mde': on h's root box and depth, with its cells (their counts are the empirical
//! measure); its points outside the box count in the denominator, as SparkDensityTree's getMDE counts them.
rp::Validation ValidationOf(const rp::Histogram &h, Vector &hv, idx_t row) {
	if (FlatVector::IsNull(hv, row)) {
		throw InvalidInputException(
		    "rp_select: method 'mde' or 'mde_exact' needs validation := a histogram of the validation points");
	}
	if (!h.rule.empty()) { // the validation cells are rho_0's depth-D cells, not boxes of h's rule
		throw InvalidInputException("rp_select: method 'mde' or 'mde_exact' needs a histogram made with axes := "
		                            "'widest'");
	}
	const auto v = ReadHistogram(hv, row);
	if (v.paving.d != h.paving.d || v.paving.depth != h.paving.depth || v.paving.lo != h.paving.lo ||
	    v.paving.hi != h.paving.hi) {
		throw InvalidInputException("rp_select: the validation histogram must have h's root box and depth D");
	}
	if (!v.has_cells) {
		throw InvalidInputException("rp_select: the validation histogram needs its cells (keep_cells := true)");
	}
	rp::Validation out;
	out.cells = v.cells;
	out.n = v.n + v.skipped;
	return out;
}

rp::Histogram SelectMde(ExpressionState &state, const rp::Histogram &h, const rp::Validation &v, int k, double tau) {
	try {
		auto &context = state.GetContext();
		rp::Interrupted interrupted = [&context]() {
			return context.IsInterrupted();
		};
		const auto path = rp::CoarseningPath(h, tau, interrupted);
		rp::Histogram out = h; // the chosen state, its replay interruptible as well
		out.leaves = rp::LeavesAt(h, path, {rp::SelectMde(h, path, v, k, interrupted).step}, interrupted)[0];
		return out;
	} catch (const rp::InterruptedError &) {
		throw InterruptException();
	} catch (const rp::Error &e) {
		throw InvalidInputException(e.what());
	}
}

bool IsMde(const string &method) {
	return StringUtil::CIEquals(method, "mde");
}

bool IsMdeExact(const string &method) {
	return StringUtil::CIEquals(method, "mde_exact");
}

rp::Histogram SelectMdeExact(ExpressionState &state, const rp::Histogram &h, const rp::Validation &v,
                             const rp::MdeExactParams &params) {
	try {
		auto &context = state.GetContext();
		rp::Interrupted interrupted = [&context]() {
			return context.IsInterrupted();
		};
		rp::Histogram out = h;
		out.leaves = rp::SelectMdeExact(h, v, params, interrupted).leaves;
		return out;
	} catch (const rp::InterruptedError &) {
		throw InterruptException();
	} catch (const rp::Error &e) {
		throw InvalidInputException(e.what());
	}
}

//! A DOUBLE argument at `row`, or `fallback` when NULL.
double DoubleOr(Vector &v, idx_t row, double fallback) {
	return FlatVector::IsNull(v, row) ? fallback : FlatVector::GetData<double>(v)[row];
}

void SelectFunction(DataChunk &args, ExpressionState &state, Vector &result) {
	args.Flatten();
	result.SetVectorType(VectorType::FLAT_VECTOR);
	for (idx_t row = 0; row < args.size(); row++) {
		if (FlatVector::IsNull(args.data[0], row)) {
			rp_write_histogram_null(C(result), row);
			continue;
		}
		if (FlatVector::IsNull(args.data[1], row)) {
			throw InvalidInputException("rp_select: method must not be NULL");
		}
		const string method = FlatVector::GetData<string_t>(args.data[1])[row].GetString();
		const auto h = ReadHistogram(args.data[0], row);
		// k NULL: the method's default (getMDE's 10, the exact search's 16)
		const bool k_null = FlatVector::IsNull(args.data[4], row);
		const int k = k_null ? 0 : FlatVector::GetData<int32_t>(args.data[4])[row];
		if (IsMde(method)) {
			const auto v = ValidationOf(h, args.data[3], row);
			rp_write_histogram(C(result), row, SelectMde(state, h, v, k_null ? 10 : k, Tau(args.data[2], row)));
			continue;
		}
		if (IsMdeExact(method)) {
			rp::MdeExactParams params;
			params.k = k_null ? params.k : k;
			params.xi = DoubleOr(args.data[5], row, params.xi);
			params.eps0 = DoubleOr(args.data[6], row, params.eps0);
			const auto v = ValidationOf(h, args.data[3], row);
			rp_write_histogram(C(result), row, SelectMdeExact(state, h, v, params));
			continue;
		}
		rp_write_histogram(C(result), row, Select(state, h, method, Tau(args.data[2], row)));
	}
}

} // namespace

void RegisterSelect(ExtensionLoader &loader) {
	const auto hist = HistogramLogicalType();
	ScalarFunction path("rp_path_list", {hist, LogicalType::DOUBLE}, PathListType(), PathListFunction);
	path.SetNullHandling(FunctionNullHandling::SPECIAL_HANDLING);
	path.SetFallible(); // throws on a malformed histogram or bad tau
	loader.RegisterFunction(path);

	ScalarFunction select("rp_select", {hist}, hist, SelectFunction);
	select.SetNullHandling(FunctionNullHandling::SPECIAL_HANDLING);
	select.SetFallible();
	auto &sig = select.GetSignature();
	sig.GetParameter(0).SetName("h");
	sig.AddParameter("method", LogicalType::VARCHAR, Value("loocv"));
	sig.AddParameter("tau", LogicalType::DOUBLE, Value::DOUBLE(1.0));
	sig.AddParameter("validation", hist, Value(hist)); // for method 'mde': a histogram of the validation points
	sig.AddParameter("k", LogicalType::INTEGER, Value(LogicalType::INTEGER)); // NULL: the method's default
	sig.AddParameter("xi", LogicalType::DOUBLE, Value::DOUBLE(0.1));          // 'mde_exact': the settling test's xi
	sig.AddParameter("eps0", LogicalType::DOUBLE, Value::DOUBLE(0.001));      // and eps0
	loader.RegisterFunction(select);
}

} // namespace duckdb
