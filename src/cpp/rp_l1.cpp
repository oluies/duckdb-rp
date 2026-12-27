// rp_l1_distance(a, b, at := 'finer') -> DOUBLE, and rp_l1_parts_list(a, b, at) -> LIST(STRUCT(label, depth,
// volume, density_a, density_b, contribution, remainder)), the list behind the table macro rp_l1_parts
// (NOTES.md, Section 16).
//
// C++ API (NOTES.md, Section 10): `at` is a named parameter with a default (FunctionSignature). The histograms
// are read by the C-API codec (rp_struct.hpp), tree only: the distance reads no cells.
#include "duckdb.h"
#include "duckdb.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/common/vector/list_vector.hpp"
#include "duckdb/common/vector/struct_vector.hpp"
#include "duckdb/function/scalar_function.hpp"
#include "duckdb/main/extension/extension_loader.hpp"
#include "rp_distance.hpp"
#include "rp_extension.hpp"
#include "rp_struct.hpp"

namespace duckdb {

namespace {

LogicalType PartsListType() {
	child_list_t<LogicalType> members {{"label", LogicalType::UHUGEINT},   {"depth", LogicalType::INTEGER},
	                                   {"volume", LogicalType::DOUBLE},    {"density_a", LogicalType::DOUBLE},
	                                   {"density_b", LogicalType::DOUBLE}, {"contribution", LogicalType::DOUBLE},
	                                   {"remainder", LogicalType::BOOLEAN}};
	return LogicalType::LIST(LogicalType::STRUCT(members));
}

duckdb_vector C(Vector &v) {
	return reinterpret_cast<duckdb_vector>(&v);
}

//! `who` is the SQL function, named in the errors.
rp::L1At At(Vector &at, idx_t row, const string &who) {
	if (FlatVector::IsNull(at, row)) {
		throw InvalidInputException(who + ": at must not be NULL");
	}
	try {
		return rp::ParseL1At(FlatVector::GetData<string_t>(at)[row].GetString(), who);
	} catch (const rp::Error &e) {
		throw InvalidInputException(e.what());
	}
}

//! Both histograms at `row` (tree only) and `at`, or false when the result is NULL: either histogram is NULL, or
//! either has n = 0 (no density). A NULL histogram gives NULL before `at` is read, as rp_select reads its options
//! only for a histogram; different root boxes are an error even when one histogram is empty, as rp_merge_states.
bool ReadRow(DataChunk &args, idx_t row, const string &who, rp::Histogram &a, rp::Histogram &b, rp::L1At &at) {
	if (FlatVector::IsNull(args.data[0], row) || FlatVector::IsNull(args.data[1], row)) {
		return false;
	}
	try {
		a = rp_read_histogram_tree(C(args.data[0]), row);
		b = rp_read_histogram_tree(C(args.data[1]), row);
	} catch (const rp::Error &e) {
		throw InvalidInputException(e.what());
	}
	if (!a.paving.SameBox(b.paving)) {
		throw InvalidInputException(who + ": the histograms must have the same root box (dim, lo and hi)");
	}
	at = At(args.data[2], row, who);
	return a.n > 0 && b.n > 0;
}

void DistanceFunction(DataChunk &args, ExpressionState &, Vector &result) {
	args.Flatten();
	result.SetVectorType(VectorType::FLAT_VECTOR);
	auto out = FlatVector::GetDataMutable<double>(result);
	for (idx_t row = 0; row < args.size(); row++) {
		rp::Histogram a, b;
		rp::L1At at = rp::L1At::FINER; // read by ReadRow
		if (!ReadRow(args, row, "rp_l1_distance", a, b, at)) {
			FlatVector::SetNull(result, row, true);
			continue;
		}
		try {
			out[row] = rp::L1Distance(a, b, at);
		} catch (const rp::Error &e) {
			throw InvalidInputException(e.what());
		}
	}
}

void WriteParts(Vector &result, idx_t row, const std::vector<rp::L1Piece> &parts) {
	const idx_t offset = ListVector::GetListSize(result);
	ListVector::Reserve(result, offset + parts.size());
	auto &fields = StructVector::GetEntries(ListVector::GetChildMutable(result));
	auto label = FlatVector::GetDataMutable<uhugeint_t>(fields[0]);
	auto depth = FlatVector::GetDataMutable<int32_t>(fields[1]);
	auto volume = FlatVector::GetDataMutable<double>(fields[2]);
	auto density_a = FlatVector::GetDataMutable<double>(fields[3]);
	auto density_b = FlatVector::GetDataMutable<double>(fields[4]);
	auto contribution = FlatVector::GetDataMutable<double>(fields[5]);
	auto remainder = FlatVector::GetDataMutable<bool>(fields[6]);
	for (idx_t i = 0; i < parts.size(); i++) {
		const auto &p = parts[i];
		label[offset + i] = uhugeint_t(p.label.hi, p.label.lo);
		depth[offset + i] = p.depth;
		volume[offset + i] = p.volume;
		density_a[offset + i] = p.density_a;
		density_b[offset + i] = p.density_b;
		contribution[offset + i] = p.contribution;
		remainder[offset + i] = p.remainder;
	}
	FlatVector::GetDataMutable<list_entry_t>(result)[row] = list_entry_t(offset, parts.size());
	ListVector::SetListSize(result, offset + parts.size());
}

void PartsFunction(DataChunk &args, ExpressionState &, Vector &result) {
	args.Flatten();
	result.SetVectorType(VectorType::FLAT_VECTOR);
	for (idx_t row = 0; row < args.size(); row++) {
		rp::Histogram a, b;
		rp::L1At at = rp::L1At::FINER;                      // read by ReadRow
		if (!ReadRow(args, row, "rp_l1_parts", a, b, at)) { // an empty list entry keeps later offsets consistent
			FlatVector::GetDataMutable<list_entry_t>(result)[row] = list_entry_t(ListVector::GetListSize(result), 0);
			FlatVector::SetNull(result, row, true);
			continue;
		}
		try {
			WriteParts(result, row, rp::L1Parts(a, b, at));
		} catch (const rp::Error &e) {
			throw InvalidInputException(e.what());
		}
	}
}

} // namespace

void RegisterDistance(ExtensionLoader &loader) {
	const auto hist = HistogramLogicalType();
	ScalarFunction distance("rp_l1_distance", {hist, hist}, LogicalType::DOUBLE, DistanceFunction);
	distance.SetNullHandling(FunctionNullHandling::SPECIAL_HANDLING);
	distance.SetFallible(); // throws on different boxes, a malformed histogram or a bad `at`
	auto &sig = distance.GetSignature();
	sig.GetParameter(0).SetName("a");
	sig.GetParameter(1).SetName("b");
	sig.AddParameter("at", LogicalType::VARCHAR, Value("finer"));
	loader.RegisterFunction(distance);

	ScalarFunction parts("rp_l1_parts_list", {hist, hist, LogicalType::VARCHAR}, PartsListType(), PartsFunction);
	parts.SetNullHandling(FunctionNullHandling::SPECIAL_HANDLING);
	parts.SetFallible();
	loader.RegisterFunction(parts);
}

} // namespace duckdb
