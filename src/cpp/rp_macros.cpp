// Table functions that take a histogram, as table macros over C-API scalars that return lists.
//
// C++ API (NOTES.md, Section 10): DuckDB 2.0 rejects subqueries as table function arguments ("Table function
// cannot contain subqueries") and the C API has no in-out (LATERAL) table functions, so a C-API table function
// could take neither rp_leaves((SELECT h FROM t)) nor FROM t, rp_leaves(t.h). A table macro is inlined as a
// subquery and takes both; the C API cannot register macros.
#include "duckdb.hpp"
#include "duckdb/catalog/default/default_functions.hpp"
#include "duckdb/catalog/default/default_table_functions.hpp"
#include "duckdb/function/function_binder.hpp"
#include "duckdb/main/extension/extension_loader.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "rp_extension.hpp"

namespace duckdb {

namespace {

LogicalType RuleType() {
	return LogicalType::LIST(LogicalType::STRUCT({{"label", LogicalType::UHUGEINT}, {"axis", LogicalType::UTINYINT}}));
}

void RuleOfFunction(DataChunk &, ExpressionState &, Vector &) {
	throw InternalException("rp_rule_of is replaced when it is bound");
}

//! rp_rule_of(h): h.rule, or a NULL rule when h's STRUCT has no rule field (a histogram stored before axis rules,
//! whose type has ten fields). Resolved from h's type when bound, so h.rule never fails to bind; h itself is moved
//! into struct_extract, so a scalar subquery for h is not copied.
unique_ptr<Expression> BindRuleOf(FunctionBindExpressionInput &input) {
	auto &h = input.children[0];
	const auto &type = h->GetReturnType();
	if (type.id() == LogicalTypeId::UNKNOWN) {
		throw ParameterNotResolvedException();
	}
	bool has_rule = false;
	if (type.id() == LogicalTypeId::STRUCT) {
		for (const auto &child : StructType::GetChildTypes(type)) {
			has_rule = has_rule || StringUtil::CIEquals(child.first.GetIdentifierName(), "rule");
		}
	} else if (type.id() != LogicalTypeId::SQLNULL) {
		throw BinderException("rp_rule_of: h must be a histogram STRUCT, not %s", type.ToString());
	}
	if (!has_rule) {
		return make_uniq<BoundConstantExpression>(Value(RuleType()));
	}
	FunctionBinder binder(input.context);
	ErrorData error;
	vector<unique_ptr<Expression>> children;
	children.push_back(std::move(h));
	children.push_back(make_uniq<BoundConstantExpression>(Value("rule")));
	auto rule = binder.BindScalarFunction(Identifier::DefaultSchema(), "struct_extract", std::move(children), error);
	if (!rule) {
		error.Throw();
	}
	return BoundCastExpression::AddCastToType(input.context, std::move(rule), RuleType());
}

} // namespace

// rp_density(h, x) reads h field by field, so DuckDB's projection pushdown keeps the cells (millions, never read
// by rp_density) out of the cross product or scalar subquery that brings h to the rows: the join re-reads its
// one-row side for every chunk of rows, all of it. At 10^7 points and 1.4 million leaves rp_density over a joined
// histogram took 32.6-41.1 s with the cells and 10.7-13.9 s without (benchmark/HISTORY.md). Testing `h IS NULL`
// reads the whole STRUCT and undoes the pruning, so a NULL h is seen as all fields NULL (rp_density_tree). A scalar
// subquery for h is planned once, as a CTE, whose fields are joined in one by one. A computed h (rp_select(h)) is
// pasted ten times; DuckDB merges the copies only in a projection, not in WHERE or TRY (website/docs/functions.md).
// The rule goes through rp_rule_of, which binds to NULL for a STRUCT stored before axis rules (no rule field).
static const DefaultMacro RP_SCALAR_MACROS[] = {
    {DEFAULT_SCHEMA, "rp_density",
     "(h, x) AS rp_density_tree({'dim': h.dim, 'max_depth': h.max_depth, 'lo': h.lo, 'hi': h.hi, "
     "'priority': h.priority, 'threshold': h.threshold, 'n': h.n, 'n_skipped': h.n_skipped, "
     "'cells': NULL::STRUCT(label UHUGEINT, count BIGINT)[], 'leaves': h.leaves, 'rule': rp_rule_of(h)}, x)"},
    // the leaves at depth D that the split rule would still split, had the depth allowed it: rp keeps them as
    // leaves without a word, where SparkDensityTree v0.2.0 throws (its CHANGES-2026, fix 6; NOTES.md, Section 15)
    {DEFAULT_SCHEMA, "rp_overfull",
     "(h) AS len([l FOR l IN h.leaves IF l.depth = h.max_depth AND CASE h.priority WHEN 'seb' THEN "
     "l.count > h.threshold ELSE l.count > h.n - l.count OR (1 - l.count / h.n) * pow(2, -l.depth) > h.threshold "
     "END])"},
    {nullptr, nullptr, nullptr}};

static const DefaultTableMacro RP_TABLE_MACROS[] = {
    {DEFAULT_SCHEMA,
     "rp_leaves",
     {"h", nullptr},
     {{nullptr, nullptr}},
     "SELECT unnest(rp_leaf_list(h), recursive := true)"},
    {DEFAULT_SCHEMA,
     "rp_coarsening_path",
     {"h", nullptr},
     {{"tau", "1.0"}, {nullptr, nullptr}},
     "SELECT unnest(rp_path_list(h, tau), recursive := true)"},
    {DEFAULT_SCHEMA,
     "rp_l1_parts",
     {"a", "b", nullptr},
     {{"at", "'finer'"}, {nullptr, nullptr}},
     "SELECT unnest(rp_l1_parts_list(a, b, \"at\"), recursive := true)"},
    {nullptr, nullptr, {nullptr}, {{nullptr, nullptr}}, nullptr}};

void RegisterMacros(ExtensionLoader &loader) {
	ScalarFunction rule_of("rp_rule_of", {LogicalType::ANY}, RuleType(), RuleOfFunction);
	rule_of.SetNullHandling(FunctionNullHandling::SPECIAL_HANDLING);
	rule_of.SetBindExpressionCallback(BindRuleOf);
	loader.RegisterFunction(rule_of);
	for (idx_t i = 0; RP_SCALAR_MACROS[i].name; i++) {
		auto info = DefaultFunctionGenerator::CreateInternalMacroInfo(RP_SCALAR_MACROS[i]);
		loader.RegisterFunction(*info);
	}
	for (idx_t i = 0; RP_TABLE_MACROS[i].name; i++) {
		auto info = DefaultTableFunctionGenerator::CreateTableMacroInfo(RP_TABLE_MACROS[i]);
		loader.RegisterFunction(*info);
	}
}

} // namespace duckdb
