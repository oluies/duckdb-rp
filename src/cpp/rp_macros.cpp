// Table functions that take a histogram, as table macros over C-API scalars that return lists.
//
// C++ API (NOTES.md, Section 10): DuckDB 2.0 rejects subqueries as table function arguments ("Table function
// cannot contain subqueries") and the C API has no in-out (LATERAL) table functions, so a C-API table function
// could take neither rp_leaves((SELECT h FROM t)) nor FROM t, rp_leaves(t.h). A table macro is inlined as a
// subquery and takes both; the C API cannot register macros.
#include "duckdb.hpp"
#include "duckdb/catalog/default/default_table_functions.hpp"
#include "duckdb/main/extension/extension_loader.hpp"
#include "rp_extension.hpp"

namespace duckdb {

static const DefaultTableMacro RP_TABLE_MACROS[] = {{DEFAULT_SCHEMA,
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
	for (idx_t i = 0; RP_TABLE_MACROS[i].name; i++) {
		auto info = DefaultTableFunctionGenerator::CreateTableMacroInfo(RP_TABLE_MACROS[i]);
		loader.RegisterFunction(*info);
	}
}

} // namespace duckdb
