// Settings, registered on DuckDB's stable C API (duckdb_register_config_option).
#include "duckdb.h"
#include "rp_functions.h"

bool rp_register_settings(duckdb_connection con) {
	duckdb_config_option opt = duckdb_create_config_option();
	duckdb_config_option_set_name(opt, "rp_max_cells");
	duckdb_logical_type type = duckdb_create_logical_type(DUCKDB_TYPE_UBIGINT);
	duckdb_config_option_set_type(opt, type);
	duckdb_destroy_logical_type(&type);
	duckdb_value def = duckdb_create_uint64(0);
	duckdb_config_option_set_default_value(opt, def);
	duckdb_destroy_value(&def);
	duckdb_config_option_set_description(
	    opt, "Largest number of distinct depth-D cells one rp_histogram state may hold (0 = no limit); above it the "
	         "query fails, suggesting rp_histogram_stream or a smaller D");
	const bool ok = duckdb_register_config_option(con, opt) == DuckDBSuccess;
	duckdb_destroy_config_option(&opt);
	return ok;
}
