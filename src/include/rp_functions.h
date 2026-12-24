// Registrations on DuckDB's stable C API (src/functions). Each returns false if registration failed.
#pragma once

#include "duckdb.h"

bool rp_register_cell(duckdb_connection con);
bool rp_register_blob(duckdb_connection con);
bool rp_register_settings(duckdb_connection con);
bool rp_register_density(duckdb_connection con);
bool rp_register_leaves(duckdb_connection con);
bool rp_register_root_box(duckdb_connection con);
