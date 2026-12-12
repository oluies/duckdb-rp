// Registrations on DuckDB's stable C API (src/functions). Each returns false if registration failed.
#pragma once

#include "duckdb.h"

bool rp_register_cell(duckdb_connection con);
