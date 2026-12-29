// The entry point (C++ extension template, DuckDB v2.0.1). Functions that the stable C API can express are
// registered through duckdb.h on a connection to the loader's database: inside DuckDB a duckdb_connection
// is a Connection * (duckdb_connect in src/main/capi/v1/duckdb-c.cpp), the pattern duck-emeans uses.
// Functions that need the C++ API are registered here; NOTES.md, Section 10 gives the reason for each.
#define DUCKDB_EXTENSION_MAIN

#include "rp_extension.hpp"

#include "duckdb.h"
#include "duckdb.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/main/connection.hpp"
#include "duckdb/main/extension/extension_loader.hpp"
#include "rp_functions.h"

namespace duckdb {

static void LoadInternal(ExtensionLoader &loader) {
	Connection connection(loader.GetDatabaseInstance());
	auto con = reinterpret_cast<duckdb_connection>(&connection);
	if (!rp_register_settings(con) || !rp_register_cell(con) || !rp_register_blob(con) || !rp_register_density(con) ||
	    !rp_register_leaves(con) || !rp_register_root_box(con)) {
		throw InternalException("rp: failed to register the C-API functions");
	}
	RegisterHistogram(loader);
	RegisterSelect(loader);
	RegisterDistance(loader);
	RegisterDensityScan(loader);
	RegisterStream(loader);
	RegisterMacros(loader);
}

void RpExtension::Load(ExtensionLoader &loader) {
	LoadInternal(loader);
}

std::string RpExtension::Name() {
	return "rp";
}

std::string RpExtension::Version() const {
#ifdef EXT_VERSION_RP
	return EXT_VERSION_RP;
#else
	return "";
#endif
}

} // namespace duckdb

extern "C" {

DUCKDB_CPP_EXTENSION_ENTRY(rp, loader) {
	duckdb::LoadInternal(loader);
}
}
