#define DUCKDB_EXTENSION_MAIN

#include "rp_extension.hpp"
#include "duckdb.hpp"
#include "duckdb/common/exception.hpp"
#include "duckdb/function/scalar_function.hpp"
#include <duckdb/parser/parsed_data/create_scalar_function_info.hpp>


namespace duckdb {

inline void RpScalarFun(DataChunk &args, ExpressionState &state, Vector &result) {
	auto &name_vector = args.data[0];
	UnaryExecutor::Execute<string_t, string_t>(name_vector, result, args.size(), [&](string_t name) {
		return StringVector::AddString(result, "...........🦆 " + name.GetString());
	});
}

static void LoadInternal(ExtensionLoader &loader) {
	// Register a scalar function
	auto rp_scalar_function =
	    ScalarFunction("rp", {LogicalType::VARCHAR}, LogicalType::VARCHAR, RpScalarFun);

	loader.RegisterFunction(rp_scalar_function);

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
