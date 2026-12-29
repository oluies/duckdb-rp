#pragma once

#include "duckdb.hpp"

namespace duckdb {

class RpExtension : public Extension {
public:
	void Load(ExtensionLoader &db) override;
	std::string Name() override;
	std::string Version() const override;
};

//! C++-API registrations (src/cpp); NOTES.md, Section 10 gives the reason for each.
void RegisterDensityScan(ExtensionLoader &loader);
void RegisterDistance(ExtensionLoader &loader);
void RegisterHistogram(ExtensionLoader &loader);
void RegisterMacros(ExtensionLoader &loader);
void RegisterSelect(ExtensionLoader &loader);
void RegisterStream(ExtensionLoader &loader);

//! The histogram STRUCT type (rp_struct.hpp) as a LogicalType.
LogicalType HistogramLogicalType();

} // namespace duckdb
