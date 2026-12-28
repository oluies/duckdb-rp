---
title: Development
sidebar_position: 7
---

# Development

| Command | What it does |
|---|---|
| `GEN=ninja make release` | DuckDB v2.0.1 and `build/release/extension/rp/rp.duckdb_extension` |
| `make test` | SQL logic tests (`test/sql`) |
| `make test_core` | the core (`src/core`, no DuckDB) under AddressSanitizer and UndefinedBehaviorSanitizer |
| `make test_threads` | the core on 8 threads under ThreadSanitizer |
| `make test_interrupt` | `rp_histogram`, `rp_select`, `rp_histogram_stream` stop on `con.interrupt()` |
| `make test_leaks` | no memory leaks over every function, its errors and an interrupted stream (LeakSanitizer on Linux, `leaks` on macOS) |
| `make crap` | CRAP < 10 for every C++ function, complexity from lizard times coverage from clang |
| `make vectors` | rp against SparkDensityTree v0.2.0's shared test vectors: `rp_cell`, `rp_root_box` and the SEB tree |
| `make compare_reference` | rp against the SparksInTheDark reference (Spark), exact; `RP_REFERENCE=sdt` against SparkDensityTree v0.2.0, with `rp_l1_distance` against its L1 evaluator |
| `make notebook` | runs the marimo notebook against the build and exports HTML |
| `make anomaly` | runs the anomaly detection notebook against the build and exports HTML |
| `make odds_data` | downloads the 14 ODDS datasets for the anomaly notebook's real-data section |
| `make provenance` | weight provenance: which layers of DialoGPT-small and DistilGPT2 come from GPT-2, by hashes, correlation and rp's dependence (downloads 1.25 GB; the Pages workflow publishes it at [/provenance/](https://oluies.github.io/duckdb-rp/provenance/)) |

Layers: `src/core` is the algorithm, C++17 without DuckDB headers. `src/functions` registers on DuckDB's stable
C API. `src/cpp` holds the C++ entry point and the functions that need the C++ API (named parameters, aggregate
bind, interrupts, running a query, table macros). `NOTES.md` gives the reason for each.
