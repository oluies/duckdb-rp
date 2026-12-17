# rp: regular paving histograms for DuckDB

A DuckDB (v2.0.1) extension for the distributed adaptive multivariate histogram of
Sainudiin, Tucker & Wiklund, [*Scalable Multivariate Histograms*](https://arxiv.org/abs/2012.14847).
A histogram is a *statistical regular paving*: a root box split again and again at the midpoint of its
first widest side, each cell a node of a binary tree.

Every point is labelled once with its cell at a maximal depth D. The adaptive tree, its coarsening path
and the model selection are then derived from the aggregated `(label, count)` table without another
pass over the data, so DuckDB's parallel, spillable aggregation does the heavy work.

Docs: **https://oluies.github.io/duckdb-rp/** — with [rp explained](https://oluies.github.io/duckdb-rp/explained/)
(every formula, annotated), the [notebook](https://oluies.github.io/duckdb-rp/notebook/) that checks each formula
against the extension, and the [playground](https://oluies.github.io/duckdb-rp/demo/playground.html) (DuckDB-WASM).

## Functions

```sql
rp_cell(x DOUBLE[], lo DOUBLE[], hi DOUBLE[], D INTEGER) -> UHUGEINT          -- the depth-D cell of a point
rp_histogram(x, lo, hi, D, priority := 'seb', threshold := NULL)             -- aggregate -> histogram STRUCT
rp_histogram_stream(query, lo, hi, D, priority := ..., threshold := ...)     -- the same, counted by GROUP BY (spills)
rp_density(h, x DOUBLE[]) -> DOUBLE
rp_leaves(h) -> TABLE(label, depth, count, volume, density)
rp_coarsening_path(h, tau := 1.0) -> TABLE(step, n_leaves, loglik, penalty, loocv_score)
rp_select(h, method := 'loocv' | 'penalised', tau := 1.0) -> histogram STRUCT
rp_to_blob(h) -> BLOB, rp_from_blob(b) -> histogram STRUCT, rp_merge_states(a BLOB, b BLOB) -> BLOB
SET rp_max_cells = N                                                          -- cap distinct cells per aggregate state
```

```sql
LOAD 'build/release/extension/rp/rp.duckdb_extension';
SELECT rp_cell([1.0, 0.5], [0.0, 0.0], [2.0, 1.0], 3);                       -- 13 = 0b1101: right, left, right
CREATE TABLE h AS SELECT rp_histogram(x, [0, 0], [1, 1], 30, threshold := 20) AS h FROM points;
SELECT * FROM rp_leaves((SELECT h FROM h));
SELECT rp_density(rp_select(h), [0.3, 0.5]) FROM h;
```

A locally built extension is unsigned: start DuckDB with `-unsigned` (the CLI) or
`allow_unsigned_extensions = true` (clients), or use the `build/release/duckdb` shell.

- Splits at the midpoint of the **first widest** side; `x >= mid` goes right (the paper's and SparksInTheDark's
  convention). The root box `[lo, hi]` is closed; other points are `n_skipped`.
- **SEB** splits while `count > threshold` (default 10); **SPC** while `count > n/2` or
  `(1 - count/n) * vol / root_vol > threshold` (default 0.001). `D <= 127` (UHUGEINT labels).
- The STRUCT keeps the depth-D cells, so `rp_merge_states` is exact and the result is the same on any number of
  threads. `make compare_reference` runs the Scala/Spark reference next to rp: leaves, coarsening paths,
  log-likelihood and LOO-CV agree exactly.

The formulas, their sources, and where the paper and the reference disagree are in [NOTES.md](NOTES.md); the
binary format is in [FORMAT.md](FORMAT.md); benchmarks in [benchmark/README.md](benchmark/README.md).

## Building and testing

DuckDB and extension-ci-tools are git submodules (DuckDB pinned at v2.0.1).

```sh
git clone --recurse-submodules https://github.com/oluies/duckdb-rp
GEN=ninja make release      # DuckDB + build/release/extension/rp/rp.duckdb_extension
make test                   # SQL logic tests (test/sql)
make test_core              # core tests under ASan/UBSan, no DuckDB needed
make test_threads           # core on 8 threads under ThreadSanitizer
make test_interrupt         # long functions stop on con.interrupt() (uv, Python 3.15)
make test_leaks             # no memory leaks (LeakSanitizer on Linux, leaks on macOS)
make crap                   # CRAP < 10 per C++ function: lizard complexity x clang coverage of all tests
make notebook               # the marimo notebook, asserting every formula against the build
make compare_reference      # against the SparksInTheDark reference (sbt, Spark, Java 17; manual)
benchmark/run.sh            # 1e6..1e8 points, d = 2 and 10: wall time and peak memory
```

The extension is C++17 with no dependencies beyond DuckDB. `src/core` holds the algorithm and has no
DuckDB headers. `src/functions` registers on DuckDB's stable C API. `src/cpp` holds the C++ entry point
and the functions that need the C++ API. NOTES.md, Section 10 gives the reason for each.

## References

- R. Sainudiin, W. Tucker, T. Wiklund, *Scalable Multivariate Histograms*, arXiv:2012.14847 (2020).
- [distributed-histogram-trees](https://gitlab.com/tilowiklund/distributed-histogram-trees) (Wiklund,
  Scala/Spark, Apache-2.0): the original reference implementation.
- [SparksInTheDark](https://github.com/gallenaxel/SparksInTheDark) and
  [SparkDensityTree-examples](https://github.com/lamastex/SparkDensityTree-examples) (Apache-2.0): its
  maintained continuation and examples.
- Project layout after [duck-emeans](https://github.com/hugr-lab/duck-emeans) (MIT).

No code is copied from these projects. The algorithms are reimplemented from the paper and the
reference.

## License

Apache License 2.0; see [LICENSE](LICENSE) and [NOTICE](NOTICE).
