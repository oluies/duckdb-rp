# rp: regular paving histograms for DuckDB

A DuckDB (v2.0.1) extension for the distributed adaptive multivariate histogram of
Sainudiin, Tucker & Wiklund, [*Scalable Multivariate Histograms*](https://arxiv.org/abs/2012.14847).
A histogram is a *statistical regular paving*: a root box split again and again at the midpoint of its
first widest side, each cell a node of a binary tree.

Every point is labelled once with its cell at a maximal depth D. The adaptive tree, its coarsening path
and the model selection are then derived from the aggregated `(label, count)` table without another
pass over the data, so DuckDB's parallel, spillable aggregation does the heavy work.

> **Status: work in progress.** Milestone M1 (`rp_cell`) is done. The rest of the API below is agreed
> and being built; see [NOTES.md](NOTES.md), Section 12.

## Status

| Milestone | Functions | State |
|---|---|---|
| M1 | `rp_cell` | done |
| M2 | `rp_histogram` aggregate, `rp_to_blob` / `rp_from_blob` (versioned binary format, FORMAT.md) | in progress |
| M3 | `rp_density`, `rp_leaves` | planned |
| M4 | `rp_coarsening_path`, `rp_select` (LOO-CV, penalised likelihood) | planned |
| M5 | `rp_merge_states`, `rp_histogram_stream`, benchmarks (1e6 to 1e8 points, d = 2 and 10) | planned |
| M6 | "explained" docs with a marimo notebook, Scala.js + Laminar playground on DuckDB-WASM | planned |

## Usage (available now)

A locally built extension is unsigned: start DuckDB with `-unsigned` (the CLI) or
`allow_unsigned_extensions = true` (clients), or use the `build/release/duckdb` shell, which has it built in.

```sql
LOAD 'build/release/extension/rp/rp.duckdb_extension';

-- The depth-D cell of a point in the root box [lo, hi], as a UHUGEINT label:
-- root = 1, left child 2n, right child 2n + 1; depth = index of the most significant bit.
SELECT rp_cell([1.0, 0.5], [0.0, 0.0], [2.0, 1.0], 3);   -- 13 = 0b1101: right, left, right
```

- Each split is at the midpoint of the box's **first widest** coordinate. A point with `x >= mid` goes
  right and `x < mid` goes left (the paper's convention, and SparksInTheDark's).
- The root box is closed `[lo, hi]`. A point outside it, or with a NaN or NULL coordinate, gives NULL.
- `0 <= D <= 127`: a label needs D + 1 bits of a UHUGEINT. A dimension mismatch, a bad box or D out of
  range is an error.
- `x`, `lo` and `hi` may be `DOUBLE[]`, `FLOAT[]` or fixed-size arrays.

## Planned API

```sql
rp_histogram(x DOUBLE[], lo DOUBLE[], hi DOUBLE[], D INTEGER,
             priority VARCHAR := 'seb', threshold DOUBLE := ...)      -- aggregate -> STRUCT
rp_leaves(h)            -> TABLE(label UHUGEINT, depth INT, count BIGINT, volume DOUBLE, density DOUBLE)
rp_density(h, x DOUBLE[]) -> DOUBLE
rp_coarsening_path(h, tau := 1.0) -> TABLE(step, n_leaves, loglik, penalty, loocv_score)
rp_select(h, method := 'loocv', tau := 1.0) -> STRUCT
rp_to_blob(h) / rp_from_blob(b) / rp_merge_states(a BLOB, b BLOB)
rp_histogram_stream(query, ...)  -- GROUP BY label in DuckDB (spillable) when distinct cells approach n
```

- **SEB** (statistically equivalent blocks): split a cell while `count > threshold` (default 10).
- **SPC** (support carving): split while `count > n/2` or `(1 - count/n) * vol / root_vol > threshold`
  (default 0.001).

The exact formulas, where each comes from, and where the paper and the reference code disagree are in
[NOTES.md](NOTES.md).

## Building and testing

DuckDB and extension-ci-tools are git submodules (DuckDB pinned at v2.0.1).

```sh
git clone --recurse-submodules https://github.com/oluies/duckdb-rp
GEN=ninja make release      # DuckDB + build/release/extension/rp/rp.duckdb_extension
make test                   # SQL logic tests (test/sql)
make test_core              # core tests under ASan/UBSan, no DuckDB needed
make test_threads           # core on 8 threads under ThreadSanitizer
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
