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
against the extension, the [anomaly detection](https://oluies.github.io/duckdb-rp/anomaly/) and
[weight provenance](https://oluies.github.io/duckdb-rp/provenance/) notebooks, rendered, and the
[playground](https://oluies.github.io/duckdb-rp/demo/playground.html) (DuckDB-WASM).

## Functions

```sql
rp_cell(x DOUBLE[], lo DOUBLE[], hi DOUBLE[], D INTEGER) -> UHUGEINT          -- the depth-D cell of a point
rp_root_box(mins DOUBLE[], maxs DOUBLE[] [, 'R' | 'centred'])                -- the power-of-two root box of a hull
rp_histogram(x, lo, hi, D, priority := 'seb', threshold := NULL,             -- aggregate -> histogram STRUCT
             keep_cells := true,                                             -- false: the tree alone, less memory
             axes := 'widest', guard := 1, noise := 9)                       -- 'data': the data choose split axes
rp_histogram_stream(query, lo, hi, D, priority := ..., threshold := ...,     -- the same, counted by GROUP BY (spills)
                    keep_cells := ...)
rp_density(h, x DOUBLE[]) -> DOUBLE
rp_density_scan((SELECT ... FROM points), 'SELECT h FROM hist', x := 'x')    -- the rows and their density, h read once
rp_leaves(h) -> TABLE(label, depth, count, volume, density)
rp_overfull(h) -> BIGINT                                                      -- leaves at depth D the rule would still split
rp_coarsening_path(h, tau := 1.0) -> TABLE(step, n_leaves, loglik, penalty, loocv_score)
rp_select(h, method := 'loocv' | 'penalised' | 'mde' | 'mde_exact',          -- 'mde', 'mde_exact': validation :=
          tau := 1.0, validation := NULL, k := NULL) -> histogram STRUCT       -- a histogram of held-out points
rp_l1_distance(a, b, at := 'finer' | 'coarser') -> DOUBLE                   -- the L1 distance of two densities
rp_l1_parts(a, b, at := ...) -> TABLE(label, depth, volume, density_a, density_b, contribution, remainder)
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
- `rp_histogram` counts its states in DuckDB's buffer pool (`duckdb_memory()`, tag `EXTENSION`) and stops at
  `memory_limit` with an error naming `rp_histogram_stream`, which spills, instead of growing past it.
- `keep_cells := false` leaves the cells out (`cells` is NULL). Densities, leaves, the coarsening path and the
  selection are the same; storing with `rp_to_blob`, and so merging, needs the cells and fails.
- `axes := 'data'` lets the data choose each node's split axis (an axis-rule paving, NOTES.md Section 21, checked
  against SparkDensityTree v0.2.0's `AxisRule` on 60 cases): cuts go to the columns with structure, not in turn
  through noise columns. The rule is stored in the STRUCT's `rule` field; SEB only, no cells, no merging.

The formulas, their sources, and where the paper and the reference disagree are in [NOTES.md](NOTES.md); the
binary format is in [FORMAT.md](FORMAT.md); benchmarks in [benchmark/README.md](benchmark/README.md), and the
changes that moved performance, with their numbers, in [benchmark/HISTORY.md](benchmark/HISTORY.md).

## Notebooks

Four [marimo](https://marimo.io) notebooks in `notebooks/` run against the build.

`rp_explained.py` recomputes every formula in Python and asserts it against the extension. CI runs it
(`make notebook`), and the docs site publishes it.

`anomaly_detection.py` scores rows by their rp density and compares that with k-means and Isolation Forest from 2
to 50 dimensions, with PCA first, and on 14 ODDS datasets (`make odds_data` downloads them), where an ensemble of
small rp histograms joins the comparison; its assertions check the main results (`make anomaly`, in CI without
the ODDS datasets, and on the [docs site](https://oluies.github.io/duckdb-rp/anomaly-detection/)).

`weight_provenance.py` finds which layers of an open-weights model come from another's: hashes for exact copies,
correlation for linear ones, and rp's dependence between the two layers' weights for any copy that keeps their
order. DialoGPT-small's twelve layers match GPT-2's one for one, and DistilGPT2's six come from GPT-2's layers 0, 2,
4, 7, 9 and 11 (`make provenance` downloads 1.25 GB of pinned, checksummed weights; the docs site publishes
it, [rendered](https://oluies.github.io/duckdb-rp/provenance/)).

`sparkdensitytree_examples.py` runs the [SparkDensityTree-examples](https://github.com/lamastex/SparkDensityTree-examples/tree/main/notebooks)
notebooks on rp with their settings and puts the results they printed next to rp's (`make examples`, about 3
minutes at 10⁷ points per example; `RP_EXAMPLES_N=1000000` runs a smaller version). Those notebooks choose the
final histogram by minimum distance estimate (MDE, the reference's `getMDE`). rp has it as
`rp_select(h, method := 'mde', validation := ...)`; the notebook keeps its own SQL and Python port as an
independent check (it asserts both choose the same state) and for the step-by-step trace. rp's LOO-CV
`rp_select` runs next to it. Their pictures, a 1D histogram and four slices of a 10D estimate, are shown beside
the same pictures of rp's estimates.

Where the runs have the same size, 10⁷ points, the results agree:

| | SparkDensityTree-examples | rp |
|---|---|---|
| Introduction, 5D normal: depth, finest leaves at count limit 400 | 55, 38,229 | 55, 38,287 |
| Introduction: MDE | the finest histogram, with a warning | the same |
| normal-mde, 1D normal: depth, finest leaves at count limit 1000 | 21, 15,318 | 21, 15,320 |

Over five seeds rp gives 38,289 to 38,328 and 15,307 to 15,335 leaves. The four "1TB" notebooks use 8.75·10⁹ to
4.375·10¹⁰ points on a Databricks cluster. The notebook runs them at 10⁷ points with the count limit scaled down
by the same factor. That keeps the size of the finest tree (628,034 leaves against their 623,746 for the 2D
mixture) but not the accuracy of each leaf, so their MDE choices and L1 errors are not comparable with rp's.

Four of the examples also ran at full size (`make examples_fullsize`, about 1 h 15 min): uniform-mde at 10⁸
points, and Uniform10D-1TB, Uniform2D-1TB and 2D-LineMixtures-1TB at the size of the original 1 TB runs
(8.75·10⁹ training and 3.75·10⁹ validation points in 10D, 4.375·10¹⁰ and 1.875·10¹⁰ in 2D). The points are
generated in SQL and streamed into `rp_histogram`, so none is stored. It counts them in a dense array at the 1 TB
runs' depths (20 and 23), and in flat tables merged in parallel at uniform-mde's depth 54.

| | SparkDensityTree-examples | rp |
|---|---|---|
| uniform-mde, 10⁸ points, d = 1: MDE | 6 leaves | 2 leaves |
| uniform-mde, 10⁸ points, d = 10, 100, 1000: MDE | 1 leaf | 16 leaves (L1 2·10⁻⁴) |
| Uniform10D-1TB: finest histogram | 131,072 leaves | 131,072 leaves |
| Uniform10D-1TB: MDE | 1 to 10 leaves in the last step | 4 leaves (L1 2·10⁻⁵) |
| Uniform2D-1TB: finest histogram | 524,288 leaves | 524,288 leaves |
| Uniform2D-1TB: MDE | 16 to 28 leaves in the last step (L1 2.2·10⁻⁵) | 19 leaves (L1 1.1·10⁻⁵) |
| 2D-LineMixtures-1TB: finest histogram | 623,746 leaves | 623,728 leaves |
| 2D-LineMixtures-1TB: MDE | 588,472 to 588,488 leaves in the last step | 588,478 leaves (L1 0.0062) |

In Uniform2D-1TB, rp's MDE visits the same candidate sizes as the reference's `getMDE` at all eight steps of
its zoom, from 524,288 to 2 leaves down to 28 to 16. In 2D-LineMixtures-1TB the finest trees differ by 18 leaves
(different random draws), the zoom's steps by as much, and its last step covers the same sizes, 588,488 to
588,472. The uniform 1 TB runs use depth 20 instead of 60: their finest trees have depth 17 and 19, so any depth
from there on gives the same tree, and depth 60 would make rp keep 10¹⁰ cells or more. The mixture uses depth
23 instead of 44, the smallest depth at which no cell holds more points than the count limit. The notebook
explains this and the other choices.

## Performance

`make examples` at 10⁷ training points, on a Mac with 18 cores and 48 GB (DuckDB's default 18 threads):

| example | d | finest leaves | `rp_histogram` | MDE | total |
|---|---|---|---|---|---|
| Introduction (normal) | 5 | 38,287 | 0.68 s | 1.7 s | 10 s |
| normal-mde | 1 | 15,320 | 0.24 s | 0.6 s | 2 s |
| uniform-mde | 1 | 2,048 | 0.53 s | 1.1 s | 7 s |
| uniform-mde | 10 | 2,048 | 0.36 s | 1.0 s | 7 s |
| Uniform2D-1TB, scaled | 2 | 604,424 | 0.99 s | 12.2 s | 20 s |
| Uniform10D-1TB, scaled | 10 | 131,027 | 0.38 s | 3.8 s | 10 s |
| 2D-LineMixtures-1TB, scaled | 2 | 628,034 | 0.51 s | 15.2 s | 26 s |
| 10D-LineMixtures-1TB, scaled | 10 | 732,878 | 0.48 s | 58.2 s | 71 s |

`rp_histogram` builds the finest histogram from the 10⁷ points. At these depths (21 to 60) nearly every point
has a depth-D cell of its own, and the number of distinct cells is what decides the cost
([benchmark/README.md](benchmark/README.md)). The MDE is the notebook's own SQL and Python. The total also
covers generating the data, LOO-CV and the L1 errors; the notebook prints the time of every stage. The whole
notebook takes 2.8 minutes.

The full-size runs, on the same machine, with cells (recorded 2026-12-19; the results file now holds a later run
without cells, whose numbers follow the table):

| run | points (training + validation) | finest histogram | total | peak memory |
|---|---|---|---|---|
| uniform-mde, d = 1 | 10⁸ + 2·10⁷ | 10 s | 2.0 min | 27 GB |
| uniform-mde, d = 10 | 10⁸ + 2·10⁷ | 9 s | 2.0 min | 27 GB |
| uniform-mde, d = 100 | 10⁸ + 2·10⁷ | 18 s | 2.1 min | 27 GB |
| uniform-mde, d = 1000 | 10⁸ + 2·10⁷ | 117 s | 4.1 min | 27 GB |
| Uniform10D-1TB | 8.75·10⁹ + 3.75·10⁹ | 208 s | 5.0 min | 1.3 GB |
| Uniform2D-1TB | 4.375·10¹⁰ + 1.875·10¹⁰ | 893 s | 21.8 min | 2.9 GB |
| 2D-LineMixtures-1TB | 4.375·10¹⁰ + 1.875·10¹⁰ | 1,644 s | 39 min | 4.8 GB |

The uniform-mde runs keep 10⁸ cells at depth 54, one per point, which is where their memory goes. Uniform10D-1TB
and Uniform2D-1TB keep 2²⁰ cells and stream their points through them at 4 to 5·10⁷ points per second; the
mixture keeps 5·10⁶ cells and runs at about 2.7·10⁷. The three 1 TB runs count with `rp_histogram`'s dense array
([#26](https://github.com/oluies/duckdb-rp/pull/26)), for training and validation. With `rp_histogram_stream` and
DuckDB's GROUP BY they took 7, 32 and 53 minutes and up to 4.7, 5.1 and 16.4 GB, with the same results. The
reference's `getMDE` alone took 161 s, 965 s and 2,070 s for these three on the notebooks' Databricks cluster;
rp's MDE takes 3 s, 10 s and 40 s.

With `make examples_fullsize FULLSIZE_FLAGS=--no-cells` the training histograms leave their cells out
(`keep_cells := false`, [#37](https://github.com/oluies/duckdb-rp/pull/37)). The results are the same. The uniform-mde
runs then peak at 9 to 11 GB, and take 0.4, 0.4, 0.8 and 4.6 minutes for d = 1, 10, 100 and 1000. The 1 TB runs have
few cells and hardly change.

### Performance history

Each change below kept the results the same (identical histograms, blobs or leaf counts) and made rp faster or
leaner on the machine above. [benchmark/HISTORY.md](benchmark/HISTORY.md) has the workloads, the numbers before
and after, and how to add an entry.

| change | what it did | example |
|---|---|---|
| [#68](https://github.com/oluies/duckdb-rp/pull/68) | `rp_density_scan`, a table function that reads the histogram once per query | 10⁷ densities, 1.4·10⁶ leaves: 14.4-15.8 s (`rp_density`) to 3.6-4.2 s through a variable; with `h` from a query, 12.0-12.8 s to 1.05-1.85 s, 2.4 GB to 0.37 GB |
| [#64](https://github.com/oluies/duckdb-rp/pull/64) | `rp_density` is a macro that keeps the cells out of the join bringing `h` to the rows | 10⁷ densities, 1.4·10⁶ leaves: 32.6-41.1 s to 10.7-13.9 s, 8.3 GB to 3.5 GB |
| [#62](https://github.com/oluies/duckdb-rp/pull/62) | the coarsener's leaves in a flat open-addressed table | `rp_select`, 10⁷ points, 1.4·10⁶ leaves: 4.2-4.6 s to 2.7-3.0 s; a 4.3·10⁶-leaf SPC mixture 17.7 s to 9.2 s |
| [#37](https://github.com/oluies/duckdb-rp/pull/37) | `keep_cells := false` (opt-in) leaves the cells out of the result | uniform 10D, D = 54, 10⁸ points: 12.5 GB to 8.4 GB, 7.4 s to 5.1 s |
| [#30](https://github.com/oluies/duckdb-rp/pull/30) | merges the thread states of `rp_histogram` in parallel (depths 27 to 63) | uniform 10D, D = 54, 10⁸ points: 23.4 s to 9.0 s, ahead of `rp_histogram_stream` (17.2 s) |
| [#29](https://github.com/oluies/duckdb-rp/pull/29) | a flat hash table and a radix sort in `rp_histogram` (depths 27 to 63) | uniform 1D, D = 54, 10⁸ points: 70.3 s to 23.5 s |
| [#28](https://github.com/oluies/duckdb-rp/pull/28) | the full-size runs count with the dense aggregate | 2D-LineMixtures-1TB: 53 to 42 minutes, 16.4 GB to 6.6 GB |
| [#26](https://github.com/oluies/duckdb-rp/pull/26) | dense counting in `rp_histogram` (D <= 26) | uniform 10D, D = 24, 10⁸ points: 20.8 s to 5.6 s |
| [#22](https://github.com/oluies/duckdb-rp/pull/22) | `rp_density` reads only the tree, never the cells | 2·10⁵ densities, 10⁷ cells: 1.66 s to 0.94 s |
| [#21](https://github.com/oluies/duckdb-rp/pull/21) | `rp_density`'s per-chunk check and the blob reader and writer | 2·10⁵ densities, 10⁷ cells: 10.3 s to 1.7 s; `rp_from_blob` 0.84 s to 0.31 s |
| [#20](https://github.com/oluies/duckdb-rp/pull/20) | the examples notebook's checks run in SQL | `make examples`: 6.0 to 3.5 minutes |

Together these took `make examples` from 8 minutes to 2.8, and the finest histogram of each 10⁷-point example from
6.3 to 6.8 s to between 0.24 and 1.0 s.

In the browser the same changes did less. The playground's queries in DuckDB-WASM, built before #21 and on main
after #35, went from 98.5 to 83.5 ms per run on 10⁵ uniform points at D = 20, and stayed at about 22 ms at the
playground's defaults (10⁴ points): its histograms have at most 10⁵ cells, and DuckDB-WASM counts them on one
thread ([benchmark/HISTORY.md](benchmark/HISTORY.md), 2026-12-20).

## DuckDB settings

rp changes none of DuckDB's settings. These are the defaults on the Mac the numbers above come from (48 GB, 18
cores), read with `SELECT name, value FROM duckdb_settings()`:

| setting | default | what it means for rp |
|---|---|---|
| `memory_limit` | 80% of RAM (38.3 GiB) | DuckDB's buffers: hash tables, sorts, tables in memory. Not the `rp_histogram` state (see below). |
| `threads` | one per core (18) | `rp_histogram`, `rp_histogram_stream` and `rp_cell` all run on every thread. |
| `temp_directory` | `.tmp`, or `<database>.tmp` | Where DuckDB spills past `memory_limit`, including `rp_histogram_stream`'s GROUP BY and sort. |
| `max_temp_directory_size` | 90% of the free disk | The cap on that spill. |
| `preserve_insertion_order` | `true` | Keeps row order in results without `ORDER BY`. rp's functions do not depend on it. |
| `rp_max_cells` | 0 (no cap) | rp's own setting: the most distinct depth-D cells one `rp_histogram` state may hold. |

`rp_histogram` keeps its counts on the C++ heap, outside DuckDB's buffer manager, so `memory_limit` neither
counts nor spills them. A state is a hash map of about 50 to 60 bytes per distinct cell; for D <= 26 it becomes
an array of 2^D 8-byte counters once that is no larger ([#26](https://github.com/oluies/duckdb-rp/pull/26)), so
at D = 24 a state never exceeds 128 MiB. Above that, `SET rp_max_cells = N` makes a state that grows past N cells
fail cleanly. `rp_histogram_stream` stays within `memory_limit` and spills to `temp_directory`. Its spill can be
large: its GROUP BY pre-aggregates per thread in small tables, and with millions of evenly spread cells and
billions of rows these barely reduce, so the spill grows with the rows. 16.8 million cells from 8.75·10⁹ rows
filled the 75 GB cap. Choose `rp_histogram` with D <= 26 for such data, or point `temp_directory` at a disk with
room and raise `max_temp_directory_size`.

`SET preserve_insertion_order = false` made little difference here. Each figure is one run on the machine above,
so a few percent is noise:

| workload | `true` | `false` |
|---|---|---|
| `CREATE TABLE AS` 10⁸ generated 10D points | 6.1 s | 5.2 s |
| `rp_histogram_stream`, 10⁸ 10D points, D = 24 | 6.0 s | 5.1 s |
| `rp_histogram`, 10⁹ 2D points, D = 20 | 21.0 s | 21.5 s |
| `rp_cell` and GROUP BY, 10⁹ 2D points, D = 20 | 26.5 s | 26.6 s |
| loading 10⁷ 10D points from Arrow | 0.33 s | 0.31 s |

Turning it off saves about 15% where DuckDB writes rows (`CREATE TABLE AS`) or sorts them for
`rp_histogram_stream`, and nothing in the aggregate. Peak memory was the same within 0.1 GB, except the Arrow load
(1.8 GB with the default, 2.4 GB without). It is safe to turn off for rp's queries, which do not depend on row
order.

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
make examples               # the SparkDensityTree-examples notebooks on rp, next to their results (manual)
make compare_reference      # against the SparksInTheDark reference (sbt, Spark, Java 17; manual)
benchmark/run.sh            # 1e6..1e8 points, d = 2 and 10: wall time and peak memory
(cd test/ephyra && cargo test --release)   # property tests with Ephyra, against the release build (manual)
```

`test/ephyra` runs property tests on generated data with [Ephyra](https://github.com/datadog-labs/ephyra),
one fresh `duckdb` process per case. P1 compares cells, leaves, the path and the selection with a model in
Rust, and P7 does the same for the path and the selection on histograms of up to 10^6 leaves. P2 checks that
one blob comes out on 1 and 4 threads, from `rp_histogram_stream`, from merged parts and after a round trip;
P3 feeds mutated blobs and STRUCTs to every function; P4 to P6 repeat P2 on up to 2.5·10^6 rows and 18
threads and check the `rp_max_cells` limit and `rp_density`. P0 is no crash, hang or internal error in any
case. The properties, their sources, the runs and the bugs found (F1 to F3, all fixed) are in
[test/ephyra/NOTES.md](test/ephyra/NOTES.md). CI does not run it.

The extension is C++17 with no dependencies beyond DuckDB. `src/core` holds the algorithm and has no
DuckDB headers. `src/functions` registers on DuckDB's stable C API. `src/cpp` holds the C++ entry point
and the functions that need the C++ API. NOTES.md, Section 10 gives the reason for each.

## References

- R. Sainudiin, W. Tucker, T. Wiklund, *Scalable Multivariate Histograms*, arXiv:2012.14847 (2020): the
  estimator rp implements.
- R. Sainudiin, [*ScaSCatBiT: Scalable Sparse Catalan Binary Trees for Reliable, Statistical and Distributed
  Computing*](https://vake.works/books/ScaSCatBiT/) (book): the reference for SparkDensityTree from v0.2.0 on. It
  combines and extends the paper and the theses on it, proves each result, machine-checks the ones that carry a
  certificate in Lean 4 with ProveDog, and simulates the ones marked so.
- SparkDensityTree v0.2.0 ([git.vake.works/lamastex/SparkDensityTree](https://git.vake.works/lamastex/SparkDensityTree),
  mirrored to [github.com/lamastex/SparkDensityTree](https://github.com/lamastex/SparkDensityTree), Apache-2.0):
  `make compare_reference RP_REFERENCE=sdt` and `make vectors` check rp against its commit `81bd27c`.
- ProveDog v0.1.0 ([git.vake.works/lamastex/provedog](https://git.vake.works/lamastex/provedog), mirrored to
  [github.com/lamastex/provedog](https://github.com/lamastex/provedog), Apache-2.0): the Lean 4 library of those
  proofs, whose `vectorwriter` writes the shared test vectors `make vectors` checks rp against.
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
