# Performance history

Changes that moved rp's performance, newest first, with the numbers before and after. Unless an entry says
otherwise, the machine is a Mac with 18 cores and 48 GB, DuckDB 2.0.1 at its default settings (18 threads, a
memory limit of 38.3 GiB), and each figure is one run.

The baseline is [results.md](results.md) (2026-12-13), from `benchmark/run.sh`: 10⁶ to 10⁸ points, d = 2 and 10.

## Adding an entry

Add one when a pull request changes how fast rp runs or how much memory it uses. Give the date it merged, the
pull request, what changed, and the workload with its numbers before and after, from the same machine. Check
that the results did not change (the same histogram, blob or leaf counts), and say so. The workloads used so far
are `benchmark/run.sh`, `make examples` (its notebook prints the time of every stage), `make examples_fullsize`,
and the scripts quoted in the pull requests.

## 2027-01-02: rp_histogram counts its states against memory_limit ([#81](https://github.com/oluies/duckdb-rp/pull/81))

The aggregate's states (the flat table of cells, the dense array, the tables kept for the parallel merge) and
finalize's sorted copy of the cells were plain heap memory, which DuckDB's `memory_limit` does not bound: it bounds
the buffer pool. They are now reserved in the pool under `MemoryTag::EXTENSION`, as duckdb-acl's `PoolHeld` does, and
before they grow (a table's doubling holds both tables; the switch to the dense array holds both): the pool evicts
for them, and a state that does not fit stops the query with an error naming `rp_histogram_stream`. 10^7 points,
d = 2, D = 40 (about 10^7 distinct cells), `keep_cells := false`, 8 threads, one run each:

| | before | after |
|---|---|---|
| `memory_limit = '200MB'`: peak RSS | 1,157 MiB, and the query succeeded | 168 MiB: refused early, naming `rp_histogram_stream` |
| `memory_limit = '2GB'`: peak RSS | 1,157 MiB | 1,155 MiB (the same 1,238,367 leaves) |
| time, the default limit (18 threads), two runs each, interleaved | 0.73-0.80 s | 0.69 s |

With `keep_cells := true` under 200 MB the old code also failed, but only when DuckDB's allocator wrote the 256 MiB
result list, after the states had peaked at 1,088 MiB. Not counted yet: `rp_select`'s path and MDE state, the
histograms `rp_density` and `rp_density_scan` cache per thread, and the axis-rule fit's keys beyond finalize's copy.

## 2026-12-30: rp_select(method := 'mde') builds its atoms by a sweep, not hash lookups ([#73](https://github.com/oluies/duckdb-rp/pull/73))

getMDE's rounds were dominated by building the atoms of the candidates' leaves (72% of the samples): every
family node walked its ancestors with a hash lookup at each level to find its parent and each candidate's leaf
above it, and every validation cell did the same to find its atom. The candidates' leaves are already sorted
left to right, so they are now merged in tree order (a k-way merge), and one sweep with a stack of open
ancestors gives each node's parent, its densities (inherited from the parent, then its own) and its remaining
volume; the sorted validation cells are walked with the family the same way. Same choice: the core tests (the
brute force over every depth-D cell, the deep-cluster mass check) and the examples notebook's agreement with
its Python port. The 2-D mixture file, 3/4 of the 10^7 points for training (D = 40, `threshold := 10`, 1,080,806
leaves) and 1/4 for validation (2,497,110 cells), two runs each, interleaved, load average about 6:

| `rp_select(h, method := 'mde', validation := v)`, picks 11,193 leaves | before | after |
|---|---|---|
| time | 22.78-23.66 s | 7.64-8.08 s |
| peak RSS | 1,607-1,909 MiB | 1,831-1,911 MiB |

What is left (sampled): the pair passes of the scores (`Deltas`), sorting each candidate's leaves when the replay
snapshots them, and the replay and path themselves, as for the other methods. For comparison, LOO-CV
(`rp_select(h)`) on the same histogram took 4.5-4.7 s and the path 3.2-4.0 s, at load average about 35.

## 2026-12-29: rp_select skips its replay at either end of the path ([#69](https://github.com/oluies/duckdb-rp/pull/69))

`rp_select` makes two passes: the first finds the best step on the whole coarsening path, the second replays the
merges up to it. When the best step is the last (LOO-CV often picks the root of a uniform sample) the first pass
already ends in that state, and when it is step 0 the answer is the input; both now return without the second
pass. The first pass's tables are freed before the second builds its own. Same leaves (a core test checks all
three cases against `CoarsenTo`). 10^7 2-D points from a DuckDB file, the histogram built in the same query (about
1 s), three runs each, interleaved, load average 5 to 9:

| `rp_select`, 10^7 points | before | after |
|---|---|---|
| best at the last step: D = 40, `threshold := 10`, 1,436,486 leaves, LOO-CV picks 1 | 3.06-4.53 s, 2,055-2,059 MiB | 1.92-2.77 s, 2,000-2,001 MiB |
| best at step 0: the same, `method := 'penalised', tau := 1e9` | 2.52-2.67 s, 2,087-2,088 MiB | 1.91-2.38 s, 2,001-2,005 MiB |
| best in between: the 2-D mixture, SPC, `threshold := 1e-7`, 11,578 leaves picked | 9.31-10.62 s, 2,668-2,669 MiB | 9.51-10.29 s, 2,581 MiB |

## 2026-12-29: rp_density_scan reads the histogram once per query ([#68](https://github.com/oluies/duckdb-rp/pull/68))

`rp_density` gets `h` through a cross product that copies its leaves for every chunk of rows; #64 kept the cells
out, not the leaves. `rp_density_scan((SELECT x FROM points), getvariable('h'))` is an in-out table function: `h`
is a parameter, evaluated before bind and read and indexed once, and the rows stream through. Same densities.
10^7 2-D points from a DuckDB file, the histogram built in the same query, D = 40, `threshold := 10`, 1,436,486
leaves; three runs each, interleaved, on a loaded machine (load average 16 to 60):

| `sum` of the densities over 10^7 points | time | peak RSS |
|---|---|---|
| `rp_density(h, x)`, `h` joined in, with cells | 15.23-18.17 s | 3.2-3.5 GB |
| `rp_density(h, x)`, `h` joined in, `keep_cells := false` | 14.38-15.81 s | 3.3 GB |
| `rp_density_scan`, `h` from `SET VARIABLE`, with cells | 7.75-9.87 s; 6.25-6.37 s once bind drops the cells | 4.6 GB |
| `rp_density_scan`, `h` from `SET VARIABLE` of `struct_update(h, cells := NULL)` | 4.51-4.62 s | 2.8 GB |
| `rp_density_scan`, `h` from `SET VARIABLE`, `keep_cells := false` | 3.62-4.22 s | 1.9 GB |

With its cells the variable is the cost: `SET VARIABLE h = (...)` alone took 5.4-7.6 s and 4.5 GB, DuckDB holding
the whole STRUCT as one value. Bind first copied it again, cells included; after review it drops them before the
cast, and the "once bind drops the cells" and `struct_update` rows are two later runs (load average about 15).
Building the histogram alone takes about 1.6 s.

With `h` given as a query string (`rp_density_scan((SELECT x FROM u2), 'SELECT h FROM hist')`): bind only notes
the string, and the query runs in the global init, once per execution, its result read with the cells left in
storage; the histogram is stored in a table of the same file. Three runs each, interleaved; the query-string rows
are of the final code (load average about 10), the others of the first version (load average 9 to 30):

| `sum` of the densities over 10^7 points, `h` stored in a table | time | peak RSS |
|---|---|---|
| `rp_density(h, x)`, the table joined in (`keep_cells := false`) | 12.03-12.84 s | 2.4-2.5 GB |
| `rp_density_scan`, `SET VARIABLE` from the table, with cells | 5.22-5.45 s | 3.7-4.5 GB |
| `rp_density_scan`, `SET VARIABLE` from the table, `keep_cells := false` | 1.73-1.95 s | 1.2 GB |
| `rp_density_scan`, `'SELECT h FROM hist'`, with cells | 1.27-1.38 s | 366-372 MiB |
| `rp_density_scan`, `'SELECT h FROM histN'`, `keep_cells := false` | 1.05-1.85 s | 366-374 MiB |
| the same, `SET threads = 1` | 7.45-10.35 s | 361 MiB |

The first query-string version, which read the histogram at bind, gave 1.12-1.31 s at the same load (0.54-1.03 s
in an earlier, quieter run). Loading the histogram alone takes 0.10 s. One intermediate version ran the scan on one
thread: a global state's `MaxThreads()` is 1 unless overridden, and a pipeline runs at its least parallel operator.

## 2026-12-28: rp_density keeps the cells out of the join ([#64](https://github.com/oluies/duckdb-rp/pull/64))

`rp_density(h, x)` is usually given one histogram for all rows, by a join or a scalar subquery, and DuckDB's cross
product reads its one-row side again for every chunk of rows: the whole STRUCT, cells included, although
`rp_density` reads only the header, the root box and the leaves. Sampled, `memmove` under
`CrossProductExecutor::NextValue` was most of the query. `rp_density` is now a macro that passes `h` field by
field (cells NULL) to the C-API function, renamed `rp_density_tree`, and projection pushdown leaves the cells out.
A scalar subquery is planned once, as a CTE. Results are the same. 10^7 2-D points from a DuckDB file, the
histogram built in the same query (about 1.6 s), D = 40, `threshold := 10`, 1,436,486 leaves; the join three runs
each, interleaved, the subquery one, on a loaded machine (load average about 45):

| `sum(rp_density(h, x))` over 10^7 points | before | after |
|---|---|---|
| joined: `FROM u2, (SELECT rp_histogram(...) AS h FROM u2)` | 32.59-41.06 s, 8.2-8.3 GB | 10.69-13.85 s, 3.5 GB |
| scalar subquery: `rp_density((SELECT rp_histogram(...) FROM u2), x)` | 35.03 s, 8.2 GB | 11.75 s, 5.3 GB |

The leaves still cross the join for every chunk (`sum(len(h.leaves))` alone over the same join takes about 6 s),
so a histogram of millions of leaves is still best `rp_select`ed first. A per-entry fast path for the leaf
comparison was tried and made no difference. `getvariable('h')` is far slower (592 s): DuckDB rebuilds the
constant STRUCT as vectors for every chunk.

## 2026-12-28: the coarsener's leaves in a flat table ([#62](https://github.com/oluies/duckdb-rp/pull/62))

`rp_select` and `rp_coarsening_path` keep the current leaves in a label -> count table. It was a node-based
`std::unordered_map`: sampled with macOS's `sample`, about half of `rp_select`'s time went to its `find` and
`emplace`, and it was never sized up front. Labels of depth <= 63 now go in `FlatMap64`, the open-addressed table
the aggregate already uses, given `Find`, a backward-shift `Erase` and `Reserve`; deeper labels keep a
`std::unordered_map`. The full paths (every step's leaf count, log-likelihood, penalty and LOO-CV, written with 17
digits) and both selected trees are byte for byte the same as before, on 2-D and 10-D uniform data at D = 40 and 60,
a 2-D mixture with SPC, and a 1-D tree at D = 100 whose leaves reach depth 100. 10^7 points from a DuckDB file
(the histogram built in the same query, about 0.5 to 0.8 s of each figure), three runs each:

| 10^7 points | before | after |
|---|---|---|
| `rp_select`, d = 2, D = 40, `threshold := 10`, 1,436,486 leaves | 4.17-4.56 s | 2.66-2.96 s |
| `rp_select`, d = 10, D = 60, `threshold := 10`, 1,437,797 leaves | 4.08-4.94 s | 2.51-2.52 s |
| `rp_select`, 2-D mixture, SPC, `threshold := 1e-7`, 4,317,626 leaves | 17.67 s | 9.19 s |
| `rp_coarsening_path`, the same mixture, 6,592,499 steps | 9.03-9.37 s | 5.11-5.20 s |

Peak RSS went up on macOS: 1,389-1,404 to 1,418-1,444 MiB (d = 2), 1,936 to 1,978 MiB (d = 10) and 2,366 to
2,846 MiB (the path). It is not live data: `vmmap --summary` at the peak shows the malloc heap smaller than before
(158 MB of small blocks against 354 MB, 76,000 allocations against 2.3 million) and 978 MB of "Malloc Large
(empty)", large blocks already freed that the allocator keeps resident. Building without `Reserve` gave the same
peak.

On Linux the rise does not happen; peak RSS falls 7-10%. Measured on 2026-12-29 with the CI's `linux_arm64` builds
of main before and after this pull request (`da52c58`, `dfbf7bf`) and DuckDB v2.0.1's Linux CLI, in a Debian
container with 8 CPUs and 16 GB on the same Mac, the same points file, GNU `time` for the peak; three runs each,
interleaved, histograms with their cells:

| 10^7 points, Linux | before | after |
|---|---|---|
| `rp_select`, d = 2, D = 40, `threshold := 10` | 6.02-8.48 s, 1,691-1,695 MiB | 3.42-3.69 s, 1,518-1,545 MiB |
| `rp_select`, d = 10, D = 60, `threshold := 10` | 6.25-6.93 s, 2,207-2,227 MiB | 3.73-4.46 s, 2,054-2,077 MiB |
| `rp_coarsening_path`, 2-D mixture, SPC | 11.99-12.87 s, 2,170-2,188 MiB | 6.93-7.88 s, 2,013-2,018 MiB |

Deep labels: 400,000 uniform 10-D points at D = 100 with `threshold := 0`, so the tree goes past depth 63 and the
path has 32,600,355 steps. "Before" is main. Main already moved a lone leaf up by re-keying its map node; the flat
table keeps that for a leaf whose label and parent's label are both deeper than 63 (a first version that erased and
inserted there was slower, 9.45-9.62 s for the path). The gain is the flat table taking the part of every climb at
depth 63 or less. The path is byte for byte the same; three runs each, peak RSS about 283 MiB for `rp_select` before
and after:

| 400,000 points, D = 100 | before | after |
|---|---|---|
| `rp_coarsening_path` | 10.71-11.39 s | 9.02-9.38 s |
| `rp_select` | 18.32-20.41 s | 15.43-15.70 s |

## 2026-12-23: ties between cherries go to the leftmost ([#42](https://github.com/oluies/duckdb-rp/pull/42))

The coarsening queue compares a second key, the cherry's leftmost depth-D cell, when priorities tie (NOTES.md,
Section 15). The results change wherever counts tie, so the before and after paths are not the same. A script
built a histogram of 10⁷ points (`threshold := 10`, `keep_cells := false`) and timed `rp_coarsening_path` and
`rp_select` three times each; the fastest run, and the range of the three:

| 10⁷ points | path before | path after | `rp_select` before | `rp_select` after |
|---|---|---|---|---|
| d = 2, D = 40, 1,441,520 leaves | 2.27 s (2.27–2.50) | 2.56 s (2.56–2.72) | 4.21 s (4.21–4.85) | 4.53 s (4.53–4.61) |
| d = 10, D = 60, 1,493,878 leaves | 2.45 s (2.45–2.75) | 2.49 s (2.49–2.89) | 4.43 s (4.43–4.93) | 4.23 s (4.23–4.45) |

The d = 2 path is slower: every run after is slower than every run before, by about 0.3 s (13%) on the fastest.
The extra key, a 128-bit comparison on every tie of priority, is the likely cause; ties of count are common in
this tree. The other three ranges overlap. LOO-CV chose 10,393 leaves instead of 10,500 (d = 2) and 471,478
instead of 458,499 (d = 10).

## 2026-12-21: the full-size runs without cells ([#39](https://github.com/oluies/duckdb-rp/pull/39))

`make examples_fullsize FULLSIZE_FLAGS=--no-cells` builds the training histograms with `keep_cells := false` (#37).
All seven runs gave the same finest, MDE and LOO-CV trees, MDE steps and L1 errors as with cells. The recorded runs
with cells are those of 2026-12-19; uniform-mde was also rerun with cells just before each run without.

| 10⁸ + 2·10⁷ points | with cells, recorded | with cells, rerun | without cells |
|---|---|---|---|
| uniform-mde, d = 1 | 2.0 min, 26.5 GB | 3.6 min, 16.3 GB | 0.4 min, 10.9 GB |
| uniform-mde, d = 10 | 2.0 min, 27.4 GB | 2.5 min, 18.2 GB | 0.4 min, 10.9 GB |
| uniform-mde, d = 100 | 2.1 min, 26.8 GB | 3.5 min, 17.5 GB | 0.8 min, 10.5 GB |
| uniform-mde, d = 1000 | 4.1 min, 26.9 GB | 5.0 min, 16.6 GB | 4.6 min, 9.4 GB |

Memory is the peak resident set. The reruns with cells were slower and showed less of it, probably because the Mac
was short of memory and compressed or swapped pages; the recorded runs are the better comparison. Most of the gain
is in the steps after counting, which no longer read 10⁸ cells: `rp_select` took 15 s in the recorded runs and now
takes under 0.1 s. Part of it is a different check: the tree at twice the count limit came from the cells through a
blob (45 s) and now comes from a second count of the points (7, 7, 16 and 120 s), which is why d = 1000 gains no time.

The 1 TB runs have few cells: 5.0 to 5.0 minutes and 1.3 to 1.0 GB (Uniform10D), 21.8 to 20.6 minutes and 2.9 to
2.7 GB (Uniform2D), 39.3 to 36.2 minutes and 4.8 to 4.2 GB (2D-LineMixtures), against the recorded runs. They skip
that check, whose second count would double their longest stage.

## 2026-12-21: `keep_cells := false` leaves the cells out of the result ([#37](https://github.com/oluies/duckdb-rp/pull/37))

Opt-in: `rp_histogram` and `rp_histogram_stream` take `keep_cells` (default true). With false the cells are freed
once the tree is built, and `cells` is NULL. Before, the aggregate's peak came after its merge, while the cells
were written to the STRUCT and DuckDB stored it in a table. The leaves were identical in the cases compared (2D,
10D and the 1,000 groups for the aggregate, 10D for the stream). `CREATE TEMP TABLE ... AS SELECT
rp_histogram(...)`, threshold 100, medians of 5 alternating runs:

| aggregate `rp_histogram` | before, peak | `keep_cells := false`, peak | before | `keep_cells := false` |
|---|---|---|---|---|
| uniform 10D, D = 54, 10⁸ points | 12.5 GB | 8.4 GB | 7.4 s | 5.1 s |
| uniform 1D, D = 54, 10⁸ points | 13.1 GB | 9.1 GB | 9.6 s | 7.3 s |
| uniform 2D, D = 60, 3·10⁷ points | 3.8 GB | 2.6 GB | 3.7 s | 2.9 s |
| 1,000 groups, D = 40, 10⁷ points | 1.36 GB | 0.44 GB | 2.0 s | 1.4 s |

With the default, `keep_cells := true`, the peak did not change and the times were within the runs' spread. Peaks
are macOS's peak memory footprint (`/usr/bin/time -l`); compare figures within this table, not across entries.

`rp_histogram_stream` gained no peak memory (medians of 3 runs: 11.7 and 11.8 GB in 10D, 11.5 and 11.5 GB in 1D,
3.5 and 3.3 GB in 2D): the tree is built from all the cells, which are in memory by then. Its times varied too
much between runs to compare.

Measured and dropped the same day: freeing the thread tables during the parallel merge. It saved 0.2 GB of 12.4,
because the peak came later and the freed memory stayed with the process.

## 2026-12-20: the playground in the browser, before #21 and after #35

Not a change of its own: the playground's queries timed in DuckDB-WASM with the extension built before #21 (commit
`e3754e7`) and on main after #35 (`0aa6bd0`), to see what #21 to #30 did in the browser. The wasm_eh builds are
the distribution pipeline's artifacts (`rp-v2.0.0-extension-wasm_eh`) of those commits, loaded into DuckDB-WASM
1.33.1-dev114.0 (DuckDB v2.0.0) in headless Chrome 159. Each setting ran once to warm up and 5 times timed; the
figure is the median over 3 page loads of each build, alternating. Every setting gave the same n, skipped,
cells, leaves and selected leaves with both builds. SEB, threshold 10, loocv, tau 1, as in the playground.

| playground setting, ms per run (all six statements) | before | after | `rp_histogram` alone |
|---|---|---|---|
| mixture, 10⁴ points, D = 20 (the default) | 22.3 | 21.8 | 4.7 to 4.3 |
| mixture, 10⁵ points, D = 10 | 38.0 | 38.2 | 10.8 to 10.6 |
| mixture, 10⁵ points, D = 20 | 108.6 | 95.0 | 32.2 to 26.0 |
| mixture, 10⁵ points, D = 40 | 125.5 | 122.4 | 45.8 to 44.5 |
| uniform, 10⁵ points, D = 20 | 98.5 | 83.5 | 33.8 to 26.0 |
| uniform, 10⁵ points, D = 40 | 109.9 | 93.0 | 44.5 to 35.3 |

At most 1.2 times faster per run: the playground's histograms have at most 10⁵ cells, where the counting is a
small part, and DuckDB-WASM runs them on one thread. `rp_leaves` went from 8 to 9 ms to 6 to 7.5 ms at 10⁵
points; `rp_select` and `rp_coarsening_path` gained up to 1.1 times; generating the points took the same time.

To rerun: download the two artifacts into `benchmark/wasm/before/` and `benchmark/wasm/after/`
(`gh run download <run> -n rp-v2.0.0-extension-wasm_eh -D benchmark/wasm/before`), start
`python3 -I benchmark/wasm/serve.py 8765 results.jsonl` in `benchmark/wasm`, and open
`http://127.0.0.1:8765/bench.html?build=before` (and `after`) in a browser, headless or not; each page load
appends one line of JSON.

## 2026-12-19: the thread states of `rp_histogram` merge in parallel ([#30](https://github.com/oluies/duckdb-rp/pull/30))

At depths 27 to 63, combining two thread states no longer inserts one's cells into the other's table: the target
keeps the source's table, in O(1). At finalize, all the tables' entries are partitioned by the high bits of the
label (up to 1,024 label ranges) and each range is sorted and summed on its own thread, with checked additions; the
ranges come out in label order. Merges of fewer than 2^20 entries stay on one thread, where starting threads costs
more than it saves. With kept tables, `rp_max_cells` is checked on the true number of cells at finalize. Every
case gave a byte-identical blob.

| aggregate `rp_histogram` | before | after | peak memory |
|---|---|---|---|
| uniform 2D, D = 60, 3·10⁷ points | 7.0 s | 3.1 s | 7.6 GB to 6.2 GB |
| uniform 1D, D = 54, 10⁸ points | 23.5 s | 11.3 s | 18.0 GB to 14.9 GB |
| uniform 10D, D = 54, 10⁸ points | 23.4 s | 9.0 s | 18.7 GB to 16.5 GB |
| 1,000 GROUP BY states, D = 40, 10⁷ points | 1.4 s | 1.3 s | 2.0 GB to 1.7 GB |

The aggregate is now faster than `rp_histogram_stream` at D = 54 with 10⁸ cells (17.7 s and 17.2 s, with 17.7 GB
and 17.5 GB). An Ollama model runner (idle, 8.6 GB) was resident during these runs.

The full-size runner now counts with the aggregate up to depth 63, so uniform-mde (depth 54) uses it too, for
training and validation. Same results; the four runs went from 14 to 10 minutes:

| `make examples_fullsize`, 10⁸ + 2·10⁷ points | finest histogram | whole run | peak memory |
|---|---|---|---|
| uniform-mde, d = 1 | 19 s to 10 s | 2.4 min to 2.0 min | 23.6 GB to 26.5 GB |
| uniform-mde, d = 10 | 17 s to 9 s | 2.2 min to 2.0 min | 23.2 GB to 27.4 GB |
| uniform-mde, d = 100 | 42 s to 18 s | 2.6 min to 2.1 min | 24.1 GB to 26.8 GB |
| uniform-mde, d = 1000 | 277 s to 117 s | 6.8 min to 4.1 min | 31.2 GB to 26.9 GB |

These runs had the machine to themselves (no Ollama). The rest of each run, mostly the path check, the MDE and
LOO-CV, did not change.


## 2026-12-19: a flat hash table and a radix sort in `rp_histogram` ([#29](https://github.com/oluies/duckdb-rp/pull/29))

For labels of depth 63 or less, a state keeps its counts in an open-addressing table keyed on the 64-bit label,
not a `std::unordered_map`, which allocated and later freed a node for every cell. Each table hashes with its own
salt: merging walks one table in its hash order, and with a single hash for all tables those keys landed on the
target's clusters and probing grew quadratically. The table grows at 80% load. The cells are sorted with a radix
sort on the label bits instead of `std::sort`. Every case gave a byte-identical blob.

| aggregate `rp_histogram` | before | after | peak memory |
|---|---|---|---|
| uniform 2D, D = 60, 3·10⁷ points | 22.6 s | 7.0 s | 6.9 GB to 7.6 GB |
| 1,000 GROUP BY states, D = 40, 10⁷ points | 3.4 s | 1.4 s | 2.1 GB to 2.0 GB |
| uniform 1D, D = 54, 10⁸ points | 70.3 s | 23.5 s | 19.4 GB to 18.0 GB |
| uniform 10D, D = 54, 10⁸ points | 69.3 s | 23.4 s | 20.1 GB to 18.7 GB |

`rp_histogram_stream` took 16.6 s and 16.5 s on the two 10⁸-point cases, with 17.7 GB and 17.5 GB. Peak memory of
the aggregate varies by a few GB between runs of the same case, with the timing of the merged table's last
growth. Two versions were measured and dropped: the table without salts took 141 s on the 10⁸-point case at 80%
load, and a salted table growing at 70% took 27.0 s with 16.9 GB.

## 2026-12-19: the full-size runs count with the dense aggregate ([#28](https://github.com/oluies/duckdb-rp/pull/28))

The full-size runner counts training and validation points with the `rp_histogram` aggregate for D <= 26,
instead of `rp_histogram_stream` and `rp_cell` with GROUP BY. The results are identical: the same finest trees,
MDE and LOO-CV choices, L1 errors and MDE zoom traces.

| run (`make examples_fullsize`) | points | before | after | peak memory |
|---|---|---|---|---|
| Uniform10D-1TB, D = 20 | 8.75·10⁹ + 3.75·10⁹ | 7.0 min | 5.5 min | 4.7 GB to 1.4 GB |
| Uniform2D-1TB, D = 20 | 4.375·10¹⁰ + 1.875·10¹⁰ | 32 min | 23.5 min | 5.1 GB to 3.0 GB |
| 2D-LineMixtures-1TB, D = 23 | 4.375·10¹⁰ + 1.875·10¹⁰ | 53 min | 42 min | 16.4 GB to 6.6 GB |

## 2026-12-19: dense counting in `rp_histogram` ([#26](https://github.com/oluies/duckdb-rp/pull/26))

A state of more than 2^D / 8 distinct cells, for D <= 26, becomes an array of 2^D counters instead of a hash map.
Every case gave a byte-identical blob before and after.

| aggregate `rp_histogram` | before | after | peak memory |
|---|---|---|---|
| uniform 10D, D = 24, 10⁸ points | 20.8 s | 5.6 s | 7.0 GB to 6.5 GB |
| uniform 2D, D = 20, 10⁹ points | 42.3 s | 22.8 s | 1.5 GB to 0.5 GB |
| 2D mixture, D = 23, 10⁹ points | 72.9 s | 40.6 s | 3.4 GB to 2.7 GB |
| 1,000 GROUP BY states, D = 16, 10⁷ points | 3.2 s | 2.7 s | 2.0 GB to 2.5 GB |
| uniform 2D, D = 60, 10⁷ points (beyond the array's depth) | 6.0 s | 6.1 s | 2.3 GB to 2.4 GB |

`rp_histogram_stream` on the same data took 5.5 s, 31 s and 45 s for the first three, with 3.4 to 9.2 GB.

## 2026-12-19: `rp_density` reads only the tree ([#22](https://github.com/oluies/duckdb-rp/pull/22))

`rp_density` reads and compares the header, root box and leaves, never the depth-D cells. A histogram whose
cells alone are malformed now gets its tree's densities from `rp_density`; the functions that read the cells
still reject it.

| | before | after |
|---|---|---|
| `rp_density` on 2·10⁵ points, a histogram of 10⁷ cells | 1.66 s | 0.94 s |

Of the 0.94 s, 0.86 s is DuckDB moving the histogram STRUCT, measured by the same query without rp's function.

## 2026-12-19: the examples notebook's own checks move into SQL ([#20](https://github.com/oluies/duckdb-rp/pull/20))

The examples notebook's path check builds rp's tree at count limit 2c from the finest histogram's cells
(`rp_merge_states(..., NULL)`) instead of a second pass over the points, and the chosen MDE histogram goes
through `rp_to_blob` and `rp_from_blob` in DuckDB instead of through Python. The same results for all eight
examples.

| `make examples`, 10⁷ points per example | before | after |
|---|---|---|
| path check, per example | 14.5 to 15.9 s | 2.4 to 2.9 s |
| the MDE histogram into rp, per example | 7.0 to 9.3 s | 0.4 to 0.7 s |
| the whole notebook | 6.0 min | 3.5 min |

Earlier in the same pull request, the MDE's validation step stopped calling `rp_density` on every validation
point and mapped the points' cells to the candidates' atoms in SQL instead: the intro example's MDE went from
64 s to 5.9 s at 10⁶ points, with the same choice.

## 2026-12-19: `rp_density` and the blob path ([#21](https://github.com/oluies/duckdb-rp/pull/21))

`rp_density`'s per-chunk check that the histogram had not changed made several DuckDB C API calls per cell; it
now makes them once per list. The blob reader checked the bounds once per byte and now does so once per field;
the writer appends whole fields to a reserved buffer.

| a histogram of 10⁷ cells | before | after |
|---|---|---|
| `rp_density` on 2·10⁵ points | 10.3 s | 1.7 s |
| `rp_from_blob` | 0.84 s | 0.31 s |
| `rp_to_blob` | 0.99 s | 0.35 s |

With this and the SQL checks above, `make examples` went from 8 minutes to 3.5.
