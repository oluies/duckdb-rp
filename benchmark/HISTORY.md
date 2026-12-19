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
