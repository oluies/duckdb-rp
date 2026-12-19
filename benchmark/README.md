The tables below are the baseline from 2026-12-13, before the changes in [HISTORY.md](HISTORY.md). Since
then the aggregate `rp_histogram` counts in a dense array for D <= 26, which made it 1.8 to 3.7 times faster at
fine depths, and `rp_density` and the blob functions got faster on large histograms; HISTORY.md has the numbers.

| n | d | D | data | path | threshold | wall s | peak RSS MiB | n in box | skipped | cells | cells / n | leaves |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1e6 | 2 | 20 | uniform | agg | 100 | 1.0 | 130 | 1000000|0|644771|0.6448|16211 |
| 1e6 | 2 | 40 | uniform | stream | 100 | 0.5 | 216 | 1000000|0|999999|1.0|16211 |
| 1e6 | 10 | 20 | uniform | agg | 100 | 0.4 | 129 | 1000000|0|644312|0.6443|16188 |
| 1e6 | 10 | 60 | uniform | stream | 100 | 0.3 | 215 | 1000000|0|1000000|1.0|16188 |
| 1e6 | 2 | 20 | mixture | agg | 100 | 0.3 | 84 | 998784|1216|324260|0.3247|14622 |
| 1e6 | 2 | 40 | mixture | stream | 100 | 0.5 | 212 | 998784|1216|998783|1.0|14622 |
| 1e6 | 10 | 20 | mixture | agg | 100 | 0.4 | 45 | 994017|5983|11970|0.012|7697 |
| 1e6 | 10 | 60 | mixture | stream | 100 | 0.6 | 214 | 994017|5983|994017|1.0|37833 |
| 1e7 | 2 | 20 | uniform | agg | 100 | 3.2 | 195 | 10000000|0|1048504|0.1049|131567 |
| 1e7 | 2 | 40 | uniform | stream | 100 | 4.5 | 1716 | 10000000|0|9999948|1.0|131567 |
| 1e7 | 10 | 20 | uniform | agg | 100 | 3.8 | 195 | 10000000|0|1048493|0.1048|131594 |
| 1e7 | 10 | 60 | uniform | stream | 100 | 3.2 | 1725 | 10000000|0|10000000|1.0|131594 |
| 1e7 | 2 | 20 | mixture | agg | 100 | 3.0 | 130 | 9988170|11830|537668|0.0538|144968 |
| 1e7 | 2 | 40 | mixture | stream | 100 | 5.0 | 1737 | 9988170|11830|9987984|1.0|145020 |
| 1e7 | 10 | 20 | mixture | agg | 100 | 3.2 | 47 | 9940871|59129|23978|0.0024|13893 |
| 1e7 | 10 | 60 | mixture | stream | 100 | 5.2 | 1710 | 9940871|59129|9940867|1.0|254311 |
| 1e8 | 2 | 20 | uniform | agg | 100 | 34.9 | 296 | 100000000|0|1048576|0.0105|1048576 |
| 1e8 | 2 | 40 | uniform | stream | 100 | 46.5 | 11722 | 100000000|0|99995380|1.0|1358036 |
| 1e8 | 10 | 20 | uniform | agg | 100 | 42.9 | 297 | 100000000|0|1048576|0.0105|1048576 |
| 1e8 | 10 | 60 | uniform | stream | 100 | 34.3 | 13173 | 100000000|0|100000000|1.0|1358540 |
| 1e8 | 2 | 20 | mixture | agg | 100 | 30.8 | 177 | 99881865|118135|673406|0.0067|414625 |
| 1e8 | 2 | 40 | mixture | stream | 100 | 51.1 | 15021 | 99881865|118135|99862674|0.9998|1416150 |
| 1e8 | 10 | 20 | mixture | agg | 100 | 32.0 | 50 | 99410877|589123|30061|0.0003|22844 |
| 1e8 | 10 | 60 | mixture | stream | 100 | 52.9 | 15002 | 99410877|589123|99410462|1.0|1810658 |
| 1e7 | 2 | 40 | uniform | agg | 100 | 9.1 | 1478 | 10000000|0|9999948|1.0|131567 |
| 1e7 | 10 | 60 | uniform | agg | 100 | 10.1 | 1479 | 10000000|0|10000000|1.0|131594 |

## What decides the cost: distinct cells

The number that matters is the number of **distinct depth-D cells**, the `cells` column.

- **Coarse D (cells ≪ n)**: the aggregate's hash maps stay small. Peak memory is flat in n (45–300 MiB from 10⁶
  to 10⁸ points), and time is linear in n: about 0.3 µs per point at 10⁸, 0.3–1 µs per point at 10⁶, where
  start-up costs show. Labelling costs O(D) per point, which is why d = 10 at D = 20 costs about the same as d = 2
  at D = 20.
- **Fine D (cells → n)**: `cells / n` reaches 1.0. At d = 10, D = 60 (6 splits per axis, 2⁶⁰ cells) every uniform
  point has a cell of its own, and so does every mixture point once D is fine enough. Memory then grows with n,
  because **the result itself holds every cell**: 10⁸ distinct cells mean about 2.4 GB of `(label, count)` pairs
  in the STRUCT, plus the leaves, plus DuckDB's GROUP BY and sort. Peak RSS was 11–15 GiB at 10⁸. That is what
  `rp_merge_states` needs to be exact: the depth-D cells are the sufficient statistic.
- **Aggregate vs stream at fine D (10⁷ points)**: the stream path was faster here (4.5 s against 9.1 s at d = 2, and
  3.2 s against 10.1 s at d = 10) with a similar peak (about 1.5–1.7 GiB, mostly the result). The aggregate's hash
  maps are heap memory, which DuckDB does not count against `memory_limit` and cannot spill. The `GROUP BY` and
  sort do spill (`test/sql/rp_stream.test` runs a million distinct cells under an 80 MB limit). So use
  `rp_histogram_stream` once `cells / n` is large, and `SET rp_max_cells` to make the aggregate fail cleanly
  rather than exhaust memory.
- **Leaves are many fewer than cells** when the threshold is meaningful: at 10⁸ uniform points, 1.36M leaves from
  100M cells. The coarsening path and `rp_select` work on the leaves, but the path is long in a sparse tree. Its
  length is the number of distinct ancestors of the leaves, about (D − log₂ leaves) per leaf when cells are
  isolated (see NOTES.md, Section 10).

**Choose D for the resolution you need, not as large as possible.** A D at which typical cells hold several points
keeps the histogram, its merges and its coarsening path small. D only has to be deep enough that SEB or SPC never
wants to split a depth-D cell; past that, extra depth buys nothing but memory.

## Reproducing

```sh
GEN=ninja make release
benchmark/run.sh                                  # the grid above (about 10 minutes here)
benchmark/run.sh 1e7:10:60:uniform:stream:100     # one configuration: n:d:D:data:path[:threshold]
TIME_BIN=/usr/bin/time benchmark/run.sh           # BSD time (-l, macOS) or GNU time (-f, Linux), detected
```

A failed or timed-out configuration gets a row with DuckDB's error in place of the timings.

An earlier run of this grid used `hash(i, j)` for the coordinates. Its outputs are correlated (r ≈ 0.06 between
coordinates), which put the 10-dimensional "uniform" points on a thinner set and undercounted the distinct
cells. The generator now hashes `i * 256 + j`.
