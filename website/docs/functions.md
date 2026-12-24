---
title: SQL functions
sidebar_position: 4
---

# SQL functions

All histogram-valued functions return or take one STRUCT:

```text
STRUCT(dim INTEGER, max_depth INTEGER, lo DOUBLE[], hi DOUBLE[], priority VARCHAR, threshold DOUBLE,
       n BIGINT, n_skipped BIGINT,
       cells  STRUCT(label UHUGEINT, count BIGINT)[],
       leaves STRUCT(label UHUGEINT, depth INTEGER, count BIGINT, volume DOUBLE, density DOUBLE)[])
```

`cells` are the depth-D counts (the sufficient statistic), and `leaves` are the tree. (`dim` and `max_depth` stand
for d and D: DuckDB STRUCT field names are case-insensitive.) Functions that take a histogram validate it:
leaves must partition the cells, and counts must add up. `cells` is NULL in a histogram made with
`keep_cells := false`; then only the tree is checked.

## rp_cell

`rp_cell(x DOUBLE[], lo DOUBLE[], hi DOUBLE[], D INTEGER) -> UHUGEINT`: the label of the depth-D cell holding
`x`. NULL for a point outside the closed box `[lo, hi]` or with a NaN or NULL coordinate. An error for a
dimension mismatch, a box with `lo >= hi`, or D outside 0..127.

## rp_root_box

`rp_root_box(mins DOUBLE[], maxs DOUBLE[] [, kind VARCHAR]) -> STRUCT(lo DOUBLE[], hi DOUBLE[], unit_depth INTEGER)`:
the root box of a sample's hull, as SparkDensityTree v0.2.0 builds it, computed exactly. Every side is a power of two
and every corner lies on the grid of its side or of half its side (the hull [3, 4] gives [2, 6)), so every midpoint
below the box is a double until a cell is finer than the data's resolution. The hull's maximum lies strictly inside the box. `unit_depth` is the least depth at
which every cell side is at most 1.

- `kind = 'R'` (the default). Per axis, K is the least integer with 2^K > max - min (on a constant axis, the
  exponent of ulp(min)). The corner is 2^K floor(min / 2^K), and the side is 2^K, doubled once if
  max >= corner + 2^K.
- `kind = 'centred'`: the sub-box of the cube [-2^K, 2^K)^d that is the smallest node holding both of the hull's
  corner units (the cells of side 1 holding min and max). Under it the boxes of separate samples nest.

`kind` is case-insensitive. NULL `mins`, `maxs` or `kind` gives NULL. A NULL bound, a length mismatch, an empty
hull, a non-finite bound, min > max, an unknown kind, or a box that does not fit in doubles is an error. `make vectors`
checks both kinds against v0.2.0's shared root-box vectors.

The box and the depth for heavy-tailed data (v0.2.0's arm A) take two steps, because `rp_histogram`'s box must be
constant. Count from the unit scale: D = `unit_depth` + ceil(c log2 n), with a count limit of ceil(n^alpha)
(for example c = 1, alpha = 0.5):

```sql
SET VARIABLE box = (SELECT rp_root_box([min(x[1]), min(x[2])], [max(x[1]), max(x[2])]) FROM points);
SET VARIABLE n = (SELECT count(*) FROM points);
SELECT rp_histogram(x, getvariable('box').lo, getvariable('box').hi,
                    getvariable('box').unit_depth + ceil(log2(getvariable('n')))::INTEGER,
                    threshold := ceil(sqrt(getvariable('n')))) AS h
FROM points;
```

D must stay at most 127, so on a wide hull in many dimensions `unit_depth` alone can be too deep.

## rp_histogram

`rp_histogram(x, lo, hi, D, priority := 'seb', threshold := NULL, keep_cells := true)`: the aggregate. `priority` is `'seb'` (split
while count > threshold, default 10) or `'spc'` (split while count > n/2 or
(1 - count/n) · vol/root_vol > threshold, default 0.001). `lo`, `hi`, `D`, `priority`, `threshold` and
`keep_cells` must be constants. It returns NULL for no rows (or only NULL rows). Rows that all fall outside the box give a histogram
with `n = 0`, no cells and no leaves, which keeps `n_skipped`, so merges count every skipped row.

`keep_cells := false` returns the tree alone, with `cells` NULL. The leaves are the same, and `rp_density`,
`rp_leaves`, `rp_coarsening_path` and `rp_select` give the same results. `rp_to_blob` fails, because storing and
merging need the cells. Use it when there are many distinct cells and you will not merge: at 10⁸ cells the peak
memory of the aggregate fell from 12.5 GB to 8.4 GB.

## rp_histogram_stream

`rp_histogram_stream(query, lo, hi, D, priority := ..., threshold := ..., keep_cells := ...) -> TABLE(h)`: the
same histogram, but the cells are counted by DuckDB as a `GROUP BY` and sorted, and both spill to `temp_directory`. The query must
return one column of points. It runs on a connection of its own, so it sees committed tables only. Use it when
the distinct cells approach the number of points (high d or large D) or the data is larger than memory. The
result still holds every cell, unless `keep_cells := false`; that makes the result smaller, but not the peak
memory, because the tree is built from all the cells.

## rp_density

`rp_density(h, x DOUBLE[]) -> DOUBLE`: the histogram's density at `x`. It is 0 in empty regions and outside the
box, and NULL for a NaN or NULL coordinate.

## rp_leaves

`rp_leaves(h) -> TABLE(label, depth, count, volume, density)`: the leaves, left to right. `h` can be a scalar
subquery, `rp_leaves((SELECT h FROM t))`, or a column, `FROM t, rp_leaves(t.h)`.

## rp_coarsening_path

`rp_coarsening_path(h, tau := 1.0) -> TABLE(step, n_leaves, loglik, penalty, loocv_score)`: every state from the
histogram (step 0) to the root. Each step merges the cherry of least priority. `penalty = n_leaves / tau`.

## rp_select

`rp_select(h, method := 'loocv', tau := 1.0)`: the state on the path with the least `loocv_score`
(`'loocv'`), or the greatest `loglik - penalty` (`'penalised'`). It keeps the cells, if `h` has them.

## rp_to_blob, rp_from_blob, rp_merge_states

A versioned, platform-independent binary format (`FORMAT.md` in the repository). `rp_merge_states(a, b)` merges
two blobs exactly, by adding depth-D counts. A histogram without cells (`keep_cells := false`) has no blob. A NULL side counts as empty. Both must have the same box, D,
priority and threshold.

## Settings

`SET rp_max_cells = N`: a `rp_histogram` state holding more than N distinct cells fails with a message, instead
of exhausting memory (0, the default, means no limit).
