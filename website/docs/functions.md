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
       leaves STRUCT(label UHUGEINT, depth INTEGER, count BIGINT, volume DOUBLE, density DOUBLE)[],
       rule   STRUCT(label UHUGEINT, axis UTINYINT)[])
```

`cells` are the depth-D counts (the sufficient statistic), and `leaves` are the tree. (`dim` and `max_depth` stand
for d and D: DuckDB STRUCT field names are case-insensitive.) Functions that take a histogram validate it:
leaves must partition the cells, and counts must add up. `cells` is NULL in a histogram made with
`keep_cells := false`; then only the tree is checked. `rule` is NULL except in a histogram made with
`axes := 'data'` (below). A histogram stored before `rule` existed (ten fields) is still accepted by every function,
as one with no rule.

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

`rp_histogram(x, lo, hi, D, priority := 'seb', threshold := NULL, keep_cells := true, axes := 'widest',
guard := 1, noise := 9)`: the aggregate. `priority` is `'seb'` (split
while count > threshold, default 10) or `'spc'` (split while count > n/2 or
(1 - count/n) · vol/root_vol > threshold, default 0.001). `lo`, `hi`, `D`, `priority`, `threshold` and
`keep_cells` must be constants. It returns NULL for no rows (or only NULL rows). Rows that all fall outside the box give a histogram
with `n = 0`, no cells and no leaves, which keeps `n_skipped`, so merges count every skipped row.

The aggregate's states live outside DuckDB's buffer pool, so they are counted in it as they grow (`duckdb_memory()`,
tag `EXTENSION`), reserved before a table doubles: the pool evicts and other operators spill for them, and a state
that does not fit under `memory_limit` stops the query with an error naming `rp_histogram_stream`, whose GROUP BY
spills. So is finalize's sorted copy of the cells.

`keep_cells := false` returns the tree alone, with `cells` NULL. The leaves are the same, and `rp_density`,
`rp_leaves`, `rp_coarsening_path` and `rp_select` give the same results. `rp_to_blob` fails, because storing and
merging need the cells. Use it when there are many distinct cells and you will not merge: at 10⁸ cells the peak
memory of the aggregate fell from 12.5 GB to 8.4 GB.

`axes := 'data'` lets the data choose each node's split axis (an axis-rule paving, [NOTES.md](https://github.com/oluies/duckdb-rp/blob/main/NOTES.md),
Section 21; SparkDensityTree v0.2.0's `AxisRule`). A node is split, as with SEB, while it holds more than `threshold`
points and lies above depth D, along the axis whose two halves' counts differ most. Only axes that keep every side
within `2^guard` of the widest are eligible, and the default axis (the first widest side) is kept unless the better
axis' gain passes the noise gate, `gap^2 > noise * count`. The histogram stores the nodes whose axis differs from the
default in `rule`; `rp_density`, `rp_density_scan`, `rp_leaves`, the coarsening path and `rp_select` with
`'loocv'` or `'penalised'` follow it. It needs `priority := 'seb'` and keys of at most 127 bits (about
`D + d * (guard + 1) <= 127`), and it keeps no cells: `rp_to_blob` and merging fail, `rp_select` with `'mde'` or
`'mde_exact'` fails (its validation cells lie on the default paving), and `rp_l1_distance` and `rp_l1_parts` need
both histograms to have the same rule. `rp_histogram_stream` has no `axes` yet. Store such a histogram in a column
of the current type (from `CREATE TABLE ... AS SELECT rp_histogram(...)`): DuckDB's STRUCT cast drops fields the
target lacks, so inserting it into a column made before `rule` existed loses the rule without an error, and its
leaves are then read as boxes of the default paving.

```sql
-- the structure is on y, the noise on x: the root is cut along y, not x
SELECT rp_histogram(x, [0, 0], [1, 1], 30, threshold := 50, axes := 'data', guard := 2).rule[1] FROM points;
-- {'label': 1, 'axis': 1}
```

At depth D a leaf can hold more points than the rule allows, because it cannot be split further: rp keeps it as a
leaf, where SparkDensityTree v0.2.0 stops with an error (its CHANGES-2026, fix 6). `rp_overfull(h) -> BIGINT`
counts such leaves: those at depth D with count > `threshold` (SEB), or count > n/2 or priority > `threshold`
(SPC). If it is not 0, a larger D would split them; the histogram is still a valid estimate.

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

`h` is usually one histogram for every row, joined in (`FROM points, (SELECT h FROM t)`) or a scalar subquery.
`rp_density` is a macro that reads `h` field by field, so DuckDB leaves the cells out of that join; the join
copies the histogram for every chunk of rows, so a histogram with millions of leaves still costs time per chunk:
`rp_select` it first when its leaves are many. The function underneath, `rp_density_tree(h, x)`, takes the whole
STRUCT.

Because it is a macro, `h` is pasted into it once per field. A column or a scalar subquery costs nothing extra (the
subquery runs once), and in the select list DuckDB computes an expression such as `rp_select(h)` once. In a
`WHERE` clause or inside `TRY(...)` it does not, and the expression runs nine times. Compute the histogram first,
in a table, a CTE or a scalar subquery, or call `rp_density_tree(rp_select(h), x)`, which evaluates its argument
once.

## rp_density_scan

`rp_density_scan(input TABLE, h, x := 'x') -> TABLE(the input's columns, density DOUBLE)`: `rp_density(h, x)`
for every row of `input`, a subquery, with `h` read once for the whole query. `x` names the points' column, a
list of numbers. `h` is evaluated before the query runs, so it cannot be a scalar subquery (DuckDB allows one
subquery per table function, and `input` is it). It is either a query, as a string, that returns the histogram,
or the histogram itself, a variable or a constant:

```sql
CREATE TABLE hist AS SELECT rp_histogram(x, [0, 0], [1, 1], 40) AS h FROM points;
SELECT id, density FROM rp_density_scan((SELECT id, x FROM points), 'SELECT h FROM hist');

SET VARIABLE h = (SELECT rp_histogram(x, [0, 0], [1, 1], 40, keep_cells := false) FROM points);
SELECT id, density FROM rp_density_scan((SELECT id, x FROM points), getvariable('h'));
```

The query is the faster form: it runs once, on a connection of its own, and the histogram is read from its result
with the cells left in storage. It must return one row (none gives NULL densities), and it sees committed tables
only, not the caller's temporary ones, as `rp_histogram_stream`'s query does. At 10⁷ points and 1.4·10⁶ leaves
stored in a table it took 1.1 to 1.9 s, against 1.7 to 2.5 s through a variable and 12 to 13 s with `rp_density`.

Use it for many rows and a histogram of many leaves: `rp_density` gets `h` through a join that copies its leaves
for every chunk of rows. With a variable, keep the cells out of it: build `h` with `keep_cells := false`, or set
`struct_update(h, cells := NULL)`. A variable holds the whole STRUCT, and with the cells `SET VARIABLE` alone took
5.4 to 7.6 s; `rp_select` keeps the cells, so it shortens only the leaves. `x` may be a list or an array of numbers.
The densities are `rp_density`'s, NULL for a NULL `h` (or one whose fields are all NULL), row or coordinate.

A repeated output name gets `_1`, `_2` and so on, as a subquery's columns do. So when the input already has a
`density` column, the new one is `density_1`; to compare two histograms, chain two scans:

```sql
SELECT id, density AS under_a, density_1 AS under_b
FROM rp_density_scan((SELECT * FROM rp_density_scan((SELECT id, x FROM points), getvariable('a'))),
                     getvariable('b'));
```

## rp_leaves

`rp_leaves(h) -> TABLE(label, depth, count, volume, density)`: the leaves, left to right. `h` can be a scalar
subquery, `rp_leaves((SELECT h FROM t))`, or a column, `FROM t, rp_leaves(t.h)`.

## rp_coarsening_path

`rp_coarsening_path(h, tau := 1.0) -> TABLE(step, n_leaves, loglik, penalty, loocv_score)`: every state from the
histogram (step 0) to the root. Each step merges the cherry of least priority. `penalty = n_leaves / tau`.

## rp_select

`rp_select(h, method := 'loocv', tau := 1.0, validation := NULL, k := NULL, xi := 0.1, eps0 := 0.001)`: the state on the path with the least
`loocv_score` (`'loocv'`), the greatest `loglik - penalty` (`'penalised'`), or the minimum distance estimate
(`'mde'`). It keeps the cells, if `h` has them.

`'mde'` is the paper's own method, SparkDensityTree's `getMDE`: it scores `k` states against held-out validation
points, over the Yatracos sets where two of them differ, keeps the best (the coarsest on ties), and zooms in until
the best and the next finer candidate are at most `k / 2` leaves apart. If they still differ by more than one leaf,
a last round scores up to `2 · difference + 1` states one merge apart, from the next finer candidate on, past the
best to coarser states, and returns the best of those. As in getMDE, the states are spaced in merges by a count of
leaves: the first round covers the first `n_leaves - 1` merges from the finest state, which reaches the root only
when no merge moves a lone leaf up, so on a sparse tree (many such merges) the coarse states near the root are
never scored and a much finer state can come back than the path's best. The validation points come as a
histogram on `h`'s root box and depth D, with its cells (the default `keep_cells := true`; its threshold does not
matter), and points outside the box count in the empirical measure's total:

```sql
CREATE TABLE train AS SELECT rp_histogram(x, [0, 0], [1, 1], 30, threshold := 5) AS h FROM points WHERE id % 4 <> 0;
CREATE TABLE val AS SELECT rp_histogram(x, [0, 0], [1, 1], 30) AS h FROM points WHERE id % 4 = 0;
SELECT rp_select(t.h, method := 'mde', validation := v.h) AS h FROM train t, val v;
```

`k` must be at least 4 (getMDE does not end for `k <= 3`, CHANGES-2026 of SparkDensityTree) and at most the
number of leaves of `h`. It picks the same states as the examples notebook's Python port of `getMDE` (checked
in every example); how those compare with the published runs is in the README's tables. It stops on an
interrupt at any stage.

`'mde_exact'` is SparkDensityTree v0.2.0's exact gap search (`l1mde/refined` `Selection.search`), what the book
proves. It walks v0.2.0's own backtrack path, merging the cherry of least count (ties to the least label, which
can order ties differently from `rp_coarsening_path`), scores `k` states spaced by arc length in $L_1$ (default
16), then splits each gap between scored states at its arc midpoint while half its arc exceeds
`max(xi · low, eps0)` (`xi := 0.1`, `eps0 := 0.001`), where `low` is the two ends' scores less twice a deviation
bound fixed from the path's length and the validation count. Every score and test is exact integer arithmetic, and
the state chosen has the least exact score over all the states scored. It takes the same `validation :=` histogram
as `'mde'`. Its cost grows with the square of the states scored, so it suits histograms of thousands of leaves
more than millions. rp's core tests replay 200 cases written by v0.2.0's own code (the same states scored and
chosen, the same leaves). `k := NULL` means each method's default (10 for `'mde'`, 16 for `'mde_exact'`).

## rp_l1_distance, rp_l1_parts

`rp_l1_distance(a, b, at := 'finer') -> DOUBLE`: the L1 distance between the densities of two histograms, the
integral of `|f_a - f_b|` over the root box. It is 0 for the same density and 2 for densities with no overlap;
half of it is the largest difference in probability the two give to any one set. Both histograms need the same
dimension and root box (`lo`, `hi`); their D, priority, threshold, selection and `keep_cells` may differ. Rows
outside the box are not part of either density. NULL if either histogram is NULL or has `n = 0`; different boxes
are an error even then.

`at` is the partition the densities are compared on. `'finer'` takes each region at the finer of the two leaves
covering it, which is the exact integral. `'coarser'` takes it at the coarser leaf, with each histogram's
probability summed over it: it is never more than `'finer'`, and it leaves out differences of resolution, such as
two windows of different sizes whose trees reach different depths.

`rp_l1_parts(a, b, at := 'finer') -> TABLE(label, depth, volume, density_a, density_b, contribution, remainder)`:
the pieces of the comparison, whose `contribution`s add up to the distance. `ORDER BY contribution DESC` shows
where the two differ. A piece is a cell, except with `'finer'` the part of a leaf outside the other histogram's
leaves below it: that row has `remainder = true`, the leaf's label and the volume left over. The label's box is
then the whole leaf, larger than the piece.

```sql
-- how far each minute's density is from the minute before, on selected histograms (see the noise below)
WITH w AS (SELECT minute, rp_select(rp_histogram(x, [0, 0], [1, 1], 30, keep_cells := false)) AS h
           FROM events GROUP BY minute)
SELECT minute, rp_l1_distance(h, lag(h) OVER (ORDER BY minute)) AS shift FROM w;
```

Two histograms of samples from one density are not 0 apart: each has its own sampling noise, which grows with
the number of leaves. Under a count threshold the number of leaves grows with n, so larger windows do not lower
it: two uniform samples on [0, 1]² at D = 30 with the default threshold are 0.43 apart at n = 5,000 and 0.42 at
n = 200,000 (`at := 'coarser'`: 0.41 and 0.40). Selected histograms (`rp_select`) have few leaves: the same pairs
are 0 and 0.006 apart, at the cost of missing shifts smaller than a selected leaf. To judge a shift, compare it
with the distance between two halves of one window, or between windows known to be quiet.

## rp_to_blob, rp_from_blob, rp_merge_states

A versioned, platform-independent binary format (`FORMAT.md` in the repository). `rp_merge_states(a, b)` merges
two blobs exactly, by adding depth-D counts. A histogram without cells (`keep_cells := false`) has no blob. A NULL side counts as empty. Both must have the same box, D,
priority and threshold.

## Settings

`SET rp_max_cells = N`: a `rp_histogram` state holding more than N distinct cells fails with a message, instead
of exhausting memory (0, the default, means no limit).
