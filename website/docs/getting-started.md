---
title: Getting started
sidebar_position: 2
---

# Getting started

Build the extension (DuckDB v2.0.1 is a git submodule):

```sh
git clone --recurse-submodules https://github.com/oluies/duckdb-rp && cd duckdb-rp
GEN=ninja make release
./build/release/duckdb -unsigned
```

```sql
LOAD 'build/release/extension/rp/rp.duckdb_extension';

-- 10 000 points from two Gaussian blobs in the unit square
CREATE TABLE points AS
SELECT [0.3 + 0.4 * (i % 2) + 0.08 * sqrt(-2 * ln(random())) * cos(2 * pi() * random()),
        0.5 + 0.12 * sqrt(-2 * ln(random())) * cos(2 * pi() * random())] AS x
FROM range(10000) r(i);

-- the histogram: cells split while they hold more than 20 points, down to depth 30 at most
CREATE TABLE h AS SELECT rp_histogram(x, [0, 0], [1, 1], 30, threshold := 20) AS h FROM points;

-- its leaves, left to right
SELECT * FROM rp_leaves((SELECT h FROM h)) LIMIT 5;

-- the density at a point
SELECT rp_density(h, [0.3, 0.5]) FROM h;

-- the coarsening path, and the state with the least leave-one-out CV score
SELECT step, n_leaves, loocv_score FROM rp_coarsening_path((SELECT h FROM h)) ORDER BY loocv_score LIMIT 3;
SELECT len((rp_select(h)).leaves) FROM h;

-- store it, and merge histograms of separate data sets
SELECT rp_to_blob(h) FROM h;
```

Points outside the root box `[lo, hi]`, or with a NaN or NULL coordinate, are counted in `n_skipped`. `D` is at
most 127. For data with many distinct cells, or larger than memory, see
[`rp_histogram_stream`](./functions.md#rp_histogram_stream).
