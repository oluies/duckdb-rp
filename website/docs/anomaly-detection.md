---
title: Anomaly detection
sidebar_position: 5
---

# Anomaly detection

An rp histogram is a density estimate, so a row in a low-density leaf is a rare row. Fit a histogram on data
you trust, choose its size with `rp_select`, and score rows with `rp_density`: the lower the density, the more
anomalous the row. A point outside the histogram's box gets density 0.

A [marimo](https://marimo.io) notebook runs this recipe and compares it with k-means and Isolation Forest from 2
to 50 dimensions: [**the notebook, rendered**](https://oluies.github.io/duckdb-rp/anomaly/) (static), or run it
yourself:

```sh
GEN=ninja make release
RP_EXTENSION=$PWD/build/release/extension/rp/rp.duckdb_extension uvx marimo edit --sandbox notebooks/anomaly_detection.py
```

## The recipe

For a table `events` with numeric columns `a`, `b` and `c`:

```sql
-- 1. the box: min and max of each column on the training data
CREATE TABLE box AS
SELECT [min(a), min(b), min(c)] AS lo, [max(a), max(b), max(c)] AS hi FROM events;

-- 2. the points scaled into the unit cube
CREATE VIEW pts AS
SELECT id, list_transform([a, b, c], lambda v, i: (v - lo[i]) / (hi[i] - lo[i])) AS x
FROM events, box;

-- 3. the histogram, its size chosen by leave-one-out CV
CREATE TABLE model AS
SELECT rp_select(rp_histogram(x, [0.0, 0.0, 0.0], [1.0, 1.0, 1.0], 60, threshold := 10),
                 method := 'loocv') AS h
FROM pts;

-- 4. score: the lowest densities are the most anomalous
SELECT id, rp_density((SELECT h FROM model), x) AS density
FROM pts ORDER BY density LIMIT 20;
```

rp splits the widest side of a box, so the columns are scaled first; otherwise the column with the largest
units gets most of the splits. To score new rows, scale them with the same `box`. A row outside the training
range then lies outside the unit cube and gets density 0. To use `-ln(density)` as a score, treat density 0 as
the highest score. A threshold at a low percentile of the training rows' densities turns the score into a flag.

## How it compares

The notebook's test data has its structure in two columns: a ring, a tight blob and a wide blob. The other
columns are noise. It has three kinds of planted anomaly: points in the hole of the ring, points just outside
the tight blob, and ordinary points with one noise column moved to an extreme value. The data is synthetic with
one seed, so the results show how the methods behave on these shapes; they do not rank the methods on real data.
ROC AUC over all three kinds, with 200,000 training points (1 is perfect, 0.5 is chance):

| dimensions | rp | k-means, k = 3 | k-means, k = 20 | Isolation Forest |
|---|---|---|---|---|
| 2 | **0.99** | 0.45 | 0.98 | 0.91 |
| 5 | **0.99** | 0.54 | 0.73 | 0.70 |
| 10 | **0.83** | 0.59 | 0.68 | 0.64 |
| 20 | 0.62 | 0.61 | **0.64** | 0.60 |
| 50 | 0.57 | 0.60 | **0.63** | 0.56 |

Up to about 10 dimensions rp is the best of the three on this data. k-means puts a centroid in the ring's hole,
so with k = 3 it scores points there worse than chance (0.21 at 2 dimensions, against 0.999 for rp). k-means
also uses one distance scale everywhere, so it misses points near the tight blob that would be ordinary in the
wide blob; rp's density adapts to each region. LOO-CV chooses the size of the histogram, so there is no k.

From 20 dimensions on, all the methods are close to chance. A split halves one side of a box, and in the unit
cube the splits go round the dimensions in turn, so at depth $D$ each dimension is cut about $D/d$ times: about
twice at $d = 50$ with the depth limit of 127. A histogram also needs a number of points that grows
exponentially with the dimension. Distance-based methods keep one advantage: a single extreme coordinate moves
the distance to a centroid a long way, so k-means finds those points in any dimension.

## PCA first

With many columns, project them onto a few principal components and run rp on those. Anomalies that differ
only in the dropped directions are invisible after the projection, so also score the reconstruction error (the
squared distance from the PCA subspace) and flag a row when either score ranks it high. At 50 dimensions:

| features | method | ROC AUC, all kinds |
|---|---|---|
| the 50 columns | rp | 0.57 |
| 2 components | rp | 0.82 |
| 2 components | k-means, k = 20 | 0.81 |
| 2 components | rp and the reconstruction error | **0.93** |
| 5 components | rp | 0.81 |
| 5 components | k-means, k = 20 | 0.53 |
| 5 components | rp and the reconstruction error | **0.92** |
| 10 components | rp and the reconstruction error | 0.85 |

More components did worse: at 10, half the splits go to noise directions again. Two components explain only 18%
of the variance here and work best, so choose $k$ for the structure rather than the explained variance. PCA
found the structure because the structured columns have the largest variance. In real data the interesting
structure can lie in low-variance directions, which PCA discards; try a few values of $k$ on known or planted
anomalies first.

DuckDB has no eigendecomposition, so fit the components elsewhere and store them in a table
`pca(mean DOUBLE[], comps DOUBLE[][])`. The projection and the reconstruction error are then dot products:

```sql
WITH c AS (SELECT id, list_transform(x, lambda v, j: v - mean[j]) AS xc, comps FROM points, pca)
SELECT id,
       list_transform(comps, lambda w: list_inner_product(xc, w)) AS z,           -- the k coordinates
       list_inner_product(xc, xc)
         - list_sum(list_transform(comps, lambda w: list_inner_product(xc, w) ^ 2)) AS resid
FROM c;
```

The notebook checks this query against scikit-learn. Scale `z` into the unit cube with the training range and
fit rp on it as in the recipe.
