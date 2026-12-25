---
title: Anomaly detection
sidebar_position: 5
---

# Anomaly detection

An rp histogram is a density estimate, so a row in a low-density leaf is a rare row. Fit a histogram on data
you trust, choose its size with `rp_select`, and score rows with `rp_density`: the lower the density, the more
anomalous the row. A point outside the histogram's box gets density 0.

A [marimo](https://marimo.io) notebook runs this recipe and compares it with k-means and Isolation Forest, on
synthetic data from 2 to 50 dimensions and on 14 ODDS datasets: [**the notebook, rendered**](https://oluies.github.io/duckdb-rp/anomaly/) (static), or run it
yourself:

```sh
GEN=ninja make release
make odds_data    # the ODDS datasets; without them the real-data section is skipped
RP_EXTENSION=$PWD/build/release/extension/rp/rp.duckdb_extension uvx marimo edit --sandbox notebooks/anomaly_detection.py
```

On the real datasets one rp histogram is not better than Isolation Forest: it is as good on average when it is
fitted on clean rows, and clearly worse when the anomalies are in the rows it is fitted on. An ensemble of small
rp histograms closes most of that gap. The section [Real data](#real-data-14-odds-datasets) has the numbers.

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

## Synthetic data

The notebook's synthetic data has its structure in two columns: a ring, a tight blob and a wide blob. The other
columns are noise. It has three kinds of planted anomaly: points in the hole of the ring, points just outside
the tight blob, and ordinary points with one noise column moved to an extreme value. The data is synthetic with
one seed, and its shapes were chosen to show what a density estimate can do that a distance to a centroid
cannot, so the results show how the methods behave on these shapes; they do not rank the methods on real data.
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

## Real data: 14 ODDS datasets

The notebook also runs on 14 datasets from [ODDS](https://odds.cs.stonybrook.edu/), as
[ADBench](https://github.com/Minqi824/ADBench) packages them, with 3 to 166 columns and 351 to 567,498 rows.
`make odds_data` downloads them from a pinned ADBench commit and checks each file's SHA-256. Each dataset is
scored in two ways. Unsupervised, the usual protocol for these datasets, fits every method on all rows,
anomalies included, and scores the same rows. Clean training fits on 70% of the normal rows and scores the rest
and all the anomalies, which is how the recipe uses rp; its AUC is the mean of three random splits. ROC AUC, the
best of the four methods in bold:

| dataset | columns | rp | rp ensemble | k-means, k = 20 | Isolation Forest | rp, clean | rp ensemble, clean | k-means, clean | Isolation Forest, clean |
|---|---|---|---|---|---|---|---|---|---|
| annthyroid | 6 | 0.66 | 0.70 | 0.66 | **0.82** | 0.84 | 0.86 | 0.80 | **0.92** |
| cardio | 21 | 0.65 | 0.87 | 0.75 | **0.94** | 0.91 | **0.96** | **0.96** | **0.96** |
| cover | 10 | 0.73 | 0.90 | **0.92** | 0.88 | 0.96 | 0.95 | **0.97** | 0.87 |
| http | 3 | 0.05 | 0.99 | 0.09 | **1.00** | 0.99 | **1.00** | **1.00** | 0.99 |
| Ionosphere | 32 | 0.80 | **0.92** | 0.89 | 0.84 | 0.91 | **0.98** | **0.98** | 0.92 |
| mammography | 6 | 0.85 | 0.84 | 0.79 | **0.86** | **0.88** | **0.88** | 0.87 | **0.88** |
| musk | 166 | 0.89 | **1.00** | 0.78 | **1.00** | 0.96 | **1.00** | **1.00** | 0.97 |
| PageBlocks | 10 | 0.79 | **0.91** | 0.80 | 0.90 | 0.91 | 0.94 | **0.95** | 0.92 |
| satellite | 36 | 0.47 | **0.72** | 0.65 | 0.67 | 0.83 | 0.84 | **0.86** | 0.80 |
| satimage-2 | 36 | 0.43 | **1.00** | 0.85 | 0.99 | 0.96 | **1.00** | **1.00** | 0.99 |
| shuttle | 9 | 0.65 | 0.99 | 0.54 | **1.00** | 0.99 | 0.99 | 0.99 | **1.00** |
| smtp | 3 | **0.94** | 0.88 | 0.89 | 0.90 | **0.93** | 0.89 | 0.86 | 0.90 |
| thyroid | 6 | 0.91 | 0.95 | 0.91 | **0.98** | 0.95 | 0.98 | 0.97 | **0.99** |
| Wilt | 5 | **0.47** | 0.35 | 0.37 | 0.45 | **0.55** | 0.40 | 0.41 | 0.51 |
| **mean** | | 0.66 | 0.86 | 0.71 | **0.87** | 0.90 | **0.91** | 0.90 | 0.90 |

Fitted on all rows, one rp histogram is the weakest. A histogram counts whatever is in the rows it is fitted on,
and where the anomalies come in groups of near or exact copies they form dense leaves of their own. In http the
attacks are such a group, and rp scores them as the most normal rows (AUC 0.05). Isolation Forest builds each
tree on a sample of 256 rows, so a group of copies is small in every tree.

### An ensemble of small histograms

The rp ensemble takes the same way out: 50 histograms, each fitted on 256 rows drawn at random (or on all the rows,
where there are fewer), and the score of a row is the mean of its $-\ln$ density over the 50. Four details make it
work:

- **A fixed depth limit**: D = 20, for samples of 256 rows. Copies cannot be split apart, so without the limit their
  leaf reaches the depth limit (100 in the notebook's single histogram), and its density swamps the mean.
- **A random box per histogram**: [-u, 2 - u) on each axis of the unit cube, with u uniform, so the midpoints fall in
  a different place in each histogram. At D = 16 this step raised the mean from 0.75 to 0.86.
- **A random column order per histogram**: rp splits equal sides in column order, so at depth 20 a histogram splits
  at most 20 columns. Without the random order the ensemble ignored every column after the 20th: on musk, 146 of
  166. It changes the mean little, but it lets a row that is unusual only in a late column stand out.
- **Empty regions graded by their size**: rp keeps only non-empty leaves, so a row in an empty region has density
  0; with 256 rows that is about 6 to 9% of the normal rows in each histogram. Such a row gets the empty cell it
  falls in instead, one level below the deepest node of the tree on its path: a pseudo-density of
  0.5 / (n vol(cell)), with n the rows the histogram was fitted on.

Fitted on all rows, the ensemble averages 0.86, against 0.66 for one histogram and 0.87 for Isolation Forest, and it
scores http 0.99. That is one random seed. Over three seeds the ensemble averaged 0.859 to 0.864 and Isolation
Forest 0.873 to 0.879, so Isolation Forest stays slightly ahead. At every seed the ensemble is better on cover,
Ionosphere and satellite, and worse on annthyroid, Wilt, cardio, mammography, thyroid and smtp. Fitted on clean
rows it averages 0.91. It relies on the sampling as Isolation Forest does: a group of copies that is more than
about 1/256 of the rows still has several members in every sample and forms a dense leaf (with 2% copies of one
point in a planted example, the ensemble's AUC on them was 0.03). The notebook's `rp_ensemble_scores` is the implementation,
in SQL calls from Python.

Fitted on clean rows, the methods have about the same mean, and each is the best on some datasets. rp goes from
0.05 to 0.99 on http. On the five datasets with more than 10 columns, 5 principal components and the
reconstruction error, as in the PCA section, raise rp's mean from 0.65 to 0.84 unsupervised and from 0.92 to 0.93
with clean training.

So fit on rows known to be normal. Then one histogram keeps rp's other strengths: it runs in SQL over data of any
size, its models merge exactly across partitions, and its densities can be read and checked leaf by leaf. When there
are no clean rows, use the ensemble or Isolation Forest, which is slightly better on these datasets. The ensemble
still runs in SQL, but its models have different boxes and no cells, so they do not merge, and a row in an empty
region is scored from the size of that region, not from a leaf.
