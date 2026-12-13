---
title: Introduction
sidebar_position: 1
slug: /
---

# rp: regular paving histograms for DuckDB

`rp` builds **adaptive multivariate histograms** in SQL: the distributed estimator of Sainudiin, Tucker &
Wiklund, [*Scalable Multivariate Histograms*](https://arxiv.org/abs/2012.14847). The root box is bisected
again and again on its first widest side, and the cells of a binary tree adapt to where the data is.

```sql
SELECT rp_histogram(x, [0, 0], [1, 1], 30, threshold := 20) AS h FROM points;
```

- **One pass.** Every point gets its depth-D cell once. The tree, its coarsening path and the model selection
  come from the aggregated `(cell, count)` table, without another pass over the data.
- **Parallel and exact.** Partial counts combine by label, so the result is the same on any number of threads.
  Histograms of separate data sets merge exactly (`rp_merge_states`).
- **Smoothing.** `rp_select` picks the state on the coarsening path with the least leave-one-out CV score, or
  the greatest penalised likelihood.
- **Checked against the reference.** `make compare_reference` runs the Scala/Spark reference next to rp, and the
  leaves, paths and scores agree exactly.

Read [Getting started](./getting-started.md), then [rp explained](./explained.md) for the formulas, or try the
[playground](https://oluies.github.io/duckdb-rp/demo/playground.html) in the browser.
