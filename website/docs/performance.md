---
title: Performance
sidebar_position: 5
---

# Performance

Benchmarks (`benchmark/run.sh`) are in
[benchmark/README.md](https://github.com/oluies/duckdb-rp/blob/main/benchmark/README.md): 10⁶ to 10⁸ points,
d = 2 and d = 10, uniform data and a Gaussian mixture, wall time and peak memory, the aggregate against the
`GROUP BY` path.

The number that decides cost and memory is the number of **distinct depth-D cells**. With a fine D in high
dimension, nearly every point gets a cell of its own (`cells / n` close to 1). The result then carries about
70 bytes per point, and the coarsening path has about $(D - \log_2 n)$ steps per point. Choose D for the
resolution you need, not as large as possible.
