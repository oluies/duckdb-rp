---
title: Performance
sidebar_position: 5
---

# Performance

Benchmarks (`benchmark/run.sh`) are in
[benchmark/README.md](https://github.com/oluies/duckdb-rp/blob/main/benchmark/README.md): 10⁶ to 10⁸ points,
d = 2 and d = 10, uniform data and a Gaussian mixture, wall time and peak memory, the aggregate against the
`GROUP BY` path.

Highlights (Apple M5 Pro, 18 cores):

| points | d | D | path | cells / n | wall s | peak RSS |
|---|---|---|---|---|---|---|
| 10⁸ uniform | 2 | 20 | aggregate | 0.01 | 34.9 | 296 MiB |
| 10⁸ mixture | 10 | 20 | aggregate | 0.0003 | 32.0 | 50 MiB |
| 10⁸ uniform | 10 | 60 | stream | 1.0 | 34.3 | 12.9 GiB |
| 10⁷ uniform | 10 | 60 | stream / aggregate | 1.0 | 3.2 / 10.1 | 1.7 / 1.4 GiB |

The number that decides cost and memory is the number of **distinct depth-D cells**. With a fine D in high
dimension, nearly every point gets a cell of its own (`cells / n` close to 1). The result then carries about
70 bytes per point, and the coarsening path has about $(D - \log_2 n)$ steps per point. Choose D for the
resolution you need, not as large as possible.
