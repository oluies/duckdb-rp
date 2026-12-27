# Ephyra bug hunt: rp (test/ephyra)

A property-based harness for the rp extension with [Ephyra](https://github.com/datadog-labs/ephyra), after
duck-emeans' `test/ephyra` (MIT). Each case runs one script in a fresh `duckdb` CLI process
(`build/release/duckdb -unsigned`, `LOAD` the release build), so a crash or hang ends only that case.

```sh
cd test/ephyra
cargo test --release -- --test-threads=4          # EPHYRA_TESTS, EPHYRA_SEED, EPHYRA_FAILURES=n
```

## Properties, and where each expectation comes from

| | Property | Oracle | Source of the expectation |
|---|---|---|---|
| P0 | No INTERNAL/FATAL error, no stray stderr, no signal, no hang, in any case | crash | universal |
| P1 | `rp_cell` per point, `rp_histogram`'s `n`, `n_skipped`, cells, leaves (labels, depths, counts, volumes, densities), `rp_coarsening_path` (every step's `n_leaves`, `loglik`, `penalty`, `loocv_score`) and `rp_select` (both methods) equal an independent model (`src/model.rs`) | reference model | NOTES.md Sections 1-6 and Decisions 1-4; FORMAT.md; docs "rp explained" Sections 1-10 |
| P2 | The blob of one aggregate on 1 thread = on 4 threads = `rp_histogram_stream` = the parts' blobs merged with `rp_merge_states` (any partition, any order) = `rp_to_blob(rp_from_blob(blob))` | differential | README ("the result is the same on any number of threads"; "Histograms of separate data sets merge exactly"); docs functions ("the same histogram"); FORMAT.md ("round-trips exactly") |
| P3 | Mutated blobs (bit flips, truncation, splices, edited counts and labels) and mutated histogram STRUCTs (`struct_update` of each field) given to `rp_from_blob`, `rp_merge_states`, `rp_density`, `rp_leaves`, `rp_coarsening_path`, `rp_select`, `rp_to_blob`, `rp_l1_distance`, `rp_l1_parts`: an Invalid Input error or a result that is itself valid (leaves partition the cells, counts sum to n, densities integrate to 1) | crash + invariant | FORMAT.md, "Validation on read": rp_from_blob "rejects with an error, and never crashes on, any blob that is not exactly of this form"; docs functions: "Functions that take a histogram validate it" |

The model (`src/model.rs`) is written from the documents, not from the C++: first widest side with ties to
the lowest index, `mid = (lo + hi) / 2` on the current box, `x >= mid` right, closed root box; SEB
`count > t`, SPC `count > n/2 || (1 - c/n) 2^-depth > t`; cherries merged least priority first, ties to the
leftmost cherry (its leftmost depth-D cell, then its label; rp's NOTES.md Section 15, since 2026-12-23); `loglik = sum c ln(c / (n v))`, `loocv = sum (c/n)^2/v - 2 c (c-1)/(v n (n-1))`; selection least LOO
or greatest `loglik - m/tau`, earliest on ties. Floating comparisons: exact for labels and counts; densities
and volumes to 1e-12 relative (rp's volume is a normalised mantissa-exponent product); path scores to 1e-9
relative or 1e-12 of the path's scale; a selection is accepted if its state's score is within 1e-9 of the
model's best (near-ties may round either way).

## Triage log

Build tested: `build/release` of commit `4486650` (DuckDB v2.0.1). Oracle sanity: with the model's `>=` changed
to `>`, P1 failed at once and shrank to one point exactly on a midpoint (-500000 in [-1e6, 0], D = 1).

| Signature | Seen | Verdict | Notes |
|---|---|---|---|
| `p3:inconsistent:*` | 9 of 45 (first run) | **test bug** | `sum(count)` over BIGINT is a HUGEINT, which the CLI's JSON prints as a string; the property parsed it as a number. Fixed (`::BIGINT`). |
| `p1:path_step` | 27/3000, 28/3000 | **test bug** (precision) | `loocv_score` off by 1.3e-9 relative at D = 81: rp keeps the scores as compensated running sums, exact to about epsilon times the largest terms carried along the path (deep cells, volumes near 1e-24, LOO terms near 5e23), not times the current value; the model re-sums each step. Tolerances now scale with the path's largest sum of term magnitudes. Labels, counts and log-likelihood agreed exactly. |
| `p3:error_type:catalog` | 2/2000 (after the fixes) | **test bug** | A STRUCT edit (`e.label * 2` at D = 127) overflowed UHUGEINT, so DuckDB refused the setup statement and every later section missed its table. The property now checks setup first and discards a case whose SQL mutation DuckDB itself refuses. |
| `p2:merged` | 13/1200, 18/1200 | **real bug, F1** | See below. Masked narrowly in `tests/paths.rs` (the merged comparison ignores `n_skipped` only). |

### F1: rp_merge_states loses n_skipped of a part with no point in the box

- Expected: README, "Histograms of separate data sets merge exactly".
- Actual: a part whose rows all fall outside the box gives NULL, as documented (docs, functions: "It returns NULL
  when no point falls in the box"), and its `n_skipped` is lost: merging the parts' blobs gives `n_skipped` 0
  where one aggregate over all rows gives 1. `n`, cells and leaves are right.
- Minimal input (shrunk): 2D box [-1, 999999] x [0.25, 3.25], D = 1; rows (573388.59, 3.2500000000000004) (one ulp
  above hi, skipped) and (749999.0000000001, 1.7499999999999998); the first row alone in a part.
- Reproducer: `repro/f1_merge_loses_skipped.test` (sqllogictest; outside `test/sql`, so CI does not run it):
  `./build/release/test/unittest --test-dir . test/ephyra/repro/f1_merge_loses_skipped.test` fails with
  `n_skipped` 0 against 1.
- Fix options (a decision for the maintainer): return a histogram with `n = 0`, no cells and no leaves when rows
  were seen but none fell in the box (changes the documented NULL), or keep NULL and document that merges count
  `n_skipped` only from parts with a point in the box.
- **Fixed** (the maintainer chose `n = 0`): `rp_histogram` and `rp_histogram_stream` return NULL only for no rows
  or only NULL rows. The reproducer moved into the suite (`test/sql/rp_merge.test`, plus expectations in
  `rp_histogram.test` and `rp_stream.test`); the model expects the new behaviour; P2 runs unmasked.

### Second round (after the test fixes)

P1: 3 seeds x 3000 cases, all passed. P2 (F1 masked): 3 seeds x 1500, all passed. P3: 2 seeds x 2500, all
passed. Reach: the root split in about 75% of cases, paths of more than 3 steps in 74%, rows skipped in 52%,
several parts merged in 80%, mutated STRUCTs accepted (and checked consistent) in 13%.

### Found by the code reviews running alongside (CodeRabbit, by directory), confirmed here

- **F2: undefined behaviour in leaf validation.** `CheckLeaves` computes a leaf's descendant range before
  checking its label: a zero label has depth -1, passes the depth guard, and at D = 127 needs `Shl(128)`, a
  64-bit shift by 64. Reproducer: `repro/f2_zero_label_ub.cpp`; UBSan: `rp_label.cpp:26:20: runtime error: shift
  exponent 64 is too large for 64-bit type`. P3 did not reach it: its random byte flips never produced a valid
  leaf followed by a label-0 leaf at D = 127 (a generator gap: P3 now also writes whole labels).
  **Fixed**: `CheckLeaves` checks each leaf (label, depth, count) before computing its range; regression test in
  `test/core/test_hist.cpp` (runs under UBSan in `make test_core`).
- **F3: rp_histogram_stream is not interruptible while DuckDB counts.** In DuckDB 2.0.1
  `PreparedStatement::Execute` blocks until the query completes (`Submit` is the non-blocking form), so the
  task-by-task `Drive` loop only starts after the counting is done. `test_interrupt` passed because its
  interrupt landed in a later phase. `Connection::CreateInternal(ClientContext &caller)` exists in 2.0.1 and
  carries the caller's interrupts and deadline into the child connection.
  **Fixed**: the counting runs on `Connection::CreateInternal(context)`, and an interrupted result becomes the
  caller's interrupt. Regression case in `test/python/interrupt.py` ("while DuckDB counts": 150M rows, 16 cells),
  which failed before the fix (stopped 7.13 s after the interrupt) and now stops within 0.01 s.

### After the fixes

P1 300, P2 3 seeds x 1500 unmasked (merging byte-identical to one aggregate, `n_skipped` included), P3 3 seeds
x 2000 with the whole-label mutation: all passed.

## Third round (2026-12-19): the new counting and merging paths

Build tested: `main` at `478af55` (DuckDB v2.0.1), after #21 (rp_density, blob reader), #22 (rp_density reads only
the tree), #26 (dense counting for D <= 26, checked merges), #29 (flat tables and radix sort for D 27..63) and #30
(Absorb keeps thread tables; parallel partitioned merge at finalize; rp_max_cells checked at finalize).

P2's cases have at most 120 rows: one row group, so `SET threads = 4` runs one thread state and no Combine, and
no case reaches Absorb, the parallel merge (2^20 entries and up) or the moved rp_max_cells check. P4 to P6 use
data generated in SQL (hash of seed, row, coordinate) with 10^3 to 2.5·10^6 rows, so several thread states form.

| | Property | Oracle | Source of the expectation |
|---|---|---|---|
| P4 | The blob of `rp_histogram` on 1 thread = on T threads (2, 4, 8, 18) = `rp_histogram_stream`; per group of a `GROUP BY`, 1 thread = T threads | differential | README ("the result is the same on any number of threads"); docs functions: rp_histogram_stream gives "the same histogram"; NOTES.md Section 13 ("byte for byte") |
| P5 | With `SET rp_max_cells = M`, `rp_histogram` on T threads fails with "more than rp_max_cells = M" exactly when the histogram has more than M distinct cells (M = cells - 1 and M = cells) | metamorphic | docs functions, Settings: "a rp_histogram state holding more than N distinct cells fails with a message"; once combined, one state holds every cell |
| P6 | `rp_density(h, x)` = the density of the leaf whose descendants include `rp_cell(x, lo, hi, D)`, 0 when no leaf does or x is outside the box, NULL for a NULL or NaN coordinate; the same with the cells replaced by an empty list | reference (SQL lookup) | docs functions: rp_density "is 0 in empty regions and outside the box, and NULL for a NaN or NULL coordinate"; rp_density.cpp and test/sql (#22): rp_density reads no cells |

Reach is measured per case (`ephyra::cover`): dense (D <= 26 and at least 2^D/8 cells), flat (D 27..63), several
thread states (T > 1 and more than one row group), the parallel merge (flat, several states, 10^6 cells or more),
deep labels (D >= 64).

### Third round: results

P4 also checks that the GROUP BY groups' blobs merged with `rp_merge_states`, in ascending and descending order,
equal the whole table's blob (README: "Histograms of separate data sets merge exactly"; docs functions:
rp_merge_states "merges two blobs exactly ... A NULL side counts as empty"). The special rows include NULL rows,
NULL, NaN and infinite coordinates, points just outside the box and on its upper edge.

| Run | Cases | Result |
|---|---|---|
| P1, P2, P3 (retest on `478af55`), seed 20261219 | 800 each | all passed |
| P4 to P6, seed 2 | 150 | all passed |
| P4 to P6, seeds 3, 4, 5 (merged parts from seed 4 on) | 250 each | all passed |
| P4 to P6 with NaN and infinite coordinates, seeds 6, 7 | 250 each | all passed |

Reach over seeds 3 to 7: dense counting 25 to 31%, flat tables 44 to 49%, several thread states on flat tables
(Absorb) 29 to 32%, the parallel merge 13 to 14%, deep labels (D >= 64) 7 to 8%, several parts merged 61 to 66%.
Checked by hand with a scratch build that logged both paths (reverted): a "parallel merge" case (2.5·10^6 rows,
D = 50, 8 threads) had Absorb keep 7 tables and MergeParts merge 2.5·10^6 entries on 8 threads.

Oracle sanity: P6's lookup with the wrong depth (D - 1 for D) flagged 399 of 400 densities; P5 by hand: 4,063 cells
pass at rp_max_cells = 4,063 and fail with the documented message at 4,062.

| Signature | Seen | Verdict | Notes |
|---|---|---|---|
| `p4:error:threads1` (first smoke run) | 1 of 1 | **test bug** | The seed is shifted 48 bits into a UBIGINT and was drawn up to 10^6: DuckDB refused the setup ("Overflow in left shift"), and every section missed its table. Seeds now stay below 2^16, and P4 checks setup errors first (`p4:setup`). |
| `crash:raw:estimate_rows_read_range` | 1 of 12 | **test bug** | In agent mode (`AI_AGENT=1`) the CLI prints "estimate: ..." and "progress: ..." lines on stderr before long queries; the driver took them for stray stderr. It now skips them, as it skips the agent-mode banner. P1 to P3 never ran a query long enough to see one. |

No real bug found in this round: the new paths (#21, #22, #26, #29, #30) agreed with the single-threaded
aggregate, with `rp_histogram_stream`, with merged parts, with a lookup of `rp_density`, and with the documented
`rp_max_cells` rule, in 1,400 large cases. Not covered: `rp_histogram_stream` with spill (no case exceeded memory),
merges whose counts wrap 64 bits (covered by the core tests only), and D in 27..63 with more than 2.5·10^6 rows.


## Fourth round (2026-12-20): rp_coarsening_path and rp_select on large histograms

Build tested: `main` at `478af55`, as in the third round. P1 compares the path with `model::path`, which recomputes
every cherry's priority at every step and is quadratic: it stays below a few hundred leaves. P7 reaches histograms
with up to 10^6 leaves through `model::fast_path`, a heap of cherries with running, compensated (Neumaier) sums of
loglik and loocv. `tests/model_self.rs` checks `fast_path` against `model::path` on P1's cases, step by step,
including the leaves of every state (`model::state_at`).

| | Property | Oracle | Source of the expectation |
|---|---|---|---|
| P7 | `rp_coarsening_path(h, tau)` has one step per merge plus the histogram, with the model's n_leaves, loglik, penalty = n_leaves / tau and loocv at every step; `rp_select(h, method, tau)` returns the earliest best state of that path (least loocv, or greatest loglik - penalty) with the leaves of that state; `rp_select` of its own result returns the same blob | reference (`model::fast_path`) and metamorphic (idempotence) | docs functions: rp_coarsening_path "every state from the histogram (step 0) to the root. Each step merges the cherry of least priority. penalty = n_leaves / tau"; rp_select "the state on the path with the least loocv_score ('loocv'), or the greatest loglik - penalty ('penalised')"; NOTES.md Section 6 (ties: the earliest state) |

The cases are P4's large cases with at most 3·10^5 rows and one group, plus a scenario (30 %) with 3·10^5 or
1.1·10^6 uniform rows, depth 20 to 40 and SEB threshold 3, so that the tree splits into many leaves; tau is 0.25, 1,
4 or 100. Values compare within 10^-9 relative, or 10^-12 of the largest magnitude on the path (the sums run over up
to 10^6 terms in a different order). rp's chosen step is taken from rp's own path; the model's score at that step
must equal the model's best within the same tolerance, so a near-tie decided differently by rounding is not a failure,
but a choice of a worse state is.

### Fourth round: results

| Run | Cases | Result |
|---|---|---|
| `model_self` (fast_path = path), seeds 3, 4, 5 | 2,000 each | all passed |
| P7, seeds 1, 2 (smoke) | 10, 30 | all passed |
| P7, seeds 3, 4, 5 | 150 each | all passed |

Reach over seeds 3 to 5: histograms with 1,000 leaves or more 48 to 59 %, with 10^5 leaves or more 29 to 37 %, SPC
12 to 17 %; every case had a non-empty histogram.

Oracle sanity: with the model's tie order reversed (the later cherry first), P7 failed on its first case
(`p7:path_step`); the model was restored. During development `model_self` failed once on a depth-69 case with a
tolerance scaled by the current step's magnitude (a 5·10^-12 difference); it now scales by the path's largest
magnitude, as P1 does. This was a test bug.

No real bug found: on histograms of up to 10^6 leaves, `rp_coarsening_path` merged the same cherries in the same
order as the model, and `rp_select` chose the earliest best state of that path with the right leaves, for both
methods and four values of tau. Not covered: histograms with more than about 10^6 leaves (the run time of the path
and of the model), and paths where two cherries' priorities differ only in the last bits of a double, beyond what
the tie order check reaches.

## Fifth round (2026-12-23): rp_l1_distance

| | Property | Oracle | Source of the expectation |
|---|---|---|---|
| P8 | For two histograms of one box with their own D, priority, threshold and points, `rp_l1_distance(a, b)` and `rp_l1_distance(a, b, at := 'coarser')` equal the model (`model::l1`); the distance is symmetric, at most 2, the coarser at most the finer; `rp_l1_parts`' contributions add up to it; NULL when either histogram is NULL or has n = 0 | reference (`model::l1`) and metamorphic | rp's NOTES.md Section 16; docs functions: rp_l1_distance |

`model::l1` works in probabilities, so the root volume never enters: at the finer leaf a recursion from the root,
where a node inside a leaf of each histogram (or of one, with no leaf of the other below it) adds |P_a - P_b| and any
other node splits; at the coarser leaf the leaves of either histogram in no leaf of the other. It shares nothing with
rp's merge of runs. The pairs are `gen::pair`: P1's cases, and a second histogram on the first one's box.

### Fifth round: results

| Run | Cases | Result |
|---|---|---|
| P8, seeds 1, 2, 3 | 300 each | all passed |
| P8, seeds 1, 2, 3 (retest after the review's binding fixes) | 300 each | all passed |
| P3 with `rp_l1_distance` and `rp_l1_parts` added, seeds 1, 2, 3 | 300 each | all passed |

Build tested: `build/release` of `l1-reference` after `3fac2dc` (main merged in) with the binding fixes (a NULL
histogram before `at`; different boxes an error even when a histogram is empty), DuckDB v2.0.1. The first P8 row
is the round's original run.

Oracle sanity: with the absolute value dropped from the model's finer sum, P8 failed on its first case
(`p8:finer`); the model was restored.
