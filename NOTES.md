# NOTES: rp (regular paving histograms) for DuckDB

Sources read in full:

- **Reference implementation**: https://gitlab.com/tilowiklund/distributed-histogram-trees
  (Apache-2.0, Tilo Wiklund; commit `e42af49`, Scala 2.11 / Spark 2.2). File paths below are relative to
  `src/main/scala/` unless noted.
- **Paper**: Sainudiin, Tucker, Wiklund, *Scalable Multivariate Histograms*, arXiv:2012.14847v1 (the only
  version). **The arXiv PDF is truncated**: it stops after 6 pages, mid-sentence ("Thus, we") in the
  SEB-PQMC paragraph. The SPC definition, smoothing, LOO-CV and Section 3 ("Going distributed") are
  missing from the PDF, though they are in the LaTeX source (`arxiv.org/e-print/2012.14847`,
  `SparkDensityTree.tex`, 2164 lines). Line numbers `tex:N` below refer to that file. Text inside
  `\comment{...}` is macro'd out of the PDF (`\newcommand{\comment}[1]{}`, tex:71) and is marked as such.
- **The book**, from SparkDensityTree v0.2.0 on: R. Sainudiin, *ScaSCatBiT: Scalable Sparse Catalan Binary Trees
  for Reliable, Statistical and Distributed Computing*, https://vake.works/books/ScaSCatBiT/. It combines and
  extends the paper and the theses; SparkDensityTree v0.2.0 (Sections 15 to 18) cites its results by name
  (Dfn-RootBoxR, Cor-CoarsenEvery, Lem-CellIndex, ...).
- **SparkDensityTree** https://git.vake.works/lamastex/SparkDensityTree, mirrored to
  https://github.com/lamastex/SparkDensityTree (Apache-2.0), and **ProveDog** https://git.vake.works/lamastex/provedog,
  mirrored to https://github.com/lamastex/provedog (Apache-2.0), the Lean 4 proofs whose `vectorwriter` writes the
  shared test vectors. Checked 2026-12-28: both hosts' heads are SparkDensityTree `81bd27c` (v0.2.0, the commit rp
  pins) and ProveDog `87a3fbf`, one commit after v0.1.0 that adds only a Dockerfile and README text, so the
  vectors v0.2.0 ships are still ProveDog's output.

## 1. Cell labelling scheme

Reference `NodeLabel.scala`, paper tex Sect. 3 (last part):

- Root = 1, `left(n) = 2n`, `right(n) = 2n + 1` (NodeLabel.scala:28-29). Paper: "an initial 1 followed by
  the unique path from the root node; left steps are encoded by 0 and right steps are encoded by 1".
- `depth = lab.bitLength - 1` (NodeLabel.scala:45): the index of the most significant bit.
- `ancestor(k) = lab >> k` (k levels up); `truncate(toDepth) = ancestor(depth - toDepth)` (NodeLabel.scala:34,46).
- Left-to-right order of leaves (`isStrictLeftOf`, NodeLabel.scala:88):
  `a.truncate(b.depth).lab < b.truncate(a.depth).lab`. For our sorted leaf lists we use the equivalent
  order "label left-aligned to a common depth", which for leaves of one tree (no ancestor pairs) equals
  that order.
- Reference uses `BigInt` (unbounded depth). Paper suggests GMP. **We use UHUGEINT** (128 bits): a label
  at depth D needs D+1 bits, so D <= 127. Larger D is rejected with an error; TODO: BIT/BLOB labels.

## 2. Split-dimension rule

Paper tex:356ff (PDF p. 2): a box is split at the midpoint of its **first widest coordinate**,
iota = min(argmax_i wid(x_i)).

Reference `SpatialTree.scala`:

- `WidestSplitTree` (the default: `histogram(..., partitioningStrategy = splitAlongWidest)`,
  SplitEstimator.scala:83) precomputes the axis per depth from the root widths (SpatialTree.scala:61-65):

  ```scala
  val splits : Stream[Int] = Stream.iterate((0, rootCellM.widths)) {
    case (_, ws) =>
      val i = ws.zipWithIndex.maxBy(_._1)._2
      (i, ws.updated(i, ws(i)/2))
  }.map(_._1).tail
  override def axisAt(at : NodeLabel) : Int = splits(at.depth)
  ```

  Every box at depth k has the same widths, so the axis depends only on depth. Scala 2.11 `maxBy` keeps
  the **first** maximum (strict `>` comparison), so ties go to the lowest index, the same as the paper's
  `min argmax`. Paper and reference agree.
- `UniformSplitTree` (alternative, `splitUniformly`): `axisAt = depth % d` (SpatialTree.scala:98).
  Not exposed in our API for now. With a cubic root box the two coincide.
- Midpoint (Rectangle.scala:34): `centre = (high + low) / 2`, computed on the *current* box, whose
  bounds come from repeated halving. We reproduce this arithmetic exactly (iterating lo/hi per level),
  not via `lo + k*(hi-lo)/2^j`, so the labels match bit for bit.
- Volume (SpatialTree.scala:57): `volumeAt(lab) = rootVolume / 2^depth`.

### 2.1 Boundary convention: repo and paper DISAGREE (open question)

- **Reference**: `descendBoxPrime` (SpatialTree.scala:81) and the distributed split
  (SplitEstimator.scala:57) send `x(along) <= centre` LEFT, `x > centre` RIGHT. The root box is closed:
  `contains` tests `h >= c && c >= l` (Rectangle.scala:58). A point on the midpoint goes left; a point
  at `hi` goes right; a point at `lo` goes left.
- **Paper** (tex ~390, PDF p. 2): "this bisection gives the left child box a half-open interval
  [x_iota, mid(x_iota)) on coordinate iota so that the intersection of the left and right child boxes is
  empty". A point on the midpoint goes **right**.

Resolved: the paper's convention, which SparksInTheDark also adopted (see Section 11 and Decisions).

## 3. Priority functions (SEB and SPC)

The reference has **no functions named SEB or SPC**. Splitting takes a caller-supplied
`SplitLimits = (Volume, Count) => (Int, Volume, Count) => Boolean` (SplitEstimator.scala:17), and
coarsening takes a caller-supplied `PriorityFunction[H] = (NodeLabel, Count, Volume) => H`
(Histogram.scala:27). The concrete rules appear only in examples and tests. The named formulas come
from the paper.

| | Paper (verbatim) | Reference (verbatim) |
|---|---|---|
| SEB priority | `psi(rho v) = #x_{rho v}` (tex ~1290) | `def countPriority(lab, c, v) : Count = c` (examples.scala) ; `prioC(...) = c` (test:687) |
| SEB stop | `psi_bar = #_bar` (max points per leaf) | `def countLim(...)(depth, volume, count) = count > 10` (examples.scala); `limsC = count > 10` (test:44) |
| SPC priority | `psi(rho v) = Xi(rho v) = (1 - #x_{rho v}/n) vol(rho v)` (tex:1367) | `def prio(lab, c, v) : Double = (1 - (1.0*c)/h.totalCount)*v` (test:431 and others) |
| SPC stop | `Xi_bar` (tex:1369), "core" path uses `Xi_bar = 0.0` (tex:1412) | `def lims(totalVolume, totalCount)(depth, volume, count) = count > dfnum/2 \|\| (1 - count/totalCount)*volume > 0.001*totalVolume` (test:41) |

Discrepancies and reference defects:

1. **Integer division in the reference split limits.** In `lims` (test:41, examples `supportCarveLim`,
   `testRun`) `count` and `totalCount` are `Long`, so `count/totalCount` is integer division: 0 unless
   `count == totalCount`. The SPC split rule as written is effectively `volume > 0.001 * totalVolume`
   (or `count > n/2`). The coarsening priorities in the tests use `1.0*c` and are correct. **We implement
   the paper's formula with real division.**
2. **Extra `count > n/2 ||` disjunct** in the reference SPC split limit. It is not in the paper. We follow
   the paper: split iff `Xi > Xi_bar`.
3. **Normalisation.** The reference compares SPC with `0.001 * totalVolume` (a fraction of the root
   volume). The paper's `Xi` is in absolute volume units. Open question (threshold type and units).
4. `examples.scala` has `supportCarvePriority(lab, c, v) = (1 - c)*v` with the comment "factor out
   totalCount and totalVolume". That is not an order-preserving rescaling of `(1 - c/n) v`. It is an
   example bug, and we do not reproduce it.
5. Volumes: the reference volume is `rootVolume / 2^depth`, the same as ours.

## 4. Stopping rule

- Paper Algorithm 1 (`PQMC(s, psi, psi_bar, m_bar)`, tex:1212): while splittable leaves exist, and
  `|L(s)| < m_bar`, and `max psi > psi_bar`, split the argmax (uniform random among ties). A leaf is
  *splittable* "if it contains data and the child nodes from the split can be represented in the
  computer".
- Paper Section 3 (tex "Going distributed", Algorithms 3/5/6): splitting **all** cells with
  `psi > psi_bar` simultaneously until none remains gives the **same** final tree `s(T)` as the sequential
  PQMC, in the case without `m_bar` (proof sketch in tex: "any cell split to get S will sooner or later
  have to be split when constructing S', and vice versa"). The sequential path is then recovered by
  backtracking (Section 5 below).
- Reference `splitAndCountFrom` (SplitEstimator.scala:26-62) is exactly that: each round runs `countByKey`
  over (cell, point), splits every cell whose limit holds, and keeps the rest as final leaves. It stops
  when no cell is splittable, or when an optional `StopRule` fires (`boundLeaves(bound)`: number of
  *finished* leaves >= bound, checked once per round, so it is approximate). **Only non-empty cells
  exist** (countByKey), so the result is a sparse leaf set; the density is 0 elsewhere.
- There is no depth limit in the reference. With duplicated points and the SEB rule it would never stop
  (or stop only when floating point degenerates).

**Our single-pass version.** Every point is mapped once to its depth-D leaf label. The (label_D, count)
table is a sufficient statistic: the count of any cell at depth k <= D is the sum over its depth-D
descendants, and its volume is `rootVolume * 2^-k`. The threshold tree is built top-down: split a
non-empty cell iff `depth < D` and `psi(count, volume) > threshold`. This is the reference's fixed point,
with D playing the paper's "children can be represented" role. `m_bar` is not part of the distributed
algorithm. The coarsening path below gives every leaf count anyway.

## 5. Merge / coarsening (backtracking)

Paper Algorithm 2 (tex "Backtracking from an intermediate SRP"): "To get the final path one merges in
order of *least* priority of the parent". Priority is computed from the parent's count (the sum of its
children) and volume.

Reference `Histogram.backtrackWithNodes` (Histogram.scala:85-118):

- Start: all *cherries* of the current leaf set, `counts.cherries(_+_)`, each with
  `prio(parentLabel, childCountSum, volumeAt(parent))`.
- A **cherry** (Truncation.scala:126-157, `cherryAtIdx` :94-115) is a parent p such that either both
  children are leaves, or one child is a leaf and the other child's subtree holds **no** leaves (it was
  empty, because empty cells are not stored). So a lone non-empty leaf whose sibling is empty is also
  mergeable. Merging it replaces the leaf by its parent with the same count and double the volume, and
  the leaf count does not change.
- The queue is `PriorityQueue(start)(ord.reverse.on(_._1))`: a max-heap on the reversed order, so the
  **minimum** priority is dequeued first. Ties are left to heap order in the reference. The tests use
  `(priority, lab.lab)` tuples for determinism (test:766). **We break ties left to right** (since
  2026-12-23; before, by the smaller label): among cherries of equal priority the one whose leftmost depth-D
  cell, `label << (D - depth)`, is least is merged first, and on equal starts the ancestor. This is
  SparkDensityTree v0.2.0's `cherryMergeOrder` (Section 15).
- After a merge at p, `mergeSubtreeCheckCherry` checks whether p's parent is now a cherry and, if so,
  pushes it.
- The path ends at the root (test:493 `last.counts.truncation.leaves === Vector(rootLabel)`), and every
  internal ancestor of the start leaves is merged exactly once (test "traverse all ancestors").
- The number of non-empty leaves along the path is non-increasing. It drops by 1 on a two-leaf cherry
  and stays the same on a lone-leaf cherry.
- `backtrackTo(prio, hparent)` coarsens only down to a given ancestor tree. It is used for the
  SPC-then-SEB "tributary" scheme of the paper (Section 7 below).

## 6. Model selection

### 6.1 Penalised likelihood

Paper (tex ~1650):
`f_{n,tau} := argmax_s log L(f_n) - m(s)/tau`, where `m(s) = |L(s)|` is the number of leaves.

Reference (Histogram.scala:78-83):

```scala
def logLik() : Double = counts.toIterable.map {
  case (lab : NodeLabel, c : Count) => c*log(c/(totalCount * tree.volumeAt(lab)))
}.sum

def logPenalisedLik(taurec : Double) : Double =
  log(exp(taurec) - 1) - counts.toIterable.size*taurec + logLik()
```

`taurec = 1/tau`. The constant `log(e^{1/tau} - 1)` comes from the normalised Catalan-style prior
(commented-out tex:1620, `(e^{1/tau} - 1) e^{-(k+1)/tau}`). It does not change the argmax for a fixed
tau. Discrepancies:

- **m**: the paper uses all leaves `|L(s)|`. The reference uses `counts.size`, which is **non-empty
  leaves only**, because empty cells are never stored. Open question.
- `examples.scala` initialises `maxLik = supportCarvedH.logPenalisedLik(temp)` but compares with
  `h.logPenalisedLik(1/temp)` in the loop. That is an inconsistency in the example, and we do not
  reproduce it.
- tau has to come from somewhere. The requested SQL API has no tau parameter. Open question.

### 6.2 Leave-one-out CV

Paper (tex ~1686): Stone's score `J(tau) = int f^2 - (2/n) sum_i f^{(-i)}(x_i)`. The simplification is in
a `\comment{}` (tex:1697): the second term is `-2/(n-1) sum_{non-empty leaves} (#x - 1) f(rho v)`.

Reference (Histogram.scala:14-25):

```scala
def looL2ErrorApproxFromCells(totali : Count, cells : Iterable[(Volume, Count)]) : Double = {
  val total = 1.0 * totali
  cells.map {
    case (v : Volume, ci : Count) =>
      val c = 1.0*ci
      val dtotsq = (c/total)*(c/total)/v
      val douts = c*(c-1)/(v*(total - 1)*total)
      dtotsq - 2*douts
  }.sum
}
```

Paper and reference agree: with `f = c/(n v)`, `int f^2 = sum c^2/(n^2 v)` and
`2/(n-1) sum (c-1) c/(n v) = 2 sum c(c-1)/(n(n-1) v)`. The reference notes "WARNING: Approx. because it
does not merge cells where removing one point puts it below the splitting criterion": the partition is
held fixed when a point is left out.

Selection in the reference example (examples.scala): walk the backtrack path, take the state with the
highest penalised likelihood (SPC path), then refine with SEB and walk that path taking the **minimum
LOO** state. The paper instead minimises `J(tau)` over tau, with an adaptive grid over
`[tau_lo, tau_hi]` (in a `\comment{}`). For `rp_select(method := 'loocv')` we take the reference's
form, the minimum-LOO state along the coarsening path.

## 7. Not implemented (yet)

- Joint SPC/SEB exploration (paper Sect. 2.2 "Joint exploration", reference `backtrackTo` and the
  "tributary" example): an SPC path is cut at a state, and SEB is run from there. Our API has one
  priority per histogram.
- `UniformSplitTree`.
- Randomised tie-breaking (paper). Ours is deterministic, as in the reference tests.

## 8. Reference defects found (not reproduced)

- `WidestSplitTree.cellAt` (SpatialTree.scala:70) zips `at.lefts` with `splits`. `lefts` runs from bit 0
  (the **deepest** step) upward and includes the leading 1 bit, and `l == true` (a right step) takes
  `lower`. The path order and the polarity are both inverted. It is unused by estimation: the split
  loop uses `cellAtCached`/`unfoldTree` with `axisAt(lab.parent)`, which is correct. The reference tests
  call `cellAt` only on `UniformSplitTree`.
- Integer division in split limits and the `(1 - c)*v` example priority (Section 3).
- `logPenalisedLik(temp)` vs `(1/temp)` in examples.scala (Section 6.1).

## 9. Extension API path for DuckDB 2.0.1

Template: `duckdb/extension-template` `main` @ `17f0d30` ("Bump to v2.0.1"; the only branches are
`main` and `v1.4-andium`). It pins `duckdb` @ `8d78114` (`git describe`: **v2.0.1**) and
`extension-ci-tools` @ `43dae9e`. CI is `MainDistributionPipeline.yml` →
`_extension_distribution.yml@v2.0-cyanoptera`. C++17. Entry point:
`DUCKDB_CPP_EXTENSION_ENTRY(rp, loader)` with `ExtensionLoader::RegisterFunction`.

Verified in the 2.0.1 headers (not from memory):

- `duckdb.h` has aggregate functions (`duckdb_create_aggregate_function`, state size/init/update/
  combine/finalize/destructor), table functions with **named** parameters
  (`duckdb_table_function_add_named_parameter`), `DUCKDB_TYPE_UHUGEINT`, BLOB, and LIST/STRUCT vectors.
- `duckdb_scalar_function_add_parameter` and `duckdb_aggregate_function_add_parameter` take a type
  only. There are **no parameter names or default values** for scalars or aggregates in the C API.
- The 2.0 C++ API has Python-style signatures (`FunctionSignature::AddParameter(name, type,
  default_value, kind)` in `function/function.hpp`, with `FunctionParameterKind` POSITIONAL_ONLY /
  STANDARD / KEYWORD_ONLY ...). So `rp_histogram(..., priority := 'seb')` can be a real named
  parameter with a default, but only through the C++ API.

**Choice: the C++ template build (C++ entry point), with C-API registrations where they suffice.** This is
the same as duck-emeans after its "Moving to the C++ API" stages. The stable C API's main advantage, one
binary for many DuckDB versions, is small for a 2.0-only target. The C API also cannot provide:
named/defaulted aggregate parameters, aggregate bind (to validate D <= 127 and the priority name once),
`ClientContext::IsInterrupted`, the buffer manager, or running a query from a table function
(`rp_histogram_stream`). Each C++-API function is listed with its reason in Section 10.

## 10. Structure (after duck-emeans, MIT, (c) Örjan Lundberg)

duck-emeans is MIT, which is compatible with Apache-2.0. We reuse its *structure* (layering, Make
targets, the CRAP gate) and none of its numerics. Deviations are recorded here as they are made.

- `src/core/`: C++17 without DuckDB headers. Labels, split rule, priorities, tree build, coarsening,
  serialisation. Unit-tested and benchmarked standalone (`make test_core`).
  *Deviation:* emeans' core is C11; ours is C++17 (still no DuckDB headers), for the standard library's
  hash maps, sorting and priority queues without external dependencies. Labels are a portable 128-bit
  struct (two `uint64_t`), not `unsigned __int128`, because MSVC, one of the distribution pipeline's
  compilers, has no 128-bit integer type.
- `src/functions/`: C-API bindings (through `duckdb.h` inside the host, as emeans does).
- `src/cpp/`: C++-API bindings, each listed with its reason.
- Functions, by layer:

  | SQL function | Layer | Why |
  |---|---|---|
  | `rp_cell` | C API (`src/functions/rp_cell.cpp`) | A positional scalar: LIST(DOUBLE) x3, INTEGER -> UHUGEINT, errors through `duckdb_scalar_function_set_error`. Nothing needs the C++ API. |
  | `rp_to_blob`, `rp_from_blob` | C API (`src/functions/rp_blob.cpp`) | Fixed-type scalars (histogram STRUCT <-> BLOB). |
  | histogram STRUCT codec | C API (`src/functions/rp_struct.cpp`) | Builds the STRUCT type and writes/reads it with `duckdb_struct_vector_get_child` and the list vector calls. The C++ aggregate's finalize calls it on `reinterpret_cast<duckdb_vector>(&result)`, as duck-emeans does. |
  | `rp_max_cells` setting | C API (`src/functions/rp_settings.cpp`) | `duckdb_register_config_option`. |
  | `rp_histogram` | **C++ API** (`src/cpp/rp_histogram.cpp`) | (1) `priority := 'seb'`, `threshold := NULL` are named parameters with defaults, which only `FunctionSignature::AddParameter` gives; the C API has no parameter names for aggregates. (2) An aggregate bind folds lo, hi, D, priority and threshold once (`GetNonNullConstant`) and rejects bad ones before the scan; C-API aggregates have no bind. (3) `ClientContext::IsInterrupted` during the tree build. (4) A destructive combine (`AggregateCombineType::ALLOW_DESTRUCTIVE`) takes over the source map instead of copying it. |

  | `rp_density` | C++ API scalar macro (`src/cpp/rp_macros.cpp`) over the C-API `rp_density_tree` (`src/functions/rp_density.cpp`) | The macro passes `h` field by field with its cells NULL, so projection pushdown keeps the cells out of the cross product that brings `h` to the rows (that join re-reads its one-row side for every chunk); a NULL `h` arrives as all fields NULL, since testing `h IS NULL` would read the whole STRUCT. `rp_density_tree`: scalar with per-thread init state (`duckdb_scalar_function_set_init`). It keeps the last parsed histogram and per chunk only compares the row's STRUCT with it (`rp_histogram_row_equals`), parsing again only when it changes. **No bind-time fold**: the C API's scalar bind copies the argument expression (`duckdb_scalar_function_bind_get_argument`), which fails for a scalar subquery ("Cannot copy BoundSubqueryExpression"), the usual way to pass a histogram. |
  | `rp_density_scan` (table) | **C++ API**, in-out table function (`src/cpp/rp_density_scan.cpp`) | The C API has no in-out (LATERAL) table functions. The input rows arrive as a TABLE parameter and `h` as a value evaluated before bind (a variable or literal; a scalar subquery is refused, one subquery per table function), so the tree is read and indexed once per query, not once per chunk as through `rp_density`'s join (Section 19). |
  | `rp_leaf_list` | C API (`src/functions/rp_leaves.cpp`) | A validated histogram's leaves as a list, with depth, volume and density recomputed. |
  | `rp_leaves` (table) | **C++ API**, table macro (`src/cpp/rp_macros.cpp`) | `SELECT unnest(rp_leaf_list(h), recursive := true)`. DuckDB 2.0 rejects subqueries as table function arguments, and the C API has no in-out (LATERAL) table functions, so a C-API table function could take neither `rp_leaves((SELECT h FROM t))` nor `FROM t, rp_leaves(t.h)`. A table macro is inlined as a subquery and takes both. The C API cannot register macros (`DefaultTableFunctionGenerator::CreateTableMacroInfo` + `ExtensionLoader::RegisterFunction(CreateMacroInfo &)`). |

  | `rp_select` | **C++ API** (`src/cpp/rp_select.cpp`) | (1) The coarsening loop asks `ClientContext::IsInterrupted` once per merge; a C-API scalar cannot see the query's interrupt state. (2) `method := 'loocv'` and `tau := 1.0` are named parameters with defaults (`FunctionSignature`). The STRUCT is read and written by the C-API codec. Marked `SetFallible()`, as DuckDB 2.0 requires of throwing C++ scalars. |
  | `rp_path_list` | **C++ API** (`src/cpp/rp_select.cpp`) | The path as a list, for the macro below. Interruptible as above. |
  | `rp_coarsening_path` (table) | **C++ API**, table macro (`src/cpp/rp_macros.cpp`) | `SELECT unnest(rp_path_list(h, tau), recursive := true)` with `tau := 1.0`, for the same reasons as `rp_leaves`. |

  Path length is the number of distinct strict ancestors of the leaves. In a sparse tree at large D (cells/n
  close to 1) that is about leaves x (D - log2 leaves). 400k 10-dimensional points at D = 100 with threshold 0
  give a 32.6M-step path: about 9 s for `rp_coarsening_path` and 17 s for `rp_select` (two streaming passes,
  O(leaves) memory). A coarser D or a larger threshold shortens it in proportion. The coarsener needs no
  per-ancestor bookkeeping, because merges only move leaves up within their own subtree: whether a subtree
  holds a leaf never changes, so a static binary search over the original leaves answers it.

  Path semantics (NOTES.md, Section 5): step 0 is the histogram, each step merges the cherry of least
  priority (ties to the leftmost cherry, Section 15), and the last step is the root. `n_leaves` counts non-empty leaves
  and is non-increasing; it does not drop on a lone-leaf merge. `penalty = n_leaves / tau` (Decisions 3);
  the reference's constant `log(e^{1/tau} - 1)` is left out because it does not move the argmax.
  `loocv_score` is NULL when n < 2. `rp_select` takes the least `loocv_score`, or the greatest
  `loglik - penalty` (`method := 'penalised'`), and the earliest (finest) step on ties, like the reference's
  strict `<`/`>`. It keeps the cells, so its result can be merged and re-selected.

  | `rp_merge_states` | C API (`src/functions/rp_blob.cpp`) | BLOB x BLOB -> BLOB; `duckdb_scalar_function_set_special_handling` so a NULL side reaches the function (it counts as an empty histogram). |
  | `rp_l1_distance` | **C++ API** (`src/cpp/rp_l1.cpp`) | `at := 'finer'` is a named parameter with a default (`FunctionSignature`). The histograms are read by the C-API codec, tree only. Marked `SetFallible()`: it throws on different boxes, a malformed histogram or a bad `at` (Section 16). |
  | `rp_l1_parts_list` | **C++ API** (`src/cpp/rp_l1.cpp`) | The pieces as a list, for the macro below; `at` positional. `SetFallible()` as above. |
  | `rp_l1_parts` (table) | **C++ API**, table macro (`src/cpp/rp_macros.cpp`) | `SELECT unnest(rp_l1_parts_list(a, b, at), recursive := true)` with `at := 'finer'`, for the same reasons as `rp_leaves`. |
  | `rp_histogram_stream` | **C++ API** (`src/cpp/rp_stream.cpp`) | Runs a counting query on a `Connection` to the caller's database; a C-API table function cannot reach the database. Interruptible between fetched chunks and during the tree build. `priority`/`threshold` are keyword-only (`AddKeywordOnly` with defaults). |

  `rp_histogram`'s lo, hi, D, priority and threshold must be constants: a histogram's geometry is the same
  for all its rows, and parallel partial states can only be combined if they share it.
  NULL threshold means the priority's default.

  The C-API files are C++ (they share the C++ core) but include only `duckdb.h`, never DuckDB's C++
  headers. *Deviation from emeans*, whose `src/functions` are C11.

## Decisions (confirmed by the user, 2026-12-12)

1. **Midpoint: the paper / SparksInTheDark convention** (revised after Section 11; the first answer was
   the 2017 reference). `x[axis] >= mid` goes right (bit 1, `lo = mid`), `x < mid` goes left (`hi = mid`),
   with `mid = (lo + hi) / 2.0` on the current box, as in `quickDescendBox`. The root box is closed
   `[lo, hi]`: a point with any coordinate outside it, or NaN, gets label NULL. `x == hi` is inside and lands
   in the right-most cell.
2. **threshold is DOUBLE.** SEB splits iff `count > threshold` (default 10, the reference's `countLim`).
   SPC splits iff `count > n/2 || (1 - count/n) * vol / root_vol > threshold` (default 0.001): the
   reference's test `lims` with its integer division fixed. Without the `count > n/2` term the root
   (priority 0) never splits (found by CodeRabbit; confirmed with the user). The SPC priority is reported normalised by the root volume.
3. **Penalty uses the reference's m (non-empty leaves).** `penalty = m / tau`, with a named
   `tau DOUBLE := 1.0` on `rp_coarsening_path` and `rp_select`. `loglik = sum c log(c / (n vol))`.
4. **The STRUCT carries the cells.** `rp_histogram` returns
   `STRUCT(d, D, lo, hi, priority, threshold, n, cells STRUCT(label, count)[], leaves STRUCT(label, depth,
   count, volume, density)[])`. The tree functions take that STRUCT. The BLOB (`rp_to_blob`/`rp_from_blob`/
   `rp_merge_states`) stores the cells and leaves, so it round-trips exactly and merges exactly.

5. **Rows but no point in the box give `n = 0`, not NULL** (2026-12-13, after the Ephyra hunt's F1).
   `rp_histogram` (and `rp_histogram_stream`) return NULL only for no rows, or only NULL rows, as `sum()` of
   nothing does. Rows that all fall outside the box give a histogram with `n = 0`, no cells and no leaves, which
   keeps `n_skipped`. Before, such a part's NULL dropped its `n_skipped` from `rp_merge_states`, contradicting
   "histograms of separate data sets merge exactly".

## 11. Later references: SparksInTheDark and SparkDensityTree-examples

- **SparksInTheDark** (https://github.com/gallenaxel/SparksInTheDark, Apache-2.0, `c0a1837`). It is the
  maintained continuation of the reference: Wiklund 2017, Graner 2022, Sandstedt 2023, about 7.5k lines of
  Scala. Its README links arXiv:2012.14847.
- **SparkDensityTree-examples** (https://github.com/lamastex/SparkDensityTree-examples, Apache-2.0,
  `2cf1b6d`). Databricks notebooks (1 TB uniform and line mixtures in 2D and 10D, normal MDE). Every one
  uses the new pipeline: `quickToLabeled(tree, depth, points)`, `getCountLimit`,
  `mergeLeavesHistogram(tree, counts, countLimit, depthLimit)`, then `getMDE(hist, validation, ...)`.

What changed relative to the original reference:

1. **The midpoint convention flipped to the paper's.** `Rectangle.isStrictLeftOfCentre` changed from
   `v(along) <= centre` to `v(along) < centre`. The fast labeller `WidestSplitTree.quickDescendBox`
   (SpatialTree.scala ~165, added 3fde3b5 2023-06-08) does
   `if (point(axis) >= mid) { low(axis) = mid; bit = 1 } else { high(axis) = mid }`, so a point exactly
   on the midpoint goes **right**. The old iterative `SplitEstimator.splitAndCountFrom` still has
   `x(along) <= centre` (left), so the newer repo is internally inconsistent. Its production path
   (quickToLabeled, used by every example) is the paper's half-open convention.
2. **`WidestSplitTree.cellAt` is fixed** (`at.lefts.reverse.tail zip splits`), which confirms the defect in
   Section 8.
3. **Single-pass labelling at a fixed depth, then bottom-up merging, is how it is now done.**
   `quickToLabeled` maps each point to its depth-D label in O(D) (iterating lo/hi, `mid = (low+high)/2.0`,
   the same arithmetic as ours), then `reduceByKey`. `mergeLeavesRDD` / `maximalCountSubtreeGeneration`
   merge left-to-right sorted cells into maximal subtrees with `count <= countLimit`. That is the same
   tree as splitting top-down while `count > countLimit` (SEB). This validates our design.
   `getCountLimit` raises the limit to the largest depth-D cell count if that exceeds it ("the user
   should be able to continue on anyway"). We keep over-full depth-D cells as leaves instead, which
   yields the same tree for every cell above depth D. v0.2.0 throws instead (CHANGES-2026, fix 6); rp
   still keeps them, and `rp_overfull(h)` (a scalar macro, 2026-12-30) counts them, so a caller can tell.
4. **SPC is gone from the production path.** Only SEB (count limit) is used.
5. **Model selection is MDE.** `getMDE` (MinimumDistanceEstimation.scala:575) is a minimum-distance
   (Scheffé tournament) estimate over histograms along the coarsening path, scored on a held-out
   *validation* set (also labelled with quickToLabeled). `looL2ErrorApprox` and `logPenalisedLik` are
   still present but unused by the examples. A possible future `rp_select(method := 'mde', validation
   := ...)`; not in the agreed API.

## 12. Milestones

- M1 `rp_cell` (done). M2 `rp_histogram` + serialisation (done; FORMAT.md). M3 `rp_density`/`rp_leaves` (done). M4 coarsening path +
  selection (done). M5 `rp_merge_states` + benchmarks.
- **M6 (requested 2026-12-12): documentation like duck-emeans.** A Docusaurus site with an "explained" page
  that annotates every formula (KaTeX). A marimo notebook (`make notebook`) that recomputes each formula in
  Python and asserts equality with the built extension. A Scala.js + Laminar playground
  (`web/playground`, Mill) on DuckDB-WASM (`wasm_eh` build of the extension), published by `pages.yml`.

## 13. rp_histogram vs rp_histogram_stream: when to use which

Both give the same histogram, byte for byte (`test/sql/rp_stream.test`). They differ in where the
(label_D, count) table lives while it is counted.

- **`rp_histogram` (aggregate).** Each thread's partial state is a hash map from label to count on the C++
  heap: for labels of depth <= 63 an open-addressing table keyed on the 64-bit label (16 bytes a slot, grown at
  80% load, salted per table so that merging one into another does not pile up on its clusters), deeper ones
  in a `std::unordered_map` (about 50-60 bytes per distinct cell). At depths 27 to 63, combining two thread
  states keeps the source's table (O(1)); finalize partitions all tables' entries by the label's high bits and
  sorts and sums each range on its own thread, so the merge is parallel. At D = 54 with 10^8 cells the aggregate
  then takes 9-11 s, against 17 s for `rp_histogram_stream`. With kept tables `rp_max_cells` is checked at
  finalize, on the true number of cells. For D <= 26 a state that reaches 2^D / 8 distinct cells becomes a
  dense array of 2^D 64-bit counters, indexed by label - 2^D: no hashing, at most 512 MiB, and no larger than
  the map it replaces. Many small states (`GROUP BY`) stay maps. It is fast and works with `GROUP BY` and in
  any query, but its memory is **not** counted by `memory_limit` and cannot spill, and partial states are
  combined in memory (with checked additions: a count that would wrap throws). Use it when the distinct cells
  are far fewer than the rows, or whenever D <= 26: there it was 1.8 to 3.7 times faster than before the dense
  array, and as fast as or faster than `rp_histogram_stream` with less memory (uniform 10D at D = 24, 10^8
  points: 20.8 s to 5.6 s; uniform 2D at D = 20, 10^9: 42 s to 23 s, 1.5 to 0.5 GB). `SET rp_max_cells = N`
  makes a state that grows past N cells fail cleanly instead of exhausting memory.
- **`rp_histogram_stream(query, lo, hi, D, ...)` (table function).** DuckDB counts
  `GROUP BY rp_cell(x, lo, hi, D)` and sorts by label, and both of those spill to `temp_directory` under
  `memory_limit`. Then the sorted counts are streamed into the tree build. Use it when D > 26 and the
  distinct cells approach n (a 10-dimensional point at D = 100 is almost always alone in its cell), or when
  the data is larger than memory. Its GROUP BY pre-aggregates per thread in small hash tables: with millions of
  evenly spread cells and billions of rows they barely reduce, and the spill grows with the rows (16.8 M cells
  from 8.75 * 10^9 rows filled 75 GB). There the aggregate's dense array is the better choice.
- **By default the result holds every cell.** The histogram STRUCT carries all depth-D cells (they are
  what makes `rp_merge_states` exact) and all leaves. When distinct cells are close to n, the result alone is
  about 24 bytes per cell plus 44 per leaf, which must fit in memory. Lowering D is the remedy: it bounds the
  cells by the box's resolution rather than by n. Benchmarks in `benchmark/README.md`.
- **`keep_cells := false` (both) returns the tree alone.** The cells are freed once the tree is built and the
  STRUCT's `cells` is NULL; an empty list still means that no point fell in the box. The density, the leaves,
  the path and the selection need only the leaves, so they are unchanged, and the readers validate the tree
  alone (`ValidateTree`). `rp_to_blob` refuses such a histogram: without the depth-D counts a merge could not be
  exact. In the aggregate it removes the peak, which was DuckDB storing the result: 12.5 to 8.4 GB for 10^8
  cells. In the stream the peak did not change.
- `rp_histogram_stream` runs its query on a connection of its own. It sees committed tables, not the
  caller's temporary tables or uncommitted changes.

## 14. Comparison with the reference (`make compare_reference`)

`tools/reference/compare.py` checks out SparksInTheDark at `c0a1837` into `build/reference` (not part of this
repository), compiles it with `tools/reference/Compare.scala` (sbt 1.9.2, Scala 2.12.15, Spark 3.1.2 on Java 17
with `--add-opens`), and runs both on 3000 points of a 2D two-component Gaussian mixture in the unit square,
D = 16, SEB limit 10:

| | reference | rp | result |
|---|---|---|---|
| leaves | `quickToLabeled` + `mergeLeavesHistogram` | `rp_histogram(..., threshold := 10)` | 452 leaves, labels and counts identical |
| SEB path | `backtrackWithNodes`, priority `(count, start, label)` | `rp_coarsening_path` | 454 steps: `n_leaves` identical, `logLik` / `looL2ErrorApprox` within 1e-9 relative (1e-12 of the path's scale near 0) |
| SPC path | priority `((1 - c/n) v, start, label)` | the same histogram with `priority := 'spc'` | 454 steps, identical as above |

So these match the maintained reference exactly: the labels, the midpoint convention (`>= mid` right), the
first-widest split rule, the SEB leaves, the cherry rule, the merge order with its tie rule (Section 15), and the
log-likelihood and LOO-CV formulas. (`mergeLeavesHistogram`'s "maximal subtree" widening gives the same leaves
as the top-down build for SEB. A top-down leaf's parent always has a non-empty other child, so the widening
stops at the leaf.)

Two traps found while building the harness, recorded so they are not rediscovered:

- `mergeLeavesRDD` assumes left-to-right sorted cells within each partition (the examples use
  `repartitionAndSortWithinPartitions` with a `SubtreePartitioner`). Unsorted input makes it produce nested
  subtrees, and `leftRightOrd` is not a total order on nested labels: Java's sort fails with "Comparison
  method violates its general contract!".
- Scala's `f"%g"` formats with the JVM's locale. Under a decimal-comma locale it splits CSV columns, so the
  driver uses `formatLocal(Locale.ROOT, ...)`.

The comparison is manual (it downloads Spark), not part of CI.

## 15. The 2026 fixes (SparkDensityTree v0.2.0) and this comparison

SparkDensityTree v0.2.0 (https://git.vake.works/lamastex/SparkDensityTree, mirrored to
https://github.com/lamastex/SparkDensityTree, Apache-2.0, `81bd27c`; its theory is the book ScaSCatBiT) is the code of
Section 11 with nine fixes, listed in its `CHANGES-2026.md`. They were found by reading `c0a1837`, the commit
`compare_reference` pins, so each applies to the code rp was compared against. `RP_REFERENCE=sdt make
compare_reference` runs the comparison against v0.2.0 (checkout in `build/reference-sdt`).

| fix | what it changes | in `Compare.scala`'s calls? | effect here |
|---|---|---|---|
| 1, 8 | nested collation (`mrpOperate`): an operand swap, and which operand is finer | no (MDE only) | none |
| 2 | input checks for `getMDE` and `mdeStep` (`k <= 3` hung) | no (MDE only) | none |
| 3 | `leftRightOrd` a lawful total order (ancestor first) | the sort before `mergeLeavesHistogram` | none: depth-D cells only, no ancestor pairs (the trap in Section 14 was this defect) |
| 4 | a partition's lone subtree raised only to the depth limit, and the driver walk always run | `mergeLeavesHistogram(..., depthLimit = 0)` | none: one partition and depth limit 0, where the root is still right |
| 5 | Yatracos counts summed as values, not accumulators | no (MDE only) | none |
| 6 | the first cell of each merge walk checked against the count limit | `maximalCountSubtreeGeneration` | none: the fullest depth-16 cell of the 3000 points holds 4, under the limit 10, so condition (G) holds |
| 7 | ties between cherries broken left to right (`cherryMergeOrder`) | `backtrackWithNodes` | none for the two compared paths, whose priorities carry the label; see below |
| 9 | Scheffé sets renamed Yatracos sets | no | none |

Run on 2026-12-22: against `c0a1837` and against v0.2.0 the leaves (452) and both paths (454 steps) are
identical. The fixes do not change anything rp was checked against.

**Ties between cherries.** Fix 7 makes the reference's own tie rule (priority alone, as `getMDE` and the
examples use it) the leftmost cherry first, in `leftRightOrd`. Until 2026-12-23 rp broke ties by the smaller
label number (Section 5), which is what `Compare.scala` passed in the priority. The two rules agree for cherries
at the same depth and disagree across depths: of cherries 3 (the right half) and 4 (the leftmost quarter), the
old rule merged 3 and v0.2.0 merges 4. Both make each merge a function of the current histogram, which is
condition (T). With the count alone as priority, SEB ties are common: against v0.2.0, 303 of the 454 steps of
the count-only SEB path differed, and LOO-CV picked step 364 (90 leaves) with the old rule and step 363 (91
leaves) with v0.2.0's. Matching v0.2.0 means breaking ties by left-to-right position, for example by
`label << (D - depth(label))`, the leftmost depth-D cell under the cherry, which is distinct for disjoint
cherries.

Decided 2026-12-23: rp breaks ties left to right, as v0.2.0 does (`Candidate` in `src/core/rp_coarsen.cpp`:
priority, then the leftmost depth-D cell, then the label, which puts an ancestor before its descendant as the
fixed `leftRightOrd` does; the two never compete, since an ancestor of a cherry is not a cherry). `Compare.scala`
passes the same key in its two priorities, so `c0a1837`, whose queue orders by priority alone, follows the same
rule; against v0.2.0 the count-only SEB path is compared too, and all three paths are identical.
`test/sql/rp_coarsen.test` has a case the old rule fails: cherries 4 and 3 tied at count 2. rp's paths change
wherever counts tie: on 10^7 points with about 1.4 million leaves, LOO-CV now picks 10,393 leaves instead of
10,500 (d = 2) and 471,478 instead of 458,499 (d = 10). The examples notebook orders the MDE candidates with
its own heap (`merge_ranks`), which follows the same rule and was checked against `rp_coarsening_path` at every
step (1D to 3D, 4,352 to 10,542 steps; the old rule differed at most of them). Rerun at full size: the six
uniform runs give the same MDE and LOO-CV trees and the same MDE traces; 2D-LineMixtures-1TB's MDE is 588,478
leaves instead of 588,476 and its LOO-CV 598,004 instead of 598,002, with the same L1 errors to three digits.

**The SparkDensityTree-examples results.** The published notebooks ran `getMDE` with the code before these fixes.
Fixes 1 and 8 (collation) and 7 (the candidates of one MDE round need not lie on one path) can change the
estimate they chose, above all on sparse or line-concentrated data. The examples notebook's MDE choices for rp
are compared with those published choices, so a disagreement there is not by itself a defect of rp.

## 16. The L1 distance between two histograms: `rp_l1_distance`

Implemented 2026-12-23 as designed below: `src/core/rp_distance.cpp` (the merge of runs), `src/cpp/rp_l1.cpp`
(the SQL functions; `rp_l1_parts` is a table macro over `rp_l1_parts_list`). `at` is a keyword in DuckDB's SQL, so
the macro's body quotes it (`"at"`); `at := ...` in a call parses. Tested by `test/sql/rp_l1.test`,
`test/core/test_distance.cpp` (against a brute force over every depth-M cell), section 12 of the explainer notebook
(a recursion over the tree) and ephyra's P8 (`model::l1`).

**Against v0.2.0** (`RP_REFERENCE=sdt make compare_reference`, 2026-12-23). v0.2.0 has no L1 distance between two
estimates; its `l1mde.refined.L1Evaluator` gives the L1 error of an estimate against a true density, exactly for a
uniform truth (`exactAgainstUniform`) and by Monte Carlo for any truth it can sample (`monteCarlo`, through
Scheffé's identity). `tools/reference/CompareL1.scala` rebuilds rp's histograms in v0.2.0 from rp's leaves
(`LeafHistogram.fromCounts`) on the root box [0, 1)^2, where its `ExactRootBox` cuts the first widest side with ties
to the lowest axis, as rp does, so a heap code names the same cell. v0.2.0 then does its own geometry
(`Cells.bounds`). Two checks on four histograms (SEB and SPC at D = 16 on the 3000 points of Section 14, SEB at D =
40 and D = 8 on 5000 other points):

| | rp | v0.2.0 |
|---|---|---|
| against the uniform density on the box, `rp_l1_distance(h, the root alone)` | SEB D = 16 1.049328125, SPC D = 16 1.079109375, SEB D = 40 0.752146325683594, SEB D = 8 0.514775 | the same to 5e-15 |
| four pairs, `rp_l1_distance(a, b)`, against `monteCarlo` with b as the truth (200,000 draws) | SEB D = 16 to SPC D = 16 0.242333, SEB D = 16 to SEB D = 40 1.253342, SEB D = 40 to SEB D = 8 0.591795, SPC D = 16 to SEB D = 8 1.222308 | within 1 standard error of each (-0.96 to +0.63) |

The exact check holds rp to 1e-12; the Monte Carlo one only to its standard errors, about 0.1 to 0.2 % here.

A histogram per window (time, site, population) is already one `GROUP BY` away, and `rp_merge_states` adds
windows exactly. What is missing is a measure of how far two such densities are apart, and where. With it, a
shift in the shape of the data shows up even when its mean and variance stay put: a new mode, a mode that moves,
mass that leaves a region. SparkDensityTree v0.2.0 lists the same use ("compare the estimates of two time
windows ... by their L1 distance").

### What it computes

For histograms `a` and `b` with densities `f_a` and `f_b` (the densities `rp_density` returns: `count / (n ·
volume)` on each leaf, 0 elsewhere in the box), the distance is

    L1(a, b) = ∫_box |f_a(x) - f_b(x)| dx,

between 0 (the same density) and 2 (no overlap). Half of it is the total variation distance, the largest
difference in probability the two give to any one set (Scheffé), so a value has a plain reading: 0.1 means that
no event changes its probability by more than 0.05. L1 is the distance in which the paper's estimator and
v0.2.0's minimum-distance selection give their guarantees, and it does not change when a coordinate is
rescaled. Each histogram is a density on its box: rows outside the box (`n_skipped`) are not part of it, and
the distance says nothing about them. Report `n_skipped` next to it when the box may be too small.

### API

    rp_l1_distance(a, b, at := 'finer') -> DOUBLE
    rp_l1_parts(a, b, at := 'finer') -> TABLE(label UHUGEINT, depth INTEGER, volume DOUBLE,
                                              density_a DOUBLE, density_b DOUBLE, contribution DOUBLE,
                                              remainder BOOLEAN)

- `a` and `b` need the same `dim`, `lo` and `hi`, compared exactly. The box fixes the split order (Section 2),
  so then a label names the same cell in both. Their D, priority, threshold, selection and `keep_cells` may
  differ: only the leaves are read. A different box is an error, "rp_l1_distance: the histograms must have the
  same root box"; with different boxes a label names different cells, so comparing them is not part of this.
  Choose one box up front: under `rp_root_box`'s `centred` kind the boxes of separate samples nest (Section 18).
- NULL if either argument is NULL, so `lag(h) OVER (...)` gives NULL on the first row. Also NULL if either has
  `n = 0`, which has no density.
- `rp_l1_parts` has one row per piece of the comparison, and its `contribution`s add up to the distance, so
  `ORDER BY contribution DESC LIMIT 10` shows where the two differ. It is a table macro over a scalar that
  returns a list, like `rp_leaves` (`src/cpp/rp_macros.cpp`).
- Both validate their arguments as the other functions that take a histogram do.

`at` picks the partition on which the densities are compared:

- `'finer'`: every region at the finer of the two leaves covering it. This is the exact `∫ |f_a - f_b|`. Where
  a leaf of one histogram holds leaves of the other, its part outside them is a piece of its own, in general not
  a cell (it can be one cell or several): `rp_l1_parts` gives it the leaf's label, the volume left over and
  `remainder = true`. The label's box is the whole leaf, larger than the remainder; its `volume` is the true size.
- `'coarser'`: every region at the coarser of the two leaves covering it, each histogram's count summed over it.
  The pieces are cells, and the distance is `Σ |P_a(piece) - P_b(piece)|`, the L1 distance of the two
  distributions on the common coarse partition. It is never more than the `'finer'` one, and it does not
  count differences of resolution: two windows of different sizes get trees of different depths from the same
  count threshold, and `'finer'` sees that as a difference in the densities.

### Algorithm

The leaves of a histogram are disjoint cells listed left to right. Take M as the larger of the two D. A leaf at
depth k with label l is the run of depth-M cells

    [(l - 2^k) · 2^(M-k), (l - 2^k + 1) · 2^(M-k))

on the line of depth-M cells, numbered left to right from 0. Dropping the leading bit keeps every end at most
2^M <= 2^127 (the root's run ends at exactly 2^127 when M = 127), so it fits in an unsigned UHUGEINT for M up to
127, not in a signed HUGEINT. Both leaf lists become sorted lists of disjoint runs, and one
merge over their end points visits every piece: O(La + Lb), with no hashing and no collation. v0.2.0's MDE
puts its candidates on a common partition by collating them (`mrpOperate`), the code its fixes 1 and 8
corrected (Section 15); the merge of runs needs no guess about which histogram is finer.

The root volume cancels. A run of m depth-M cells inside a leaf of depth k with count c holds the probability

    c/n · m · 2^-(M-k),

so a piece contributes `|c_a/n_a · 2^-(M-k_a) - c_b/n_b · 2^-(M-k_b)| · m` for `'finer'` (a histogram without a
leaf over the piece contributes 0), and `|P_a - P_b|` with each P summed over the piece for `'coarser'`. The
distance is a function of counts, n and depths, and needs no volume at all. `ldexp` gives the powers of two;
the sum is compensated (Neumaier, as on the coarsening path), so its rounding error stays near machine
precision times the sum of the terms, which is at most 2.

### Using it

Distances between consecutive windows:

    WITH w AS (
      SELECT minute, rp_select(rp_histogram(x, lo, hi, 40, keep_cells := false)) AS h
      FROM events GROUP BY minute)
    SELECT minute, rp_l1_distance(h, lag(h) OVER (ORDER BY minute)) AS shift FROM w;

Against a reference of the last hour, built exactly from stored states (this needs the cells, so not
`keep_cells := false`), and selected after the merge: `rp_merge_states` rebuilds the threshold tree from the
cells, so a merged state is never selected, even one merged from selected states (`test/sql/rp_merge.test`).
Unselected, the comparison reports the noise of below as a shift (0.43 on 60 quiet minutes of 2,000 uniform
points each; selected, 0.035):

    SELECT rp_l1_distance(
             (SELECT rp_select(rp_from_blob(reduce(list(blob), lambda s, b: rp_merge_states(s, b)))) FROM states
              WHERE states.minute >= now.minute - INTERVAL 1 HOUR AND states.minute < now.minute),
             rp_select(now.h)) AS shift
    FROM now;

Where the latest shift happened: `SELECT * FROM rp_l1_parts(old.h, new.h) ORDER BY contribution DESC LIMIT
10`, and each label maps to a box (Section 1); for a row with `remainder = true` that box is the whole leaf,
larger than the piece, whose size is the row's `volume`.

Two estimates of one density are not 0 apart: each has its own sampling noise, which grows with the number of
leaves. Under a count threshold (SEB) the number of leaves grows with n, so the noise does not fall with n: two
uniform samples on [0, 1]^2 at D = 30 with the default threshold are 0.43 apart at n = 5,000 and 0.42 at
n = 200,000, and `at := 'coarser'` trims that only to 0.41 and 0.40. Selected histograms (`rp_select`) have
few leaves: the same pairs are 0 and 0.006 apart, at the cost of missing shifts smaller than a selected leaf.
So compare selected histograms, and take a shift as a distance well above the noise. Two ways to find its
level without a model: split one window in two by a hash of the row and take the distance of the halves; or
take the distances between windows known to be quiet.

### Tests

- Properties in `test/sql/rp_l1.test`: `L1(a, a) = 0`; 2 for histograms with disjoint supports; symmetry; the
  triangle inequality on three; `'coarser' <= 'finer'`; the `contribution`s of `rp_l1_parts` add up to the
  distance; the same distance after `lo` and `hi` are scaled (the root volume cancels); NULL and error cases,
  among them different boxes with an empty histogram (an error, not a NULL).
- A 1D case worked by hand, like the tie case in `test/sql/rp_coarsen.test`.
- The explainer notebook (section 12): the distance recomputed by a recursion over the tree, which shares nothing
  with the merge of runs, asserted against rp.
- Ephyra P8 against the model (`test/ephyra`): random pairs of histograms on one box, different D and
  thresholds; P3 sends malformed histograms to both functions.
- v0.2.0 has no L1 distance between two estimates; `CompareL1.scala` checks rp against its L1 evaluator
  (above).

### Not in it

Histograms on different boxes: a label names different cells there (choose one box up front, as above).
Other divergences: the same merge gives any `∫ g(f_a, f_b)`, but
the Kullback-Leibler divergence is infinite wherever one density is 0 and the other is not, which empty leaves
make common, and L1 is the one the estimator's guarantees are about. A significance test: the noise baselines
above give a scale, not a p-value; a permutation test over the rows is possible but is a pass over the data per
permutation.

## 17. The shared test vectors of SparkDensityTree v0.2.0 (`make vectors`)

SparkDensityTree v0.2.0 keeps JSON test vectors in `src/test/resources/l1mde/vectors` that its Scala library, its
Haskell reference and the Lean library ProveDog (https://git.vake.works/lamastex/provedog, mirrored to
https://github.com/lamastex/provedog; its `vectorwriter` writes them) must match byte for byte. They
use exact numbers: dyadics `m 2^k`, never floats. Of the twelve sets, four describe something rp computes;
`scripts/fetch_vectors.sh` downloads those four at the v0.2.0 commit, SHA-256 checked, and
`tools/vectors/check.py` runs rp on them (CI runs `make vectors` in the notebook job).

| set | kinds | in rp |
|---|---|---|
| `L0/label` | the heap code of a point's depth-D cell on an exact root box | `rp_cell(x, lo, hi, D)` |
| `L0/root-box` | the root box of a hull: `R` (Dfn-RootBoxR), `Rplus`, `centred` | `rp_root_box(mins, maxs, kind)`, kinds `R` and `centred` (Section 18) |
| `L1/thresholds` | `sStar` (the leaves of the threshold paving of a depth-D count table with a count limit), `thresholdPaving` (its split nodes) | `rp_histogram`'s SEB tree, `threshold :=` the limit |
| `L1/merge` | `thresholdLeaves`, the same tree's leaves with their counts | the same |

The tree sets give labels and counts, no points. A label names a node of the binary tree, the same in any
dimension, so each count becomes points at the centre of its depth-D cell of [0, 1] and rp builds the tree. Their
leaves include empty cells, rp keeps only non-empty ones (Section 4), so rp's leaves are compared with the non-empty
ones; the split nodes are the same set in both. Left out: the cases with table entries off depth D (2) and walks
whose atoms lie at several depths (14), which have no rp counterpart; in `L0/root-box`, the root box `R+` of the
streaming bursts (28) and hulls whose bounds are not doubles (4); and every other set: v0.2.0's exact number system,
the partitioned merge walk, the splitting queue with a leaf cap, collation.

Results (2026-12-23; `L0/root-box` 2026-12-24):

| | agree | not compared | as expected otherwise | disagree |
|---|---|---|---|---|
| `L0/label`, 273 cases | 214 | 0 | 54 on the upper face; 5 below double resolution | 0 |
| `L0/root-box`, 84 cases | 52 | 32 | | 0 |
| trees, 64 cases | 48 | 16 | | 0 |

With the count limit off by one the checker fails (18 tree cases), so it does test the trees; with the root box's
kinds swapped it fails on 40 root-box cases.

**The upper face.** v0.2.0's root box is half-open, `[lo, hi)`; rp's is closed (Decisions 1: "The root box is
closed `[lo, hi]`"). A point on an upper face is `NotInRoot` there and has a label in rp. 54 cases; a convention, not a
defect.

**Labels below double resolution.** rp computes each midpoint as `(lo + hi) / 2` in doubles, as the paper's
reference did (`quickToLabeled`, Section 11). v0.2.0 computes labels exactly ("no floating-point rounding deciding a
label"). They agree until a cell is narrower than the spacing of doubles around its coordinates: the exact midpoint
is then not a double, it rounds, and a point on the cell's lower edge goes right in rp where the exact rule sends it
left, and stays there at every later depth. In the vectors: four points of [0, 1] at depth 100, where rp leaves the
exact label at depth 53 or 54, and a box of width 2^-1074, where it does at depth 0. The checker lists these apart,
with the depth where the two part.

In use this needs a cell finer than the data's own resolution: in one dimension, D past about 53 for points in
[0.5, 1). The uniform-mde examples (D = 54) reach it at their last level. There rp's cell need not contain the point
exactly, though every point of one double value still lands in one cell, so counts, trees and densities stay
consistent within rp and with the old reference. Exact labels in rp would compare x with the midpoint exactly once
it is not a double (v0.2.0's Lem-CellIndex: the index `floor((x - lo) 2^P / w)` in integers); the labels would then
change only below double resolution. Open: not decided.

## 18. Root boxes and depth for heavy tails (SparkDensityTree v0.2.0, arms A, B, C)

Read at the v0.2.0 commit (`build/reference-sdt/sitd`, from `make compare_reference RP_REFERENCE=sdt`):
`ExactLabel.scala` (Dfn-RootBoxR, the unit depth, the centred cube), `EBHarness.scala` (the arms),
`EBTruths.scala` (the map of arm C). The book's results named there: Cor-CoarsenEvery, Cor-CoarsenHull,
Cor-Transform.

A note on names. v0.2.0's "frame of forests" is something else: axis-rule pavings (a data-chosen split axis per
node, `AxisRule`, `ArpCode`) and a union search over several candidate arms (`UnionSearch`, `XSelection`). This
section is about the root box and the depth, one root box per arm, which is what rp lacks for heavy tails and
unbounded data. Each arm is a single root box, so none of A, B, C needs a frame dimension in the histogram STRUCT
or a new BLOB format; those would come with the union search, and even it picks one arm's estimate.

**The root box R (Dfn-RootBoxR).** Around the sample's hull `prod_j [m_j, M_j]`: `K_j` is the least integer with
`2^K_j > M_j - m_j` (on a constant axis the exponent of `ulp(m_j)`), the corner is `a_j = 2^K_j floor(m_j / 2^K_j)`,
and the side is `2^K_j`, doubled once if `M_j >= a_j + 2^K_j`. So every side is a power of two, every corner lies on
the grid of its side or, where the side was doubled, of half its side (the hull `[3, 4]` gives `[2, 6)`), and the
hull's maximum lies strictly inside: no sample point is on an upper face. The split
order stays the first widest side, ties to the lowest index (rp's Section 2). Variants: `R+` (`max(K_j, 0)`, for
the streaming bursts) and the centred cube `C_K`, the sub-box of `[-2^K, 2^K)^d` at the common ancestor of the
hull's corner units. Below its first `d` splits every cell of `C_K` is on R^d's dyadic grid, so the boxes of
different samples nest.

**The unit depth L.** `L = sum_j max(K_j', 0)`, `K_j'` the side exponents of R: the least depth at which every cell
side is at most 1 (`unitDepth`).

**The arms.** `D' = ceil(c log2 n)`, the count limit `ceil(n^alpha)` (the examples use `c = 1` or `2`,
`alpha = 0.5`).

| arm | root | depth | data |
|---|---|---|---|
| A | R | `L + D'`, counted from the unit scale (Cor-CoarsenEvery) | as given |
| B | R | `D'`, counted from the root (Cor-CoarsenHull) | as given |
| C | `[-1, 1)^d` | `d + D'` (its unit depth is `d`) | `t(x) = x / (1 + abs(x))` per coordinate (Cor-Transform) |

A carries the consistency guarantee for any density, heavy-tailed and exploding ones included. B is the contrast
that should not converge on heavy tails: a fixed depth from a root that grows with the sample. Today rp is B, with
the box and the depth chosen by the user. Under C the estimate is the histogram's image:
`f(x) = h(t(x)) prod_j (1 + abs(x_j))^-2`, `h` the histogram's height on `t`'s image.

**What that means for rp.**

- No new tree code. A and C are choices of `lo`, `hi`, `D` and `threshold`, and for C a map of the data and of the
  density. The count limit is rp's SEB `threshold` as it stands: `make vectors` (Section 17) matches the threshold
  pavings with `threshold :=` the limit.
- Labels are exact on R. With power-of-two sides and dyadic corners every midpoint `(lo + hi) / 2` is a double, so
  rp's labels are v0.2.0's exact ones until a cell side falls below the coordinates' ulp (Section 17). That is why
  v0.2.0's check (iii) finds the published `quickToLabeled` exact on arms A and B.
- The closed box changes nothing on R's sample, since no point is on an upper face. Under C, `t(x)` rounds to
  exactly `1.0` once `abs(x)` is above about `2^53`. v0.2.0's half-open `[-1, 1)` then refuses the point; rp's
  closed box puts it in the right-most cell.
- **The depth limit.** `D <= 127` (Section 1). Arm A's `L + D'` passes it on wide hulls in several dimensions: ten
  axes with sides of `2^20` give `L = 200`. Arm A in general needs the BIT or BLOB labels of Section 1's TODO.
  Arm C's `d + D'` stays below 127 well into high dimensions (`d = 50`, `n = 10^9`, `c = 1`: 80).
- Two passes. R needs the hull before any label; `rp_histogram` is one aggregate pass with `lo` and `hi` given.
  Arm C needs no hull: `lo = -1`, `hi = 1`, `D = d + D'`.
- Merging. `rp_merge_states` needs one geometry, but R depends on the sample, so the R of two samples differ in
  general. The centred `C_K` is the root under which separate samples' boxes nest.

**A proposal (open: not decided).**

1. A scalar `rp_root_box(mins, maxs [, kind := 'R' | 'centred'])` returning `STRUCT(lo, hi, unit_depth)`, computed
   exactly (`frexp`, no floating `log2`), for a two-step SQL recipe: `min`/`max`, then `rp_histogram` with that
   box, `D := unit_depth + ceil(c log2 n)` and `threshold := ceil(n^alpha)`.
2. Arm C as a documented recipe first (the map in SQL, and the Jacobian on `rp_density`'s output); a named
   `transform` option only if the recipe proves awkward. **Done (2026-12-30):** `website/docs/explained.md`
   Section 14 and the explained notebook's Section 14, which adds arm C to the Cauchy comparison with its exact
   L1 error in t (where `g(t) = 1 / (pi ((1 - |t|)^2 + t^2))`, two peaks, so up to two crossings per side):
   0.169, 0.091, 0.054 at n = 10^3, 10^4, 10^5, below arm A's 0.191, 0.104, 0.062, at depth 11 to 18 against 22
   to 35.
3. Later: `root := 'hull'` on `rp_histogram_stream`, which already runs its query and can make both passes; labels
   past depth 127 for arm A.

Verify against v0.2.0's `EBHarness` runs (`docs/EXAMPLES.md`, heavy-tailed and exploding truths, arms A, B, C), as
the examples notebook does for the published choices.

## 19. Passing one histogram to rp_density once per query (option 1 built: `rp_density_scan`)

`rp_density(h, x)` gets `h` through a cross product or a scalar subquery, and DuckDB's cross product reads its
one-row side again for every chunk of rows (`CrossProductExecutor::NextValue` -> `ColumnDataCollection::Scan`,
sampled 2026-12-28). #64 made `rp_density` a macro so the cells stay out of that join; the leaves still cross it.
Measured on 10^7 2-D points, D = 40, 1,436,486 leaves (benchmark/HISTORY.md, 2026-12-28):

| how `h` reaches the rows | time |
|---|---|
| joined, whole STRUCT (before #64) | 32.6-41.1 s |
| joined, field by field (#64) | 10.7-13.9 s |
| `sum(len(h.leaves))` alone over the same join | about 6 s |
| `getvariable('h')`, a constant: DuckDB rebuilds the STRUCT's vectors for every chunk | 592 s |
| the histogram alone (`rp_histogram`) | 1.6 s |

So with many leaves the floor of any "h per chunk" design is DuckDB copying the leaves, about 6 s here. Three ways
to give `h` once:

1. **An in-out table function** (C++ API `in_out_function`; the C API has none):
   `FROM rp_density_scan((SELECT * FROM points), getvariable('h'))`, or `h := (SELECT ...)` if the binder takes it
   (Section 10: DuckDB 2.0 rejects subqueries as table function arguments, so that needs checking). Table function
   parameters are evaluated at bind, so the histogram is read and indexed once; rows stream through and come out
   with a `density` column added. No global state. Costs: a second way to compute densities, and the output must
   carry the input columns through.
2. **A handle**: `rp_histogram_ref(h) -> UBIGINT` (a 64-bit hash of the tree) stores the parsed histogram and its
   leaf index in a process-wide cache, and `rp_density_ref(ref, x)` looks it up; only 8 bytes cross the join.
   Costs: global mutable state, a cache bound and eviction, and a value that means nothing in another process or
   after eviction (an error then, never a wrong density).
3. **One row**: `rp_density_list(h, list(x))` evaluates everything in one call. No new state, but every point is
   held in one list, and row order is the only link back to the rows.

Recommended: prototype 1 and measure it against the 1.6 s floor before anything else; 2 only if 1 cannot take the
histogram at bind. Keep `rp_density` (the macro) as the default either way.

**Built (2026-12-29): option 1, `rp_density_scan(input TABLE, h, x := 'x')`** (`src/cpp/rp_density_scan.cpp`).
- `h` cannot be a scalar subquery: "Table function can have at most one subquery parameter", and the input is
  one. `getvariable('h')` and a literal work; both are evaluated before bind, where the tree is read
  (`rp_read_histogram_tree`) and indexed once.
- Rows stream through `in_out_function`, the input's columns referenced, `density` added. `x` may be any list of
  numbers, cast to DOUBLE[] per chunk.
- 10^7 points, 1.4M leaves, three runs interleaved on a loaded machine: 3.6-4.2 s and 1.9 GB with `keep_cells :=
  false`, against `rp_density`'s 14.4-15.8 s and 3.3 GB.
- With the cells the variable is the cost: `SET VARIABLE` alone took 5.4-7.6 s and 4.5 GB, the whole STRUCT made one
  Value. Bind first copied that Value again, cells included (7.8-9.9 s in all); it now drops the cells before the
  cast (`TreeOnly`), and the whole query takes about what `SET VARIABLE` does (6.3 s). So the docs say to build `h`
  with `keep_cells := false` or to set `struct_update(h, cells := NULL)` (4.5 s); `rp_select` keeps the cells.
- Option 2 (a handle) is not needed for this; it would still save the variable's copy of the leaves.
- **h as a query string** (`rp_density_scan(input, 'SELECT h FROM hist')`): bind only notes the string; the global
  init runs the query, once per execution, on an internal connection, wrapped to select the tree's fields (`{'dim': h.dim, ..., 'cells': NULL, 'leaves': h.leaves}`), so
  projection pushdown leaves the cells in storage, and reads the histogram from the result vector: no Value of the
  leaves. DuckDB allows no overloads beside a TABLE parameter, so `h` is typed ANY and bind tells a string from a
  histogram. 10^7 rows, 1.4M leaves stored in a table: 1.05-1.85 s and 0.37 GB, against 1.7-2.5 s and 1.2 GB through
  a variable (cells left out) and 12.0-12.8 s and 2.4 GB with `rp_density`. The query sees committed tables only and
  must return one row and one column; its fields are cast to the histogram's types (a literal's `[0.0]` is
  DECIMAL[]). It runs in the global init, once per execution, driven task by task like rp_histogram_stream's
  (`src/include/rp_query.hpp`): at bind `max_execution_time` did not stop it (229 s against a 1 s limit; 1.65 s at
  init), and a prepared statement now reads the histogram as it is when it executes. The global state overrides
  `MaxThreads()`: its default, 1, would run the whole pipeline on one thread (7.5-10.4 s here).

## 20. Minimum distance (MDE) selection in rp (algorithms 1 and 2 built)

`rp_select` chooses a state on the coarsening path by LOO-CV or penalised likelihood. The paper's own method, and
the one SparkDensityTree certifies, is the L1 minimum distance estimate: score candidate states against held-out
validation points over the Yatracos class (the sets where two candidates' densities differ) and keep the best.
Before algorithm 1 below was built, rp ran it only in Python, inside `notebooks/sparkdensitytree_examples.py`
(`mde_step`, `get_mde`); that port is now the acceptance check for `rp_select(method := 'mde')`. How either
compares with the published runs is a statistical question, in the README's tables (uniform-mde at 10^8 points:
6 leaves published against 2 for d = 1).

**Two algorithms upstream.**

1. `getMDE` (the published SparkDensityTree and its examples; the notebook's port): from the finest state, take
   `k` states spaced along the path, score them, and zoom in around the best until the best and the next finer
   candidate differ by at most `k / 2` leaves. Each round scores `k` states over the atoms of their common
   refinement, `O(k^3 · atoms)` (k^2 pairs, k integrals each). Heuristic in its stopping rule.
2. v0.2.0's gap search (`l1mde/refined/Selection.scala`, `search`; `Backtrack.scala`): states indexed by steps
   along the path P (or P_c, chains merged at once), spaced by arc length in L1 units; a gap is split while half
   its arc exceeds `max(xi · low_J, eps0)` (`splitsExact`), with `low_J = Delta_u + Delta_u' - 2 Dbar - arc_J / 2`
   from the two end scores and a deviation bound `Dbar` fixed
   from `|P|` and the number of validation points before they are read (`P(E^c) <= 2 |P|^2 exp(-2 n' Dbar^2)`,
   `delta = 1/20`). Scores and the settling test are exact (BigInt), and an optional floor
   `f_e = (1 - e) f + e · uniform` keeps every density positive. It is what the book proves; ProveDog has no test
   vectors for it yet (only labels, merge walks, count tables, pavings, thresholds), so rp would be checked
   against the Scala code, not the proofs.

**Proposed API.** `rp_select(h, method := 'mde', validation := hv, k := 10)`, where `hv` is an `rp_histogram` of
the validation points on the same root box and depth D, kept with its cells (`keep_cells := true`): its depth-D
cell counts give every count the Yatracos sets need (a validation cell falls in exactly one atom: its deepest
ancestor among the candidates' leaves). No change to the histogram STRUCT or the blob format. `rp_coarsening_path`
could gain a column for the scored states later. Errors: `hv` NULL, another box or D, no cells; `k < 4` or fewer
leaves than `k` (CHANGES-2026 fix 2: `getMDE` never ends for `k <= 3`; the notebook's `mde_step` divides by zero
at `k = 1`).

**Plan.**

1. Algorithm 1 first, in the core (`src/core/rp_coarsen.cpp`): the path's merges are already computed by
   `CoarseningPath`, so a candidate state is `CoarsenTo(h, path, step)`; atoms are the common refinement of the
   candidates' leaves (one merge walk over the sorted labels, as `rp_l1_distance` does); validation cells map to
   atoms by binary search on the labels. Acceptance check: the notebook's Python port and `rp_select` choose the
   same state on every example (`make examples`); the published runs are compared statistically, not for
   equality.
2. Algorithm 2 after, as `method := 'mde_exact'` or a `refined := true` option, checked against v0.2.0's
   `SelectionSpec` (the search against brute force) and `SelectionExactSpec` (`Dbar` and the settling test) run
   through the Scala code (`MDETests` tests algorithm 1); floors (`floor := e`) with it.

Not decided: whether algorithm 2 should replace 1 as `'mde'` once both exist (1 is what the published results
used; 2 is what the book proves), and whether the validation histogram should instead be a second table of points
(simpler to call, but rp would then count the cells itself).

**Built (2026-12-29): algorithm 1, `rp_select(h, method := 'mde', validation := hv, k := 10)`.**
- `src/core/rp_mde.cpp`: `LeavesAt` replays the path once for all of a round's candidates; the family of their
  leaves gives the atoms (a node less its family children), each candidate's density on each atom (its leaf at or
  above the node) and the validation share (a depth-D cell goes to its deepest family ancestor; the denominator is
  `hv.n + hv.n_skipped`, so points outside the box count as in getMDE); `Deltas` is the notebook's
  `scheffe_deltas`; `SelectMde` its `get_mde`, the first minimum (the coarsest on ties) kept.
- Checks: `TestMde` compares the deltas with a brute force over every depth-D cell (D = 10) and the choice with
  getMDE written out over it, on 8 mixtures; leaving out the children's volume fails it. The examples notebook
  now also runs `rp_select(method := 'mde')` and asserts its leaves equal the Python's, in every example
  (`RP_EXAMPLES_N=1000000 make examples`: passed). `test/sql/rp_select_mde.test`: the result, NULLs and errors.
- Input checks: `k >= 4`, at least `k` leaves, validation points present, the same box and D, cells kept.
- The atoms are built by sweeps, not hash lookups (2026-12-30): the candidates' leaves k-way merged in tree order
  (by leftmost depth-D cell, then ancestor first), a stack of open ancestors giving each node's parent, inherited
  densities and remaining volume, and the sorted validation cells walked with it. 1.08M leaves, 2.5M validation
  cells: 22.8-23.7 s to 7.6-8.1 s (benchmark/HISTORY.md).

**Built (2026-12-31): algorithm 2, `rp_select(h, method := 'mde_exact', validation := hv, k := 16, xi := 0.1,
eps0 := 0.001)`** (`src/core/rp_mde_exact.cpp`), a port of `Selection.search` with `Backtrack.LeastCount`, P (no
atomic chains) and no floor.
- Its own path: v0.2.0's backtrack merges the cherry of least count with ties to the least label (`heapOrder` is
  the heap code), not rp's leftmost-cell tie-break, so ties can be merged in another order than
  `rp_coarsening_path`'s. Arcs are |a - b| per merge, integers.
- Atoms are s*'s completion leaves (its stored leaves and the empty children of internal nodes); a state's mass on
  one is the integer `c 2^(|L| + D - |j|)` (below 2^191, summed in a fixed 256-bit type); scores
  `|phin S - n' 2^D n_A|` and the settling test (`splitsExact`, with Dbar, xi, eps0 as exact binary fractions) use a
  small arbitrary-precision integer.
- Scoring follows the path: a set's mass on every state at once is carried one merge at a time (add the merged
  node's term, take its children's), the per-set volumes summed bottom-up in path order, so each Yatracos set costs
  O(atoms + steps), not O(atoms) per state. The first version scored atom by atom per state (|U|^3 atoms): a 4,300-leaf
  histogram took over 10 minutes; now 16 s for the query.
- Dbar is `dbarFor` with C++'s `log` and `sqrt` and four `nextafter`s: equal to the Scala's double in all 200 cases.
- Checks: `TestMdeExactVectors` replays 200 cases written by v0.2.0's own `Selection.search`
  (`tools/vectors/RpVectorsGen.scala`; `test/core/data/mde_exact_vectors.txt`): the same states scored (U), the
  same state chosen, the same leaves, the same Dbar, all 200. Disabling the settling test leaves U equal in 93.
  `test/sql/rp_select_mde.test` and a `test_interrupt` case.
- Not ported: `LeastDifference`, atomic chains (P_c), floors, the `fast` float mode.

## 21. Axis-rule pavings: a data-chosen split axis per node

**The problem.** rp splits every node along the first widest side of its own box (`SplitOrder`, the reference's
`splitOrderToDepth`), so the axis depends on the depth alone: on a cube the axes are cut in turn. In high dimensions
most of those cuts fall on columns that carry no structure (the anomaly notebook, its noise-column section: "Most
of those cuts fall on noise columns"), and the depth is spent there.

**SparkDensityTree v0.2.0** (`l1mde/refined/AxisRule.scala`, `ArpCode.scala`; the book's Dfn-AxisRulePaving):

- A split rule rho maps a node (its heap code) to the axis its box is cut along, always at the midpoint. Beyond its
  entries the default rho_0 applies: the first widest side of the node's own box, ties to the lowest index, which is
  rp's rule today.
- `fit` builds rho top-down from the training points and freezes it: a node is split iff it holds more than the cap
  (the SEB count limit) and lies above depth D, as the tree is. Its axis (`choose`): among the admissible axes, the
  one whose halves differ most in count, |a - b| compared exactly (the log-likelihood gain of a split increases in
  |a - b| at a fixed count); ties to the longest side, then the lowest index.
- The noise gate keeps rho_0's axis unless `(|a - b|_best - |a - b|_rho0)^2 > z2 c`, in integers; `z2 = 9` is three
  standard deviations of one `a - b` at a flat node.
- The aspect guard g >= 1 admits axis j only if afterwards no side is more than `2^g` times another
  (`s_j - 1 >= max_k s_k - g` in side exponents); rho_0's axis is always admissible, so the fallback is legal.
- The fit is a function of integer counts per (node, axis, half) and a fixed tie order: it does not depend on how the
  points are partitioned. Its sufficient statistic is a per-axis index map (Lem-ARPStatistic, `ArpCode.IndexMap`):
  each point's cell index along every axis at a fixed resolution, counted; maps add over batches, and the fit from
  the map equals the fit from the points.
- Labels are path codes under the rule: the p-th cut reads one bit of the index of the axis the rule names there.
  Two rules give one path code to different cells, so histograms under different rules are compared only through
  per-axis keys (`ArpKey`) or by restriction, never by label.

**What it would mean for rp.**

1. *The aggregate keeps the index map, not path labels.* `rp_histogram(..., axes := 'data', guard := 1, noise := 9)`:
   each point's key is its cell index along every axis at A bits, A = `min(D, floor((D + sum_i (s_j - s_i)) / d) +
   g)` per axis (E5; on a cube `floor(D / d) + g`), counted like cells today (the dense array, the flat table, the
   parallel merge all apply: a key is a fixed-width integer). Combine adds maps, so the parallel aggregate stays
   exact. Finalize fits the rule from the map top-down (the SEB splits with the chosen axes), then labels each key
   under the rule and builds the tree as now. The key needs d·A bits: `D + d g` on a cube, under 128 for D + d g <=
   127 (D = 100, d = 10, g = 2: 120). Wider keys need the BLOB labels of Section 1's TODO.
2. *The STRUCT gains the rule.* A field `rule STRUCT(label UHUGEINT, axis UTINYINT)[]`: one entry per internal node
   whose axis is not rho_0's (the "cuts the data moved"; nodes not listed follow rho_0), NULL or empty for today's
   histograms. Labels keep their meaning under the rule; depth, volume and density do not depend on it (a cell's
   volume is the root's times `2^-depth` whatever the axes), so `rp_leaves`, the coarsening path, `rp_select` and
   both MDEs work unchanged on labels.
3. *Point location reads the rule.* `rp_cell(x, h)` (a new form), `rp_density` and `rp_density_scan` descend from
   the root taking each node's axis from the rule (O(depth) map lookups) instead of one split order per depth.
4. *Blob format version 2.* The rule after the leaves; version 1 blobs read as rho_0 everywhere. Merging two states
   (`rp_merge_states`) under different rules is not a label merge: either keep the index map in the blob (exact:
   add the maps, fit again) or refuse different rules. Keeping the map is what makes merging exact, as for cells.
5. *Distances.* `rp_l1_distance` and `rp_l1_parts` need the two histograms' cells on one paving: equal rules (or both
   rho_0) as today; different rules through per-axis keys (`ArpKey` meets), later.
6. *Not in the first version:* `rp_histogram_stream` (its GROUP BY would group index keys instead of labels; the
   fit then runs on the grouped map), SPC (the fit is defined with the count cap), the canonical tree and union
   search (`ArpCode` E4, `UnionSearch.scala`).

**Checks, when built.** v0.2.0 ships no ProveDog vectors for the axis rule yet (`docs/TRACEABILITY.md`), so as for
`mde_exact`: run its `AxisRule.fitLocal` on random point sets through sbt (`tools/vectors/`), write the entries and
the leaves, and replay them in a core test; with `axes := 'widest'` everything must stay byte for byte as today.
The anomaly notebook's noise-column section is the place to show the effect.

**Built (2026-12-31).** `rp_histogram(..., axes := 'data', guard := 1, noise := 9)`; `'widest'` stays the default
and is unchanged (the SQL tests, and `rp_density` at 10^7 points within run-to-run noise). As built, where it
differs from the plan above:

- *Keys* (`AxisKeyBits`, `AxisKey`, `src/core/rp_axisrule.cpp`): A_j = `min(D, floor((D + sum_i log2(w_j / w_i)) /
  d) + g + 1)` bits per axis, as the reference's caps (one more than item 1 says), packed axis 0 first, with a
  marker bit above them so a key is a label of depth sum(A_j) and counts in the existing `CellCounts`. Keys need
  sum(A_j) <= 127: about `D + d (g + 1) <= 127`.
- *Fit* (`FitAxisRule`): top-down over the sorted keys, partitioned in place at each cut. All 60 cases of
  `test/core/data/axis_rule_vectors.txt` (`AxisRule.fitLocal`, written by `tools/vectors/RpAxisRuleGen.scala`)
  match entry for entry and leaf for leaf; without the noise gate 33 do, without the guard the fit runs out of key
  bits. The same test locates every point through the rule (`CellOfRule`) and finds it in the leaf the fit counted
  it in, and checks that an empty rule is `CellOf`.
- *No index map is kept*: the histogram has the rule and the leaves, no cells. So no blob and no merging (item 4 is
  not built), and `rp_select` refuses `'mde'` and `'mde_exact'`, whose validation cells are rho_0's depth-D cells
  (item 2 assumed they would work on labels; they do not, because a label is another box under another rule).
  `rp_l1_distance` and `rp_l1_parts` refuse different rules (item 5's first half). No `rp_cell(x, h)` yet.
- *The STRUCT* gains `rule` as its last field, NULL for no rule. `rp_density` reads it through `rp_rule_of(h)`,
  which is bound from h's type: `h.rule`, or a NULL rule for a STRUCT stored before the field existed. Those
  ten-field STRUCTs reach every other function through a registered cast (any STRUCT to the histogram type, by
  field name, only `rule` allowed missing): DuckDB casts STRUCTs implicitly only between equal field counts.
- *Point location* (`CellOfRule`): one hash lookup per level. At 10^7 points, D = 40 and 1.45 million leaves,
  `rp_density_scan` took 2.1 s under a rule of 1,342 entries against 1.0 s without one; fitting took 3.1 s against
  0.6-0.8 s for `'widest'` (the fit is single-threaded).

**Open, for the user.** The parameter names (`axes := 'data'`, `guard`, `noise`); whether `rp_histogram` keeps
`axes := 'widest'` as its default (yes, proposed); whether blobs keep the index map (exact merges, larger blobs) or
only the rule (smaller, no merging across rules); and the size limit `D + d g <= 127` until wider labels exist.
