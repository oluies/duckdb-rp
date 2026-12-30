# /// script
# requires-python = ">=3.15"
# dependencies = ["marimo", "duckdb==2.0.1", "numpy", "pyarrow", "matplotlib"]
# ///
"""The SparkDensityTree-examples notebooks, run on rp, with their published results next to ours.

lamastex/SparkDensityTree-examples (Apache-2.0) runs the SparksInTheDark reference on Databricks: a 5D
Gaussian at 10^7 points, 1D normal and uniform MDE at 10^7, and uniform and line-mixture data at 1 TB.
This notebook runs each on rp with the notebook's own settings (the 1 TB ones at 10^7 points with the same
points-per-count-limit ratio), does the minimum distance estimate (MDE) the way the reference's getMDE does,
and compares with the numbers printed in the exported notebooks.

Run: RP_EXTENSION=build/release/extension/rp/rp.duckdb_extension uvx marimo edit --sandbox notebooks/sparkdensitytree_examples.py
RP_EXAMPLES_N=1000000 runs every example at 10^6 points instead (quicker; the checks against the published
numbers then only print).
"""

import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import heapq
    import json
    import math
    import os
    import time
    from dataclasses import dataclass

    import duckdb
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pyarrow as pa

    return dataclass, duckdb, heapq, json, math, mo, np, os, pa, plt, time


@app.cell
def _(mo):
    mo.md(r"""
    # SparkDensityTree examples on rp

    [SparkDensityTree-examples](https://github.com/lamastex/SparkDensityTree-examples/tree/main/notebooks)
    are the Databricks notebooks of the reference implementation
    ([SparksInTheDark](https://github.com/gallenaxel/SparksInTheDark)). Each follows four stages:

    1. **root box**: the hull of the training and validation data (or a fixed box);
    2. **labelling**: every point gets its cell at a deep depth $D$ (`quickToLabeled`; here `rp_cell` inside
       `rp_histogram`);
    3. **merging to the count limit**: the coarsest tree with no leaf above the limit (`mergeLeavesHistogram`;
       here `rp_histogram(..., threshold := limit)`, the SEB tree);
    4. **minimum distance estimate**: a Scheffé tournament on held-out validation data over histograms along the
       path from the finest tree to the root (`getMDE`).

    rp does stages 1 to 4: stage 4 is `rp_select(h, method := 'mde', validation := ...)`. The notebook also
    runs its own Python and SQL port of it, following `MinimumDistanceEstimation.scala` step by step, for the
    trace below and as an independent check: each example asserts both choose the same state. Below, each
    example runs with the notebook's parameters, and its results sit next to the ones printed in the exported
    notebook. The random draws differ (Spark's generator against numpy's), so leaf counts can agree only
    statistically.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## How the MDE is done

    **Candidates.** The reference backtracks the finest histogram one merge at a time, always merging the
    cherry of smallest count, ties to the leftmost (SparkDensityTree v0.2.0's rule), and takes $k$ states
    `stepSize` merges apart (`spacedBacktrack`).
    `rp_coarsening_path` merges in the same order, and `make compare_reference` checks that its path equals
    the reference's. Here, each internal node of the finest tree gets its merge rank $r$ in that order. A node
    is then a leaf of the state after $s$ merges exactly when

    $$r(\text{node}) < s \le r(\text{parent}),$$

    (finest leaves: $s \le r(\text{parent})$), so every state of the path comes from the finest tree without
    another pass over the data. Two checks tie this to rp. After all merges of nodes with count
    $\le 2c$, the state must equal rp's SEB tree at count limit $2c$, built from the same depth-$D$ cells
    (`rp_merge_states(rp_to_blob(...), NULL)` rebuilds the threshold tree, as `rp_histogram` does). And the
    chosen state becomes an rp histogram through `rp_to_blob` and `rp_from_blob` (the finest histogram with
    its leaves replaced), which reject leaves that do not partition the cells.

    **Tournament.** For candidates $f_1, \dots, f_k$, each ordered pair gives a Scheffé set
    $A_{ij} = \{f_i > f_j\}$, and

    $$\Delta_t = \max_{i \ne j} \Big| \int_{A_{ij}} f_t - \mu_n(A_{ij}) \Big|,$$

    with $\mu_n$ the empirical measure of the validation points. The MDE is the $t$ with the smallest
    $\Delta_t$ (the coarsest on ties). The candidates' leaves form a nested family. Its *atoms* (a node
    minus its children in the family) are where every $f_t$ is constant, so the integrals are sums over
    atoms. Each validation point is labelled once at depth $D$ with `rp_cell`, and its atom is its deepest
    ancestor in the family (a hash join, in SQL).

    **Zooming** (`getMDE`): after a round, the next one searches between the best and the next finer
    candidate, from `largest` down to `largest - 2 * sizeDiff`, until the two differ by at most $k/2$
    leaves, then once more with step 1.
    """)
    return


@app.cell
def _(dataclass, heapq, math, np, pa, time):
    class Profile:
        """Wall time per stage, summed over repeats: `with prof("stage"): ...`."""

        def __init__(self):
            self.seconds, self.calls, self._name = {}, {}, None

        def __call__(self, name):
            self._name = name
            return self

        def __enter__(self):
            self._stack = getattr(self, "_stack", []) + [(self._name, time.perf_counter())]

        def __exit__(self, *exc):
            name, t = self._stack.pop()
            self.seconds[name] = self.seconds.get(name, 0.0) + time.perf_counter() - t
            self.calls[name] = self.calls.get(name, 0) + 1

    # ---------------------------------------------------------------- distributions (pure)

    def normal(d):
        return (
            lambda rng, n: rng.standard_normal((n, d)),
            lambda x: np.exp(-0.5 * (x * x).sum(1)) / (2 * math.pi) ** (d / 2),
        )

    def uniform(d):
        return (lambda rng, n: rng.random((n, d)), lambda x: np.ones(len(x)))

    @dataclass(frozen=True)
    class Gaussians:
        """An isotropic Gaussian mixture: weights w, means m (k x d), scales s (k)."""

        w: np.ndarray
        m: np.ndarray
        s: np.ndarray

    def line_mixture(start, end, num, alpha, beta, scale):
        """LineMixture: num Gaussians equidistant on start..end, weighted by a Beta(alpha, beta) density."""
        start, end = np.asarray(start, float), np.asarray(end, float)
        t = (0.5 + np.arange(num)) / num
        w = t ** (alpha - 1) * (1 - t) ** (beta - 1)
        return Gaussians(w / w.sum(), start + np.outer(t, end - start), np.full(num, scale))

    def mixture(parts, weights):
        lw = np.asarray(weights) / sum(weights)
        return Gaussians(
            np.concatenate([p.w * a for p, a in zip(parts, lw)]),
            np.vstack([p.m for p in parts]),
            np.concatenate([p.s for p in parts]),
        )

    def gaussians(g):
        d = g.m.shape[1]

        def sample(rng, n):
            k = rng.choice(len(g.w), size=n, p=g.w)
            return rng.standard_normal((n, d)) * g.s[k, None] + g.m[k]

        def pdf(x):
            sq = ((x[:, None, :] - g.m[None]) ** 2).sum(2) / g.s**2
            return (g.w * np.exp(-0.5 * sq) / (2 * math.pi * g.s**2) ** (d / 2)).sum(1)

        return sample, pdf

    def depth_for_side(lo, hi, side):
        """descendBoxPrime(...).dropWhile(_.widths.max > side).head.depth: halve the first widest side."""
        w, depth = np.asarray(hi, float) - np.asarray(lo, float), 0
        while w.max() > side:
            w[int(np.argmax(w))] /= 2
            depth += 1
        return depth

    def depth_for_volume(lo, hi, vol):
        """The same, with dropWhile(_.volume > vol)."""
        return math.ceil(math.log2(math.prod(h - l for l, h in zip(lo, hi)) / vol))

    # ---------------------------------------------------------------- MDE (pure)

    def scheffe_deltas(vol, dens, val_w):
        """Delta_t = max over ordered pairs (i, j) of |int_{f_i > f_j} f_t - mu_n(f_i > f_j)| (mdeStep).

        dens is atoms x k (each candidate's density on each atom), vol the atoms' volumes and val_w the
        fraction of validation points in each atom.
        """
        k = dens.shape[1]
        deltas = np.zeros(k)
        for i in range(k):
            for j in range(k):
                if i != j:
                    a = dens[:, i] > dens[:, j]
                    integral = (vol[a, None] * dens[a]).sum(0)
                    deltas = np.maximum(deltas, np.abs(integral - val_w[a].sum()))
        return deltas

    @dataclass(frozen=True)
    class LeafCurve:
        """L(c), the number of leaves of the SEB tree at count limit c, at its breakpoints cs (ascending)."""

        cs: np.ndarray
        leaves: np.ndarray

        def at(self, c):
            return int(self.leaves[np.searchsorted(self.cs, c, side="right") - 1])

    def leaf_curve(lo, hi, c_min):
        """A node is a leaf at c iff lo <= c < hi, so L(c) = #{lo <= c} - #{hi <= c}."""
        cs = np.unique(np.concatenate([[c_min], lo[lo >= c_min], hi[(hi >= c_min) & (hi < np.iinfo(np.int64).max)]]))
        leaves = np.searchsorted(np.sort(lo), cs, side="right") - np.searchsorted(np.sort(hi), cs, side="right")
        return LeafCurve(cs, leaves)

    # ---------------------------------------------------------------- rp (I/O)

    def load(con, name, x):
        tbl = pa.table({"x": pa.FixedSizeListArray.from_arrays(pa.array(x.ravel()), x.shape[1])})  # noqa: F841
        con.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT x::DOUBLE[] AS x FROM tbl")

    def merge_ranks(labels, cnt, finest_leaf):
        """The backtracking order: repeatedly merge the cherry of smallest count, ties to the leftmost (the
        least leftmost depth-D cell, then the ancestor), as rp_coarsening_path and SparkDensityTree v0.2.0 do
        (NOTES.md, Section 15). A node can merge once its internal children have. Returns each node's rank (the
        finest leaves get -1)."""
        index = {label: i for i, label in enumerate(labels)}
        deepest = max(label.bit_length() for label in labels)  # any common depth gives the same order as D

        def key(i):
            label = labels[i]
            return int(cnt[i]), label << (deepest - label.bit_length()), label

        pending = np.zeros(len(labels), dtype=np.int64)
        for label, leaf in zip(labels, finest_leaf):
            if not leaf and label > 1:
                pending[index[label >> 1]] += 1
        heap = [key(i) for i in range(len(labels)) if not finest_leaf[i] and pending[i] == 0]
        heapq.heapify(heap)
        rank = np.full(len(labels), -1, dtype=np.int64)
        r = 0
        while heap:
            *_, label = heapq.heappop(heap)
            rank[index[label]] = r
            r += 1
            if label > 1:
                p = index[label >> 1]
                pending[p] -= 1
                if pending[p] == 0:
                    heapq.heappush(heap, key(p))
        return rank

    def finest_nodes(con, prof):
        """Every node of the finest tree, and the backtracking steps [lo, hi) during which it is a leaf."""
        with prof("path: nodes of the finest tree (SQL)"):
            rows = con.execute("""
            WITH lv AS (SELECT label, depth, count FROM rp_leaves((SELECT h FROM finest))),
            a AS (SELECT label >> s::UHUGEINT AS label, depth - s AS depth, count, s
                  FROM (SELECT label, depth, count, unnest(range(0, depth + 1)) AS s FROM lv))
            SELECT label, any_value(depth), sum(count)::BIGINT, bool_or(s = 0) FROM a GROUP BY label
            """).fetchall()
        labels = [int(r[0]) for r in rows]
        depth, cnt, leaf = (np.array([r[i] for r in rows]) for i in (1, 2, 3))
        with prof("path: merge ranks (Python heap)"):
            rank = merge_ranks(labels, cnt, leaf)
        index = {label: i for i, label in enumerate(labels)}
        never = np.iinfo(np.int64).max
        lo = np.where(leaf, 0, rank + 1)
        hi = np.array([rank[index[label >> 1]] + 1 if label > 1 else never for label in labels])
        root_vol = con.execute("SELECT any_value(volume * pow(2, depth)) FROM rp_leaves((SELECT h FROM finest))").fetchone()[0]
        tbl = pa.table({"label": pa.array([str(x) for x in labels]), "depth": depth, "cnt": cnt,  # noqa: F841
                        "volume": root_vol * np.exp2(-depth.astype(float)), "lo": lo, "hi": hi})
        with prof("path: node table to DuckDB"):
            con.execute("CREATE OR REPLACE TABLE nodes AS SELECT label::UHUGEINT AS label, * EXCLUDE (label) FROM tbl")
        return lo, hi, cnt, rank

    def candidates(con, steps, n):
        """Candidate t's leaves (t = 0 the coarsest): the nodes with lo <= s_t < hi."""
        con.execute("CREATE OR REPLACE TABLE limits AS SELECT * FROM (VALUES "
                    + ", ".join(f"({t}, {st})" for t, st in enumerate(steps)) + ") v(t, s)")
        con.execute(f"""
            CREATE OR REPLACE TABLE cand AS
            SELECT t, label, depth, cnt, volume, cnt / ({n} * volume) AS density
            FROM nodes JOIN limits ON lo <= s AND s < hi
        """)

    def histogram_at(con, step, n, depth, table):
        """The histogram after `step` merges, as an rp histogram, all in DuckDB: the finest one with its leaves
        replaced (left to right), then through rp_to_blob, which validates it (the leaves must partition the
        depth-D cells), and rp_from_blob, which recomputes the leaves' depth, volume and density."""
        candidates(con, [step], n)
        con.execute(f"""
            CREATE OR REPLACE TABLE {table} AS
            SELECT rp_from_blob(rp_to_blob(struct_update(h, leaves := (
                SELECT list({{'label': label, 'depth': depth::INTEGER, 'count': cnt::BIGINT, 'volume': volume,
                              'density': density}} ORDER BY label << ({depth} - depth)::UHUGEINT)
                FROM cand)))) AS h
            FROM finest
        """)

    def atoms(con, k):
        """The atoms of the candidates' nested leaf family: their family node, volume and densities (atoms x k)."""
        con.execute("""
            CREATE OR REPLACE TEMP TABLE fam AS SELECT DISTINCT label, depth, volume FROM cand;
            CREATE OR REPLACE TEMP TABLE anc AS
                SELECT label, s, label >> s::UHUGEINT AS a FROM (SELECT label, unnest(range(0, depth + 1)) AS s FROM fam);
            CREATE OR REPLACE TEMP TABLE par AS
                SELECT anc.label, arg_min(anc.a, anc.s) AS parent
                FROM anc SEMI JOIN fam ON fam.label = anc.a WHERE anc.s > 0 GROUP BY anc.label;
        """)
        rows = con.execute("""
            WITH rem AS (
                SELECT f.label, f.volume - coalesce(sum(c.volume), 0) AS vol, f.volume AS own
                FROM fam f LEFT JOIN par p ON p.parent = f.label LEFT JOIN fam c ON c.label = p.label
                GROUP BY f.label, f.volume),
            dens AS (
                SELECT anc.label, list(c.density ORDER BY c.t) AS ds, list(c.t ORDER BY c.t) AS ts
                FROM anc JOIN cand c ON c.label = anc.a GROUP BY anc.label)
            SELECT r.label, r.vol, d.ts, d.ds FROM rem r JOIN dens d USING (label)
            WHERE r.vol > 1e-14 * r.own
        """).fetchall()
        dens = np.zeros((len(rows), k))
        for a, (_, _, ts, ds) in enumerate(rows):
            dens[a, ts] = ds
        return [r[0] for r in rows], np.array([r[1] for r in rows]), dens

    def validation_weights(con, labels, depth):
        """The fraction of validation points in each atom: the atom of a depth-D validation cell (vcell) is its
        deepest ancestor in the family."""
        dmin, dmax = con.execute("SELECT min(depth), max(depth) FROM fam").fetchone()
        rows = con.execute(f"""
            SELECT atom, sum(n) FROM (
                SELECT v.label, any_value(v.n) AS n, arg_max(f.label, f.depth) AS atom
                FROM (SELECT label, n, unnest(range({depth - dmax}, {depth - dmin} + 1)) AS s FROM vcell) v
                JOIN fam f ON f.label = v.label >> v.s::UHUGEINT
                GROUP BY v.label)
            GROUP BY atom
        """).fetchall()
        index = {label: a for a, label in enumerate(labels)}
        w = np.zeros(len(labels))
        for atom, cnt in rows:
            w[index[atom]] = cnt
        return w / con.execute("SELECT sum(n) FROM vcell").fetchone()[0]

    def mde_step(con, curve, largest, stop, k, depth, n, last, log, prof):
        """One mdeStep: from the state `largest` (in merges), k states stepSize merges apart, towards `stop`
        leaves (spacedBacktrack). Returns (best state, the next finer one)."""
        stop_index = curve.at(largest) - stop
        step = max(stop_index // (k - 1), 1)
        lim = min(stop_index, curve.at(largest) - 1)
        steps = sorted({min(largest + i * step, last) for i in range(lim // step + 1)}, reverse=True)  # coarsest first
        with prof("MDE: candidate leaves (SQL)"):
            candidates(con, steps, n)
        with prof("MDE: atoms (SQL)"):
            labels, vol, dens = atoms(con, len(steps))
        with prof("MDE: validation cells to atoms (SQL)"):
            w = validation_weights(con, labels, depth)
        with prof("MDE: Scheffé integrals and deltas (numpy)"):
            deltas = scheffe_deltas(vol, dens, w)
        b = int(np.argmin(deltas))  # the first minimum: the coarsest on ties, as in mdeStep
        log(f"{curve.at(steps[-1])} .. {curve.at(steps[0])} leaves ({len(steps)}): "
            f"best {curve.at(steps[b])} leaves, delta {deltas[b]:.3g}")
        return steps[b], steps[min(b + 1, len(steps) - 1)]

    def get_mde(con, curve, k, depth, n, last, log, prof):
        """getMDE: zoom in until the best and the next finer candidate differ by at most k/2 leaves."""
        best, larger = mde_step(con, curve, 0, 1, k, depth, n, last, log, prof)
        warned = best == 0
        if warned:
            log("WARNING: best histogram is the largest, consider larger starting histogram!")
        size_diff = curve.at(larger) - curve.at(best)
        while size_diff > k / 2:
            best, larger = mde_step(con, curve, larger, curve.at(larger) - 2 * size_diff, k, depth, n, last, log, prof)
            size_diff = curve.at(larger) - curve.at(best)
        if size_diff > 1:
            best, larger = mde_step(con, curve, larger, curve.at(larger) - 2 * size_diff, 2 * size_diff + 1,
                                    depth, n, last, log, prof)
        return best, warned

    def l1_error(con, table, pdf, sample, rng, exact_uniform):
        """Uniform: exact, sum vol |dens - 1| + (1 - covered volume). Else 2 E_f[(1 - fhat(X)/f(X))_+] on 2e5 points."""
        if exact_uniform:
            err, vol = con.execute(
                f"SELECT sum(volume * abs(density - 1)), sum(volume) FROM rp_leaves((SELECT h FROM {table}))"
            ).fetchone()
            return err + (1 - vol)
        x = sample(rng, 200_000)
        load(con, "mc", x)
        fhat = con.execute(f"SELECT rp_density((SELECT h FROM {table}), x) AS f FROM mc ORDER BY rowid").fetchnumpy()["f"]
        return float(2 * np.maximum(1 - fhat / pdf(x), 0).mean())

    # ---------------------------------------------------------------- one example, the four stages

    def run(con, ex, n, k=10):
        sample, pdf = ex["dist"]
        trace, prof = [], Profile()
        t0 = time.perf_counter()
        with prof("data: generate (numpy)"):
            rng = np.random.default_rng(ex["seed"])
            n_val = int(n * ex["val_ratio"])
            train, val = sample(rng, n), sample(rng, n_val)
        # stage 1: the root box
        with prof("stage 1: root box (numpy)"):
            lo, hi = ex.get("box") or (np.minimum(train.min(0), val.min(0)).tolist(),
                                       np.maximum(train.max(0), val.max(0)).tolist())
        match ex["depth"]:
            case ("side", side):
                depth = depth_for_side(lo, hi, side)
            case ("volume", vol):
                depth = depth_for_volume(lo, hi, vol(n))
            case int(fixed):
                depth = fixed
        limit = ex["limit"](n)
        box = f"{list(lo)}::DOUBLE[], {list(hi)}::DOUBLE[]"
        with prof("data: load into DuckDB (Arrow)"):
            load(con, "train", train)
            load(con, "val", val)
        del train, val
        # stages 2 and 3: label at depth D and merge to the count limit
        with prof("stages 2-3: rp_histogram, finest"):
            con.execute(f"CREATE OR REPLACE TABLE finest AS SELECT rp_histogram(x, {box}, {depth}, threshold := {limit}) AS h FROM train")
        with prof("validation: rp_cell + GROUP BY"):
            con.execute(f"CREATE OR REPLACE TABLE vcell AS SELECT rp_cell(x, {box}, {depth}) AS label, count(*) AS n FROM val GROUP BY 1")
        n_in, finest_leaves = con.execute("SELECT h.n, len(h.leaves) FROM finest").fetchone()
        t1 = time.perf_counter()
        # stage 4: the minimum distance estimate, over the backtracking path of the finest histogram
        lo_s, hi_s, cnt, rank = finest_nodes(con, prof)
        with prof("path: leaf curve (numpy)"):
            curve = leaf_curve(lo_s, hi_s, 0)
        assert curve.at(0) == finest_leaves
        last = int(rank.max()) + 1  # the root
        # a check of the path: after the merges of every node with count <= 2 * limit, the tree is the SEB tree
        # of count limit 2 * limit, as rp builds it from the same depth-D cells: rp_merge_states with NULL rebuilds
        # the threshold tree from the cells (no second pass over the points)
        with prof("check: path state vs rp's tree at 2c"):
            histogram_at(con, int((rank >= 0)[cnt <= 2 * limit].sum()), n_in, depth, "derived")
            con.execute(f"""
                CREATE OR REPLACE TABLE seb2 AS
                SELECT rp_from_blob(rp_merge_states(rp_to_blob(struct_update(h, threshold := {2 * limit}::DOUBLE)), NULL)) AS h
                FROM finest
            """)
            same = "SELECT label, count FROM rp_leaves((SELECT h FROM {}))"
            assert con.execute(f"({same.format('derived')}) EXCEPT ({same.format('seb2')})").fetchall() == []
            assert con.execute(f"({same.format('seb2')}) EXCEPT ({same.format('derived')})").fetchall() == []
        t_check = prof.seconds["check: path state vs rp's tree at 2c"]
        best, warned = get_mde(con, curve, k, depth, n_in, last, trace.append, prof)
        t_mde = time.perf_counter() - t1 - t_check
        with prof("MDE: the chosen state as an rp histogram"):
            histogram_at(con, best, n_in, depth, "mde")
        # the same choice in SQL: rp_select(method := 'mde') over a histogram of the validation points (NOTES.md,
        # Section 20), its leaves equal to the Python's
        with prof("check: rp_select(method := 'mde') in SQL"):
            con.execute(f"CREATE OR REPLACE TABLE vhist AS SELECT rp_histogram(x, {box}, {depth}, threshold := {limit}) AS h FROM val")
            con.execute(f"CREATE OR REPLACE TABLE mde_sql AS SELECT rp_select(f.h, method := 'mde', validation := v.h, k := {k}) AS h FROM finest f, vhist v")
            same = "SELECT label, count FROM rp_leaves((SELECT h FROM {}))"
            assert con.execute(f"({same.format('mde')}) EXCEPT ({same.format('mde_sql')})").fetchall() == []
            assert con.execute(f"({same.format('mde_sql')}) EXCEPT ({same.format('mde')})").fetchall() == []
        with prof("LOO-CV: rp_select"):
            con.execute("CREATE OR REPLACE TABLE loocv AS SELECT rp_select(h) AS h FROM finest")
        leaves = {t: con.execute(f"SELECT len(h.leaves) FROM {t}").fetchone()[0] for t in ("finest", "mde", "loocv")}
        mc = np.random.default_rng(99)
        exact = ex.get("exact_uniform", False)
        with prof("L1 error: rp_density on 2e5 fresh points x 3" if not exact else "L1 error: exact (rp_leaves) x 3"):
            l1 = {t: l1_error(con, t, pdf, sample, mc, exact) for t in ("finest", "mde", "loocv")}
        extra = ex["extra"](con) if "extra" in ex else {}
        con.execute(f"CREATE OR REPLACE TABLE mde_{ex['name']} AS SELECT h FROM mde")  # kept for the pictures
        return dict(n=n, n_val=n_val, depth=depth, limit=limit, finest=finest_leaves, mde=leaves["mde"],
                    lo=list(lo), hi=list(hi), mde_table=f"mde_{ex['name']}",
                    loocv=leaves["loocv"], l1=l1, warned=warned, trace=trace, t_mde=t_mde,
                    profile=dict(prof.seconds), calls=dict(prof.calls),
                    total=time.perf_counter() - t0, **extra)

    # ---------------------------------------------------------------- pictures

    def leaf_boxes(con, table, lo, hi):
        """Each leaf's box, replaying its splits (first widest side, x >= mid goes right), all leaves at once."""
        rows = con.execute(f"SELECT label, depth, density FROM rp_leaves((SELECT h FROM {table}))").fetchall()
        label = np.array([int(r[0]) for r in rows], dtype=np.uint64)
        depth = np.array([r[1] for r in rows])
        low = np.tile(np.asarray(lo, float), (len(rows), 1))
        high = np.tile(np.asarray(hi, float), (len(rows), 1))
        idx = np.arange(len(rows))
        for j in range(int(depth.max(initial=0))):
            go = depth > j
            axis = np.argmax(high - low, axis=1)
            mid = (low[idx, axis] + high[idx, axis]) / 2
            bit = ((label >> (depth - 1 - j).clip(0).astype(np.uint64)) & np.uint64(1)).astype(bool)
            right, left = go & bit, go & ~bit
            low[idx[right], axis[right]] = mid[right]
            high[idx[left], axis[left]] = mid[left]
        return low, high, np.array([r[2] for r in rows])

    def conditional_sample(boxes, fixed_dims, values, size, rng):
        """quickSlice + sample: the histogram conditioned on x[fixed_dims] = values, then `size` points of the
        free coordinates. A leaf's slice is a box of the free coordinates with the same density."""
        low, high, dens = boxes
        keep = np.all((low[:, fixed_dims] <= values) & (values < high[:, fixed_dims]), axis=1)
        free = [i for i in range(low.shape[1]) if i not in fixed_dims]
        lo_f, hi_f = low[keep][:, free], high[keep][:, free]
        w = dens[keep] * np.prod(hi_f - lo_f, axis=1)
        pick = rng.choice(len(w), size=size, p=w / w.sum())
        return lo_f[pick] + rng.random((size, len(free))) * (hi_f[pick] - lo_f[pick])

    return (
        conditional_sample,
        depth_for_side,
        gaussians,
        leaf_boxes,
        line_mixture,
        mixture,
        normal,
        run,
        uniform,
    )


@app.cell
def _(duckdb, os):
    extension = os.environ.get("RP_EXTENSION", "build/release/extension/rp/rp.duckdb_extension")
    con = duckdb.connect(config={"allow_unsigned_extensions": "true"})
    con.execute(f"LOAD '{extension}'")
    N = int(os.environ.get("RP_EXAMPLES_N", 10_000_000))
    threads, memory = con.execute("SELECT current_setting('threads'), current_setting('memory_limit')").fetchone()
    return N, con, memory, threads


@app.cell
def _(N, memory, mo, threads):
    mo.md(f"""
    Every example runs at **n = {N:,}** training points (set `RP_EXAMPLES_N` to change it), on DuckDB with
    {threads} threads and a memory limit of {memory}. The published numbers come from the exported
    notebooks (`*.html` in the repository), which keep each cell's output.
    """)
    return


@app.function
def table(rows):
    """A markdown table from (label, theirs, ours) rows."""
    return "\n".join(["| | SparkDensityTree-examples | rp |", "|---|---|---|", *(f"| {a} | {b} | {c} |" for a, b, c in rows)])


@app.function
def n_leaves(k):
    """"1 leaf", "2 leaves", "38,287 leaves"."""
    return f"{k:,} leaf" if k == 1 else f"{k:,} leaves"


@app.function
def trace_md(r):
    return "```\n" + "\n".join(r["trace"]) + "\n```"


@app.cell
def _(mo):
    mo.md(r"""
    ## Introduction: 5D standard Gaussian, 10^7 points

    `SparkDensityTree-Introduction`: $N_5(0, I)$, 10^7 training and 5·10^6 validation points, side length
    $10^{-2}$, count limit 400, $k = 10$. The root box is the one printed in the notebook (the hull of its
    data), so the depth is the same.
    """)
    return


@app.cell
def _(N, con, normal, run):
    intro_box = (
        [-5.150874899299531, -5.367836061286813, -5.663218734581457, -5.617963617918806, -5.388064594637837],
        [5.25357234603966, 5.287370387533045, 5.19355698917908, 5.632296097692593, 5.503293357496391],
    )
    intro = run(con, dict(name="intro", dist=normal(5), seed=1230568, val_ratio=1 / 2, box=intro_box, depth=("side", 1e-2),
                          limit=lambda n: 400), N)
    return (intro,)


@app.cell
def _(N, intro, mo):
    assert intro["depth"] == 55, "finestResDepth"
    if N == 10_000_000:
        # five seeds gave 38289 .. 38328 finest leaves; theirs, 38229, is 0.2 % below
        assert abs(intro["finest"] - 38229) / 38229 < 0.005, "finest leaf count"
    mo.md(table([
        ("finestResDepth", 55, intro["depth"]),
        ("finest histogram (count limit 400)", "38,229 leaves", f"{n_leaves(intro['finest'])}"),
        ("MDE", "the finest, with the warning", f"{n_leaves(intro['mde'])}" + (", with the warning" if intro["warned"] else "")),
        ("L1 error of the MDE", "not printed", f"{intro['l1']['mde']:.4f}"),
        ("LOO-CV (rp_select), for comparison", "", f"{n_leaves(intro['loocv'])}, L1 {intro['l1']['loocv']:.4f}"),
        ("getMDE time", "32.7 s (Databricks, 4 cores)", f"{intro['t_mde']:.1f} s"),
    ]) + "\n\n" + trace_md(intro))
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## normal-mde: 1D standard normal, 10^7 points

    Root box $[-10, 10]$, side length $10^{-5}$, count limit 1000, $2 \cdot 10^6$ test points. The notebook's
    error is $\sum_{\text{leaves}} |\hat p - P(\text{leaf})|$ with $P$ from the normal CDF: the L1 distance
    between the histogram and the normal *discretised to the leaves*, a lower bound of the L1 error.
    """)
    return


@app.cell
def _(N, con, math, normal, run):
    def normal_cell_error(c):
        rows = c.execute("""
            SELECT count / (SELECT h.n FROM mde) AS p, label, depth FROM rp_leaves((SELECT h FROM mde))
        """).fetchall()
        cdf = lambda x: 0.5 * (1 + math.erf(x / math.sqrt(2)))
        def bounds(label, depth):
            lo, hi = -10.0, 10.0
            for bit in bin(int(label))[3:]:
                mid = (lo + hi) / 2
                lo, hi = (mid, hi) if bit == "1" else (lo, mid)
            return lo, hi
        return {"cell_error": sum(abs(p - (cdf(b[1]) - cdf(b[0]))) for p, label, depth in rows for b in [bounds(label, depth)])}

    nmde = run(con, dict(name="nmde", dist=normal(1), seed=1234, val_ratio=1 / 5, box=([-10.0], [10.0]), depth=("side", 1e-5),
                         limit=lambda n: 1000, extra=normal_cell_error), N)
    return (nmde,)


@app.cell
def _(N, mo, nmde):
    assert nmde["depth"] == 21, "finestResDepth"
    if N == 10_000_000:
        # five seeds gave 15307 .. 15335 finest leaves; theirs is 15318
        assert abs(nmde["finest"] - 15318) / 15318 < 0.005, "finest leaf count"
    mo.md(table([
        ("finestResDepth", 21, nmde["depth"]),
        ("finest histogram (count limit 1000)", "15,318 leaves", f"{n_leaves(nmde['finest'])}"),
        ("MDE", "335 leaves", f"{n_leaves(nmde['mde'])}"),
        ("sum over leaves of abs(p̂ − P)", "0.00464", f"{nmde['cell_error']:.5f}"),
        ("L1 error of the MDE", "not printed", f"{nmde['l1']['mde']:.4f}"),
        ("LOO-CV (rp_select), for comparison", "", f"{n_leaves(nmde['loocv'])}, L1 {nmde['l1']['loocv']:.4f}"),
    ]) + "\n\n" + trace_md(nmde))
    return


@app.cell
def _(json, leaf_boxes, con, math, mo, nmde, np, plt):
    _theirs = json.load(open(mo.notebook_dir() / "data" / "sparkdensitytree-examples" / "normal_mde_chart.json"))
    # their chart has each leaf's centre and probability; the leaves partition [-10, 10] left to right
    _edges = [-10.0]
    for _c, _ in _theirs:
        _edges.append(2 * _c - _edges[-1])
    _t_lo, _t_hi = np.array(_edges[:-1]), np.array(_edges[1:])
    _t_dens = np.array([_p for _, _p in _theirs]) / (_t_hi - _t_lo)
    _low, _high, _dens = leaf_boxes(con, nmde["mde_table"], [-10.0], [10.0])
    _order = np.argsort(_low[:, 0])
    _xs = np.linspace(-4, 4, 801)
    _fig, _axs = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for _ax, (_lo, _hi, _d, _title) in zip(_axs, [
        (_t_lo, _t_hi, _t_dens, f"SparkDensityTree-examples: MDE, {len(_theirs)} leaves"),
        (_low[_order, 0], _high[_order, 0], _dens[_order], f"rp: MDE, {len(_dens)} leaves"),
    ]):
        _ax.stairs(_d, np.append(_lo, _hi[-1]), fill=True, alpha=0.5, label="histogram")
        _ax.plot(_xs, np.exp(-_xs**2 / 2) / math.sqrt(2 * math.pi), "k", lw=0.8, label="N(0, 1)")
        _ax.set_xlim(-4, 4)
        _ax.set_title(_title)
    _axs[0].legend(loc="upper left")
    _fig.tight_layout()
    _fig
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## uniform-mde: uniform on $[0,1]^d$, 10^7 points

    Root box $[0,1]^d$, the depth where a cell's volume first drops to $1/n^2$, count limit 6500, $n/5$ test
    points. The notebook's error is $\sum_{\text{leaves}} |\hat f - 1|$, which is not weighted by volume (we print
    it as well as the L1 error). Its $d = 100$ and $d = 1000$ runs are left out here (8 and 80 GB of points).
    """)
    return


@app.cell
def _(N, con, run, uniform):
    def unweighted_error(c):
        return {"sum_abs": c.execute("SELECT sum(abs(density - 1)) FROM rp_leaves((SELECT h FROM mde))").fetchone()[0]}

    umde = {d: run(con, dict(name=f"umde{d}", dist=uniform(d), seed=1234, val_ratio=1 / 5, box=([0.0] * d, [1.0] * d),
                             depth=("volume", lambda n: 1 / n**2), limit=lambda n: 6500, exact_uniform=True,
                             extra=unweighted_error), N)
            for d in (1, 10)}
    return (umde,)


@app.cell
def _(mo, umde):
    theirs_umde = {1: ("2 leaves", "0.00113"), 10: ("2 leaves", "0.00061")}
    mo.md("\n\n".join(
        f"**d = {d}**\n\n" + table([
            ("depth", "", r["depth"]),
            ("finest histogram (count limit 6500)", "", f"{n_leaves(r['finest'])}"),
            ("MDE", theirs_umde[d][0], f"{n_leaves(r['mde'])}"),
            ("sum over leaves of abs(f̂ − 1)", theirs_umde[d][1], f"{r['sum_abs']:.5f}"),
            ("L1 error of the MDE (exact)", "", f"{r['l1']['mde']:.5f}"),
            ("LOO-CV (rp_select), for comparison", "", f"{n_leaves(r['loocv'])}, L1 {r['l1']['loocv']:.5f}"),
        ]) + "\n\n" + trace_md(r)
        for d, r in umde.items()))
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## The 1 TB runs, scaled to 10^7 points

    `Uniform2D-1TB`, `Uniform10D-1TB`, `2D-LineMixtures-1TB` and `10D-LineMixtures-1TB` use
    $4.375 \cdot 10^{10}$ (2D) or $8.75 \cdot 10^9$ (10D) training points, with $3/7$ as many validation points.
    Here the count limit is scaled with $n$, so the points per count limit, and with them the size of the
    finest tree, stay about the same. The root box is the hull of the data, as in the notebooks.

    The line mixtures are the notebooks' `crossed_mixture`: two lines of 10 Gaussians each, weighted by a
    Beta(0.25, 0.25) density along the line. In 2D the lines run from $(-5,-5)$ to $(5,5)$ and from $(-5,5)$
    to $(5,-5)$, with unit scale. In 10D they run from $(1,0,1,0,\dots)$ to $(0,1,0,1,\dots)$ and from $0$ to
    $\mathbf 1$, with scale 0.4. The uniform runs use depth 60 and count limit $10^5$. The mixtures use side
    lengths $10^{-5}$ (2D) and $10^{-1}$ (10D), with count limits $10^5$ and $2 \cdot 10^4$.

    **What the scaling keeps, and what it does not.** "1 TB" is the data size: $4.375 \cdot 10^{10}$ 2D points
    at 16 bytes, or $8.75 \cdot 10^9$ 10D points at 80 bytes, plus the validation points. Scaling the count
    limit with $n$ keeps the *size* of the finest tree. It does not keep its *accuracy*: their leaves hold up to
    $10^5$ points (relative error about 0.3 %), ours up to about 23 (about 20 %). So the finest trees compare,
    but the MDE choice and the L1 errors do not: their finest tree is already accurate and their MDE keeps
    most of it, while ours is noise at that resolution and the MDE coarsens it. In the uniform runs, their
    finest tree is exactly $2^{19}$ (or $2^{17}$) cells, because at 83,000 points per cell (standard
    deviation 290) no cell reaches the limit. At about 19 points per cell (standard deviation 4.4) a fifth
    of ours exceed 23 and split once more, which gives a few more leaves than $2^{19}$.
    """)
    return


@app.cell
def _(N, con, gaussians, line_mixture, mixture, run, uniform):
    cross_2d = mixture([line_mixture([-5, -5], [5, 5], 10, 0.25, 0.25, 1.0),
                        line_mixture([-5, 5], [5, -5], 10, 0.25, 0.25, 1.0)], [1, 1])
    cross_10d = mixture([line_mixture([1, 0] * 5, [0, 1] * 5, 10, 0.25, 0.25, 0.4),
                         line_mixture([0] * 10, [1] * 10, 10, 0.25, 0.25, 0.4)], [1, 1])
    gaussians_pdf_2d = gaussians(cross_2d)[1]
    n2, n10 = 43_750_000_000, 8_750_000_000
    scaled = lambda limit, n_theirs: (lambda n: max(1, round(limit * n / n_theirs)))
    big = {
        "Uniform2D-1TB": run(con, dict(name="u2", dist=uniform(2), seed=11, val_ratio=3 / 7, depth=60, limit=scaled(100_000, n2),
                                       exact_uniform=True), N),
        "Uniform10D-1TB": run(con, dict(name="u10", dist=uniform(10), seed=12, val_ratio=3 / 7, depth=60, limit=scaled(100_000, n10),
                                        exact_uniform=True), N),
        "2D-LineMixtures-1TB": run(con, dict(name="cross2d", dist=gaussians(cross_2d), seed=13, val_ratio=3 / 7, depth=("side", 1e-5),
                                             limit=scaled(100_000, n2)), N),
        "10D-LineMixtures-1TB": run(con, dict(name="cross10d", dist=gaussians(cross_10d), seed=14, val_ratio=3 / 7, depth=("side", 1e-1),
                                              limit=scaled(20_000, n10)), N),
    }
    return big, gaussians_pdf_2d


@app.cell
def _(big, mo):
    theirs_big = {
        "Uniform2D-1TB": (60, 524288, "16 .. 28 leaves (last step)", "2.2e-5"),
        "Uniform10D-1TB": (60, 131072, "1 .. 10 leaves (last step)", "3.5e-9"),
        "2D-LineMixtures-1TB": (44, 623746, "588,472 .. 588,488 leaves (last step)", "not printed"),
        "10D-LineMixtures-1TB": (60, 762271, "the finest, with the warning", "not printed"),
    }
    mo.md("\n\n".join(
        f"**{name}**\n\n" + table([
            ("training points", f"{4.375e10 if '2D' in name else 8.75e9:.4g}", f"{r['n']:.4g}"),
            ("count limit", "100,000" if name != "10D-LineMixtures-1TB" else "20,000", f"{r['limit']:,}"),
            ("depth", t[0], r["depth"]),
            ("finest histogram", f"{t[1]:,} leaves", f"{n_leaves(r['finest'])}"),
            ("MDE", t[2], f"{n_leaves(r['mde'])}" + (", with the warning" if r["warned"] else "")),
            ("L1 error of the MDE", t[3], f"{r['l1']['mde']:.3g}"),
            ("LOO-CV (rp_select), for comparison", "", f"{n_leaves(r['loocv'])}, L1 {r['l1']['loocv']:.3g}"),
        ]) + "\n\n" + trace_md(r)
        for name, r in big.items() for t in [theirs_big[name]]))
    return


@app.cell
def _(mo):
    mo.md(r"""
    ### Pictures: the 10D line mixture, sliced

    The notebook conditions its MDE on $x_1, x_3, x_6, \dots, x_{10}$ (`quickSlice`), samples 200 or 5000
    points of the remaining $x_2, x_4, x_5$ from it, and plots them pairwise. Here: its four pictures on the
    left, and the same slices of rp's MDE, sampled and plotted the same way, on the right. Its MDE has
    762,271 leaves from $8.75 \cdot 10^9$ points, ours far fewer from $10^7$, so ours is coarser.
    """)
    return


@app.cell
def _(big, con, conditional_sample, leaf_boxes, mo, np, plt):
    _r = big["10D-LineMixtures-1TB"]
    _boxes = leaf_boxes(con, _r["mde_table"], _r["lo"], _r["hi"])
    _fixed = [0, 2, 5, 6, 7, 8, 9]

    def _scatter_plot(xs, alpha):
        """Their scatterPlot: X2,X4 / X2,X5 / X4,X5 in a 2 x 2 grid, the lower left left empty."""
        fig, axs = plt.subplots(2, 2, figsize=(6.4, 4.8), dpi=100)
        axs[0, 0].scatter(xs[:, 0], xs[:, 1], alpha=alpha)
        axs[0, 0].set_title("X2,X4")
        axs[0, 1].scatter(xs[:, 0], xs[:, 2], alpha=alpha)
        axs[0, 1].set_title("X2,X5")
        axs[1, 1].scatter(xs[:, 1], xs[:, 2], alpha=alpha)
        axs[1, 1].set_xlabel("X4,X5")
        return fig

    _data = mo.notebook_dir() / "data" / "sparkdensitytree-examples"
    _rows = []
    for _file, _value, _size, _alpha, _seed in [
        ("cross10d_slice0_200.png", 0.0, 200, 1.0, 123463),
        ("cross10d_slice0_5000.png", 0.0, 5000, 0.02, 123463),
        ("cross10d_slice075_200.png", 0.75, 200, 1.0, 853632),
        ("cross10d_slice0825_5000.png", 0.825, 5000, 0.02, 853632),
    ]:
        _xs = conditional_sample(_boxes, _fixed, np.full(len(_fixed), _value), _size, np.random.default_rng(_seed))
        _rows.append(mo.md(f"**slice at {_value}, {_size} points**: SparkDensityTree-examples (left), rp (right)"))
        _rows.append(mo.hstack([mo.image(_data / _file, width=480), mo.as_html(_scatter_plot(_xs, _alpha))],
                               justify="start"))
        plt.close("all")
    mo.vstack(_rows)
    return


@app.cell
def _(big, con, gaussians_pdf_2d, mo, np, plt):
    _r = big["2D-LineMixtures-1TB"]
    _g = np.linspace(-9, 9, 361)
    _gx, _gy = np.meshgrid(_g, _g)
    _pts = np.column_stack([_gx.ravel(), _gy.ravel()])
    _truth = gaussians_pdf_2d(_pts).reshape(_gx.shape)
    con.execute("CREATE OR REPLACE TABLE grid AS SELECT [x, y] AS x FROM (SELECT unnest($1) AS x, unnest($2) AS y)",
                [_pts[:, 0].tolist(), _pts[:, 1].tolist()])
    _est = con.execute(f"SELECT rp_density((SELECT h FROM {_r['mde_table']}), x) AS f FROM grid ORDER BY rowid").fetchnumpy()["f"]
    _fig, _axs = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
    _vmax = _truth.max()
    for _ax, _z, _title in [(_axs[0], _truth, "true density (crossed_mixture)"),
                            (_axs[1], _est.reshape(_gx.shape), f"rp: MDE, {n_leaves(_r['mde'])}, n = {_r['n']:.0e}")]:
        _ax.imshow(_z, origin="lower", extent=(-9, 9, -9, 9), vmin=0, vmax=_vmax, cmap="viridis")
        _ax.set_title(_title)
    _fig.tight_layout()
    mo.vstack([mo.md("### Picture: the 2D line mixture\n\nThe notebook shows no picture of its estimate, so here is "
                     "rp's MDE next to the true density."), _fig])
    return


@app.cell
def _(big, intro, mo, nmde, umde):
    everything = {"Introduction (5D normal)": intro, "normal-mde (1D)": nmde,
                  **{f"uniform-mde d = {d}": r for d, r in umde.items()}, **big}
    mo.md("## Summary\n\n| example | n | finest | MDE | L1 MDE | LOO-CV | L1 LOO-CV | MDE time | total |\n"
          "|---|---|---|---|---|---|---|---|---|\n" + "\n".join(
              f"| {name} | {r['n']:.0e} | {r['finest']:,} | {r['mde']:,} | {r['l1']['mde']:.4f} | {r['loocv']:,} | "
              f"{r['l1']['loocv']:.4f} | {r['t_mde']:.1f} s | {r['total']:.0f} s |" for name, r in everything.items()))
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Full-size runs

    Four of the examples also ran at their full size, with `notebooks/sparkdensitytree_fullsize.py`
    (`make examples_fullsize`, about 1 h 15 min on 18 threads). They take too long for `make examples`, so
    this section shows their recorded results, read from
    `notebooks/data/sparkdensitytree-examples/fullsize_results.json`.

    The points are generated in SQL and stream into `rp_histogram` without being stored; for the depths of the
    1 TB runs (20 and 23) it counts in a dense array of $2^D$ counters, and at uniform-mde's depth 54 in flat
    hash tables, one per thread, merged in parallel at the end. The validation points are counted the same way.
    Each
    coordinate is the hash of one integer, $\text{seed} \cdot 2^{48} + i \cdot 2^{10} + j$, so every pass
    (training, validation) sees the same points. DuckDB's three-argument `hash(i, j, seed)` was tried first
    and rejected: it combines its arguments so weakly that point $i$ of the training and of the validation
    set correlate at 0.59, and the MDE then favours fine histograms. The single-integer hash gives
    correlations below $2 \cdot 10^{-4}$, and a chi-square test of the marginals passes.

    **uniform-mde** at $10^8$ points uses the notebook's settings: the root box $[0,1]^d$, depth 54 (a cell
    volume of $1/n^2$), count limit 6500 and $2 \cdot 10^7$ test points. The runs for $d = 100$ and $1000$ are
    identical. Coordinate $j$ of point $i$ is the same number in every run, and with depth 54 each of the
    first 54 axes is split once, whatever $d$ is, so the two runs label every point alike. Below 34 leaves,
    their MDE path also matches $d = 10$'s, since a tree of 34 leaves or fewer splits only the first 5 axes,
    once each, in all three.

    **Uniform10D-1TB** uses all $8.75 \cdot 10^9$ training and $3.75 \cdot 10^9$ validation points, with
    count limit $10^5$. Two settings differ from the notebook. The depth is 20, not 60: their finest tree
    has depth 17 ($2^{17}$ cells of $66{,}757 \pm 258$ points, below the limit), so any depth from 17 on gives
    the same tree, and depth 60 would make rp keep about $10^{10}$ cells. The root box is $[0,1]^{10}$, not the
    hull of the data, which at this $n$ differs from it by about $10^{-10}$ per side.

    **Uniform2D-1TB** uses all $4.375 \cdot 10^{10}$ training and $1.875 \cdot 10^{10}$ validation points, the
    same way: depth 20 (their finest tree is $2^{19}$ cells of about 83,000 points) and the root box $[0,1]^2$.
    Its MDE visits the same candidate sizes as the notebook's `getMDE` at every step of the zoom, as the table
    after the results shows; the notebook does not print which size its last step chose.

    **2D-LineMixtures-1TB** uses all $4.375 \cdot 10^{10}$ training and $1.875 \cdot 10^{10}$ validation points
    of the crossed mixture, and the notebook's root box (the hull of its data); one of our points falls outside
    it and is skipped. The points are generated in SQL: a hashed uniform picks one of the 20 components from the
    cumulative weights, and two more give a Box-Muller normal draw. Their moments and a test of independence
    between the training and validation points match the mixture. The depth is 23, not 44. The densest
    depth-23 cell expects about 51,000 points, below the count limit of $10^5$, so the finest tree is the same
    as at depth 44; at depth 22 the densest cell would expect about 103,000 and be split differently. Depth 23
    keeps about $5 \cdot 10^6$ cells. Its L1 error is a Monte Carlo estimate on $2 \cdot 10^5$ fresh points,
    $2\,E_f[(1 - \hat f(X) / f(X))_+]$, as in the scaled-down example. The finest trees differ by 18 leaves
    (different random draws), so the zoom's early steps differ by as much, and its last step covers the same
    candidate sizes as the notebook's.

    The notebooks' error for uniform-mde is $\sum_{\text{leaves}} |\hat f - 1|$, not weighted by volume;
    it is printed next to the L1 error.
    """)
    return


@app.cell
def _(json, mo):
    _res = json.load(open(mo.notebook_dir() / "data" / "sparkdensitytree-examples" / "fullsize_results.json"))
    _theirs = {
        "uniform-mde d=1 n=1e+08": ("", "6 leaves, error 0.00128"),
        "uniform-mde d=10 n=1e+08": ("", "1 leaf, error 0"),
        "uniform-mde d=100 n=1e+08": ("", "1 leaf, error 0"),
        "uniform-mde d=1000 n=1e+08": ("", "1 leaf, error 0"),
        "Uniform10D-1TB": ("131,072", "1 .. 10 leaves (last step), L1 3.5e-9"),
        "Uniform2D-1TB": ("524,288", "16 .. 28 leaves (last step), L1 2.2e-5"),
        "2D-LineMixtures-1TB": ("623,746", "588,472 .. 588,488 leaves (last step)"),
    }
    _rows = []
    for _name, _r in _res.items():
        _rows.append(
            f"| {_name} | {_r['n_train']:.3g} + {_r['n_val']:.3g} | {_r['depth']} | {_theirs[_name][0]} | {_r['finest']['leaves']:,} | "
            f"{_theirs[_name][1]} | {n_leaves(_r['mde']['leaves'])}, L1 {_r['mde']['l1']:.2g}"
            + (f", error {_r['mde']['sum_abs']:.2g}" if _r["mde"]["sum_abs"] is not None else "") + " | "
            f"{n_leaves(_r['loocv']['leaves'])}, L1 {_r['loocv']['l1']:.2g} | {_r['total'] / 60:.1f} min | {_r.get('peak_rss_gb', '')} GB |")
    mo.md("| run | points (training + validation) | depth | finest, theirs | finest, rp | MDE, theirs | MDE, rp | LOO-CV, rp | time | peak memory |\n"
          "|---|---|---|---|---|---|---|---|---|---|\n" + "\n".join(_rows) +
          f"\n\nrp's times on one machine ({next(iter(_res.values()))['machine']}, "
          f"{next(iter(_res.values()))['threads']} threads). For comparison, `getMDE` alone took 161 s "
          "(Uniform10D-1TB), 965 s (Uniform2D-1TB) and 2,070 s (2D-LineMixtures-1TB) on the notebooks' Databricks cluster, after the data had "
          "been labelled."
          + ("" if all(_r.get("keep_cells", True) for _r in _res.values()) else
             " These runs built the training histograms without cells (`--no-cells`, `keep_cells := false`), which "
             "gives the same trees with less memory; the README's table has the times and memory of the runs with "
             "cells. Without cells the 1 TB runs skip the check of the path against rp's tree at twice the count "
             "limit; the merge order used here was checked against `rp_coarsening_path` step by step instead "
             "(NOTES.md, Section 15)."))
    return


@app.cell
def _(json, mo):
    # the zoom of the notebooks' getMDE, as their exports print it ("Backtracking from histogram of size A ...
    # progress: A -> ... -> B"), next to rp's
    _theirs_steps = {
        "Uniform2D-1TB": [(524288, 2), (58256, 6476), (19421, 2165), (5041, 568), (1207, 71), (213, 27), (58, 4),
                          (28, 16)],
        "2D-LineMixtures-1TB": [(623746, 1), (623746, 485136), (592944, 562142), (589522, 582678),
                                (588762, 587242), (588594, 588258), (588520, 588448), (588488, 588472)],
    }
    _ours = json.load(open(mo.notebook_dir() / "data" / "sparkdensitytree-examples" / "fullsize_results.json"))
    _tables = []
    for _name, _steps in _theirs_steps.items():
        _rows = []
        for _i, ((_a, _b), _t) in enumerate(zip(_steps, _ours[_name]["trace"])):
            _hi, _lo, _best = (int(v.replace(",", "")) for v in
                               (_t.split(" .. ")[0], _t.split(" .. ")[1].split(" ")[0], _t.split("best ")[1].split(" ")[0]))
            _rows.append(f"| {_i + 1} | {_a:,} to {_b:,} | {_hi:,} to {_lo:,} | {_best:,} |")
        _tables.append(f"**{_name}: the MDE zoom, step by step** (candidate sizes in leaves)\n\n"
                       "| step | SparkDensityTree-examples | rp | rp's best |\n|---|---|---|---|\n" + "\n".join(_rows))
    mo.md("\n\n".join(_tables))
    return


@app.cell
def _(big, intro, mo, nmde, np, plt, threads, umde):
    _runs = {"intro 5D": intro, "normal-mde 1D": nmde, **{f"uniform-mde {d}D": r for d, r in umde.items()},
             "1 TB uniform 2D": big["Uniform2D-1TB"], "1 TB uniform 10D": big["Uniform10D-1TB"],
             "1 TB cross 2D": big["2D-LineMixtures-1TB"], "1 TB cross 10D": big["10D-LineMixtures-1TB"]}
    assert len(_runs) == 8
    _stages = list(dict.fromkeys(st for r in _runs.values() for st in r["profile"]))
    _head = "| stage | " + " | ".join(_runs) + " |\n|---|" + "---|" * len(_runs) + "\n"
    _body = "\n".join(
        f"| {st} | " + " | ".join(f"{r['profile'].get(st, 0):.2f}" + (f" ({r['calls'][st]}×)" if r["calls"].get(st, 1) > 1 else "")
                                  for r in _runs.values()) + " |" for st in _stages)
    _total = "| **total (s)** | " + " | ".join(f"**{r['total']:.1f}**" for r in _runs.values()) + " |"
    _size = "| finest leaves | " + " | ".join(f"{r['finest']:,}" for r in _runs.values()) + " |"
    _fig, _ax = plt.subplots(figsize=(11, 4.5))
    _left = np.zeros(len(_runs))
    _cmap = plt.get_cmap("tab20")
    for _i, _st in enumerate(_stages):
        _v = np.array([r["profile"].get(_st, 0) for r in _runs.values()])
        _ax.barh(list(_runs), _v, left=_left, color=_cmap(_i % 20), label=_st)
        _left += _v
    _ax.invert_yaxis()
    _ax.set_xlabel("seconds")
    _ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(1.01, 0.5))
    _fig.tight_layout()
    mo.vstack([mo.md(f"""
    ## Performance profile

    Wall time per stage, in seconds, on {threads} threads (stages that repeat, such as an MDE round, are
    summed; the count is in brackets). rp's own work is `rp_histogram`, `rp_cell`, `rp_select`,
    `rp_density` and `rp_from_blob`; the rest is the MDE done in this notebook, SQL in DuckDB and Python.

    {_head}{_body}
    {_size}
    {_total}
    """), _fig])
    return


if __name__ == "__main__":
    app.run()
