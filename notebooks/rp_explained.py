# /// script
# requires-python = ">=3.15"
# dependencies = ["marimo", "duckdb==2.0.1", "numpy", "matplotlib", "scipy"]
# ///
"""rp, explained: every formula of the regular paving histogram, recomputed in Python and checked against the
extension (an assertion per formula, so `make notebook` fails if they disagree).

Run: RP_EXTENSION=build/release/extension/rp/rp.duckdb_extension uvx marimo edit --sandbox notebooks/rp_explained.py
"""

import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import math
    import os
    from collections import Counter

    import duckdb
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.patches import Rectangle

    return Counter, Rectangle, duckdb, math, mo, np, os, plt


@app.cell
def _(mo):
    mo.md(r"""
    # Regular paving histograms, explained

    Sections 1 to 11 each state a formula from Sainudiin, Tucker & Wiklund,
    [*Scalable Multivariate Histograms*](https://arxiv.org/abs/2012.14847); section 12 is rp's own L1 distance
    between two histograms, and section 13 uses it on datasets with one correlation matrix. Each computes its formula here in plain Python and **asserts** that the `rp`
    extension gives the same answer. The docs page
    [rp explained](https://oluies.github.io/duckdb-rp/explained/) annotates the same formulas.
    """)
    return


@app.cell
def _(mo):
    n_slider = mo.ui.slider(200, 3000, value=1200, step=100, label="n points")
    depth_slider = mo.ui.slider(4, 24, value=14, label="D (max depth)")
    seb_slider = mo.ui.slider(1, 100, value=15, label="SEB threshold (count)")
    spc_slider = mo.ui.number(value=0.002, start=0.0, stop=0.5, step=0.001, label="SPC threshold")
    mo.hstack([n_slider, depth_slider, seb_slider, spc_slider])
    return depth_slider, n_slider, seb_slider, spc_slider


@app.cell
def _(depth_slider, duckdb, n_slider, os):
    extension = os.environ.get("RP_EXTENSION", "build/release/extension/rp/rp.duckdb_extension")
    con = duckdb.connect(config={"allow_unsigned_extensions": "true"})
    con.execute(f"LOAD '{extension}'")
    N, D = n_slider.value, depth_slider.value
    LO, HI = [0.0, 0.0], [2.0, 1.0]  # a non-square box, so the first-widest rule matters
    con.execute(f"""
        CREATE OR REPLACE TABLE pts AS
        SELECT i, [0.6 + 0.8 * (i % 2) + 0.15 * sqrt(-2 * ln(((hash(i, 0) % 1000003) + 0.5) / 1000003.0))
                                             * cos(2 * pi() * ((hash(i, 1) % 1000003) + 0.5) / 1000003.0),
                   0.5 + 0.15 * sqrt(-2 * ln(((hash(i, 2) % 1000003) + 0.5) / 1000003.0))
                                * cos(2 * pi() * ((hash(i, 3) % 1000003) + 0.5) / 1000003.0)] AS x
        FROM range({N}) r(i)""")
    points = [tuple(x) for (x,) in con.execute("SELECT x FROM pts ORDER BY i").fetchall()]
    return D, HI, LO, N, con, points


@app.cell
def _(mo):
    mo.md(r"""
    ## 1–2. Labels and the split rule

    Root $=1$, left $2v$, right $2v+1$. A box is split at the midpoint of its **first widest** side,
    $\iota = \min \operatorname{argmax}_i \operatorname{wid}(\boldsymbol{x}_i)$, and a point goes right iff
    $x_\iota \ge (\underline{x}_\iota + \overline{x}_\iota)/2$.
    """)
    return


@app.function
def split_order(lo, hi, depth):
    """The axis split at each depth: the first widest side, widths halved as they are split."""
    widths, order = [h - l for l, h in zip(lo, hi, strict=True)], []
    for _ in range(depth):
        axis = max(range(len(widths)), key=lambda i: (widths[i], -i))
        order.append(axis)
        widths[axis] /= 2
    return order


@app.function
def cell_of(x, lo, hi, depth):
    """The depth-`depth` label of point x, or None outside the closed box."""
    if not all(l <= c <= h for c, l, h in zip(x, lo, hi, strict=True)):
        return None
    low, high, label = list(lo), list(hi), 1
    for axis in split_order(lo, hi, depth):
        mid = (low[axis] + high[axis]) / 2.0
        right = x[axis] >= mid
        low[axis], high[axis] = (mid, high[axis]) if right else (low[axis], mid)
        label = 2 * label + right
    return label


@app.cell
def _(D, HI, LO, con, mo, points):
    ours_labels = [cell_of(p, LO, HI, D) for p in points]
    rp_labels = [
        None if v is None else int(v)
        for (v,) in con.execute(f"SELECT rp_cell(x, {LO}, {HI}, {D}) FROM pts ORDER BY i").fetchall()
    ]
    assert ours_labels == rp_labels, "rp_cell disagrees with the split rule"
    assert cell_of((1.0, 0.5), [0, 0], [2, 1], 3) == 13  # right, left, right
    mo.md(f"`rp_cell` agrees on all {len(points)} points. Split order: `{split_order(LO, HI, D)[:8]}` ...")
    return (ours_labels,)


@app.cell
def _(mo):
    mo.md(r"""
    ## 3–5. Volume, density, and the threshold tree

    $\operatorname{vol}(v) = \operatorname{vol}(\boldsymbol{x}_\rho)\, 2^{-\operatorname{depth}(v)}$ and
    $f_n = \#\boldsymbol{x}_v / (n \operatorname{vol}(v))$ on leaf $v$.
    A non-empty cell above depth $D$ is split while **SEB** $\#\boldsymbol{x}_v > \overline\psi$, or
    **SPC** $\#\boldsymbol{x}_v > n/2 \;\lor\; (1 - \#\boldsymbol{x}_v/n)\, 2^{-\operatorname{depth}(v)} > \overline\psi$.
    The tree is built top-down from the depth-$D$ counts alone: one pass over the data.
    """)
    return


@app.function
def build_leaves(cells, depth, n, should_split):
    """Top-down tree from {depth-D label: count}: returns [(label, count)] left to right."""

    def build(node, k, members):
        count = sum(c for _, c in members)
        if k == depth or not should_split(count, n, k):
            return [(node, count)]
        shift = depth - k - 1
        left = [(lab, c) for lab, c in members if not (lab >> shift) & 1]
        right = [(lab, c) for lab, c in members if (lab >> shift) & 1]
        return [*(build(2 * node, k + 1, left) if left else []), *(build(2 * node + 1, k + 1, right) if right else [])]

    return build(1, 0, sorted(cells.items())) if cells else []


@app.function
def seb(threshold):
    return lambda count, n, k: count > threshold


@app.function
def spc(threshold):
    return lambda count, n, k: count > n - count or (1 - count / n) * 2.0**-k > threshold


@app.cell
def _(
    Counter,
    D,
    HI,
    LO,
    N,
    con,
    math,
    mo,
    ours_labels,
    seb_slider,
    spc_slider,
):
    cells = Counter(lab for lab in ours_labels if lab is not None)
    n_in = sum(cells.values())
    root_volume = math.prod(h - l for l, h in zip(LO, HI, strict=True))

    def rp_leaves(priority, threshold):
        con.execute(f"""CREATE OR REPLACE TABLE h_{priority} AS
            SELECT rp_histogram(x, {LO}, {HI}, {D}, priority := '{priority}', threshold := {threshold}) AS h FROM pts""")
        return con.execute(f"SELECT label, depth, count, volume, density FROM rp_leaves((SELECT h FROM h_{priority}))").fetchall()

    def check_tree(name, rule, thr):
        ours = build_leaves(cells, D, n_in, rule(thr))
        theirs = rp_leaves(name, thr)
        assert [(lab, c) for lab, c in ours] == [(int(lab), c) for lab, _, c, _, _ in theirs], f"{name} leaves differ"
        for lab, depth, count, volume, density in theirs:
            assert depth == int(lab).bit_length() - 1
            assert math.isclose(volume, root_volume * 2.0**-depth, rel_tol=1e-15)
            assert math.isclose(density, count / n_in / volume, rel_tol=1e-14)
        assert math.isclose(sum(d * v for _, _, _, v, d in theirs), 1.0, rel_tol=1e-12)
        return len(theirs)

    checks = {"seb": check_tree("seb", seb, seb_slider.value), "spc": check_tree("spc", spc, spc_slider.value)}
    mo.md(
        f"{n_in} of {N} points in the box. SEB tree: **{checks['seb']}** leaves, SPC tree: **{checks['spc']}** leaves; "
        "labels, counts, volumes and densities agree with `rp_histogram`, and densities integrate to 1."
    )
    return checks, n_in, root_volume


@app.cell
def _(D, HI, LO, Rectangle, checks, con, plt, points):
    def rect(label):
        low, high = list(LO), list(HI)
        depth = label.bit_length() - 1
        for k, axis in enumerate(split_order(LO, HI, depth)):
            mid = (low[axis] + high[axis]) / 2.0
            low[axis], high[axis] = (mid, high[axis]) if (label >> (depth - k - 1)) & 1 else (low[axis], mid)
        return low, high

    def draw(ax, name):
        leaves = con.execute(f"SELECT label, density FROM rp_leaves((SELECT h FROM h_{name}))").fetchall()
        top = max(d for _, d in leaves)
        for label, density in leaves:
            (x0, y0), (x1, y1) = rect(int(label))
            ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor=plt.cm.viridis(density / top), edgecolor="white", lw=0.3))
        ax.scatter(*zip(*points, strict=True), s=0.5, c="black", alpha=0.3)
        # checks (from the cell that rebuilds h_seb and h_spc) makes this cell rerun when the thresholds change
        ax.set(xlim=(LO[0], HI[0]), ylim=(LO[1], HI[1]), aspect="equal", title=f"{name.upper()}: {checks[name]} leaves, depth ≤ {D}")

    _fig, _axes = plt.subplots(1, 2, figsize=(11, 3.4))
    draw(_axes[0], "seb")
    draw(_axes[1], "spc")
    _fig
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 7–9. Coarsening, log-likelihood, LOO-CV

    Merge the **cherry** (a parent whose current leaves are only its children) of least priority, ties to the
    leftmost cherry, until the root. Along the way
    $\log L = \sum_v \#\boldsymbol{x}_v \log \frac{\#\boldsymbol{x}_v}{n \operatorname{vol}(v)}$, penalty $m/\tau$
    ($m$ = non-empty leaves), and
    $\widehat J = \sum_v \frac{(\#\boldsymbol{x}_v/n)^2}{\operatorname{vol}(v)} - \frac{2 \#\boldsymbol{x}_v (\#\boldsymbol{x}_v - 1)}{\operatorname{vol}(v)\, n (n-1)}$.
    This is a deliberately naive implementation, rescanning all leaves at every step.
    """)
    return


@app.function
def coarsening_path(leaves, n, depth, root_volume, priority):
    """[(n_leaves, loglik, loocv)] from the leaves to the root, naively."""
    import math

    def scores(current):
        vol = lambda lab: root_volume * 2.0 ** -(lab.bit_length() - 1)  # noqa: E731
        loglik = sum(c * math.log(c / (n * vol(lab))) for lab, c in current.items())
        loocv = sum((c / n) ** 2 / vol(lab) - 2 * c * (c - 1) / (vol(lab) * n * (n - 1)) for lab, c in current.items())
        return len(current), loglik, loocv

    def is_cherry(p, current):
        below = [lab for lab in current if lab > p and lab >> (lab.bit_length() - p.bit_length()) == p]
        return bool(below) and all(lab in (2 * p, 2 * p + 1) for lab in below)

    current, path = dict(leaves), []
    path.append(scores(current))
    while len(current) > 1 or 1 not in current:
        cherries = {lab >> 1 for lab in current if lab > 1 and is_cherry(lab >> 1, current)}
        count = lambda p: current.get(2 * p, 0) + current.get(2 * p + 1, 0)  # noqa: E731
        prio = lambda p: count(p) if priority == "seb" else (1 - count(p) / n) * 2.0 ** -(p.bit_length() - 1)  # noqa: E731
        leftmost = lambda q: q << (depth - (q.bit_length() - 1))  # noqa: E731 - its leftmost depth-D cell
        p = min(cherries, key=lambda q: (prio(q), leftmost(q), q))
        merged = count(p)
        current.pop(2 * p, None), current.pop(2 * p + 1, None)
        current[p] = merged
        path.append(scores(current))
    return path


@app.cell
def _(D, con, math, mo, n_in, root_volume):
    def rp_path(name):
        return con.execute(
            f"SELECT n_leaves, loglik, loocv_score FROM rp_coarsening_path((SELECT h FROM h_{name})) ORDER BY step"
        ).fetchall()

    def check_path(pname):
        start = {int(lab): c for lab, c in con.execute(f"SELECT label, count FROM rp_leaves((SELECT h FROM h_{pname}))").fetchall()}
        ours_path, theirs_path = coarsening_path(start, n_in, D, root_volume, pname), rp_path(pname)
        assert len(ours_path) == len(theirs_path), f"{pname}: path lengths differ"
        for (m1, l1, j1), (m2, l2, j2) in zip(ours_path, theirs_path, strict=True):
            assert m1 == m2 and math.isclose(l1, l2, rel_tol=1e-9, abs_tol=1e-9) and math.isclose(j1, j2, rel_tol=1e-9, abs_tol=1e-12)
        return theirs_path

    paths = {"seb": check_path("seb"), "spc": check_path("spc")}
    mo.md(f"Coarsening paths agree step by step: SEB {len(paths['seb'])} steps, SPC {len(paths['spc'])} steps.")
    return (paths,)


@app.cell
def _(mo):
    tau_slider = mo.ui.slider(0.01, 2.0, value=0.25, step=0.01, label="τ")
    tau_slider
    return (tau_slider,)


@app.cell
def _(con, mo, paths, plt, tau_slider):
    path = paths["seb"]
    tau = tau_slider.value
    best_loo = min(range(len(path)), key=lambda k: (path[k][2], k))
    best_pl = max(range(len(path)), key=lambda k: (path[k][1] - path[k][0] / tau, -k))
    sel_loo = con.execute("SELECT len((rp_select(h)).leaves) FROM h_seb").fetchone()[0]
    sel_pl = con.execute(f"SELECT len((rp_select(h, method := 'penalised', tau := {tau})).leaves) FROM h_seb").fetchone()[0]
    assert sel_loo == path[best_loo][0] and sel_pl == path[best_pl][0], "rp_select picked another state"

    fig2, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3))
    m = [s[0] for s in path]
    a1.plot(m, [s[2] for s in path], lw=1)
    a1.axvline(path[best_loo][0], color="red", lw=0.8)
    a1.set(xlabel="leaves", ylabel="LOO-CV score", title="least LOO-CV")
    a2.plot(m, [s[1] - s[0] / tau for s in path], lw=1)
    a2.axvline(path[best_pl][0], color="red", lw=0.8)
    a2.set(xlabel="leaves", ylabel="log L − m/τ", title=f"penalised likelihood, τ = {tau}")
    mo.vstack([mo.md(f"`rp_select` agrees: LOO-CV picks **{sel_loo}** leaves, penalised likelihood **{sel_pl}**."), fig2])
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 11. Merging is exact

    Histograms of disjoint parts merge by adding depth-$D$ counts label by label; the merged histogram is the
    histogram of the union, byte for byte.
    """)
    return


@app.cell
def _(D, HI, LO, con, mo, seb_slider):
    whole = con.execute(f"SELECT rp_to_blob(rp_histogram(x, {LO}, {HI}, {D}, threshold := {seb_slider.value})) FROM pts").fetchone()[0]
    parts = [
        r[0]
        for r in con.execute(f"""SELECT rp_to_blob(rp_histogram(x, {LO}, {HI}, {D}, threshold := {seb_slider.value}))
                                 FROM pts GROUP BY i % 3 ORDER BY i % 3""").fetchall()
    ]
    merged = con.execute("SELECT rp_merge_states(rp_merge_states($1, $2), $3)", parts).fetchone()[0]
    assert merged == whole, "merged histogram differs from the histogram of the union"
    mo.md(f"Three parts merged with `rp_merge_states` equal the whole: {len(whole)} bytes, identical.")
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 12. The L1 distance between two histograms

    $L_1(a, b) = \int |f_a - f_b|$ over the root box, between 0 and 2; half of it is the largest difference in
    probability the two give to any one set. `rp_l1_distance` computes it by one merge of the two leaf lists
    (NOTES.md, Section 16). Here it is recomputed by a recursion over the tree that shares nothing with that merge:
    a node inside a leaf of each histogram, or of one with no leaf of the other below it, has constant densities
    and adds $|f_a - f_b| \operatorname{vol}$; any other node splits into its children. With `at := 'coarser'` the
    pieces are the leaves of either histogram that lie in no leaf of the other, and each adds $|P_a - P_b|$.
    """)
    return


@app.function
def l1_model(leaves_a, n_a, leaves_b, n_b, root_volume, at):
    """L1 between two leaf lists [(label, count)] of one box, by recursion over the tree (finer) or over the outer
    leaves (coarser)."""
    a, b = dict(leaves_a), dict(leaves_b)
    depth = lambda lab: lab.bit_length() - 1  # noqa: E731
    vol = lambda lab: root_volume * 2.0 ** -depth(lab)  # noqa: E731
    inside = lambda lab, node: depth(lab) >= depth(node) and lab >> (depth(lab) - depth(node)) == node  # noqa: E731

    def covering(leaves, node):  # the leaf at or above node, or None
        while node >= 1 and node not in leaves:
            node >>= 1
        return node if node >= 1 else None

    def density(leaves, n, node):
        leaf = covering(leaves, node)
        return leaves[leaf] / n / vol(leaf) if leaf else 0.0

    def splits(leaves, node):  # node is not inside a leaf, but has a leaf strictly below
        return covering(leaves, node) is None and any(inside(lab, node) and lab != node for lab in leaves)

    def integral(node):
        if splits(a, node) or splits(b, node):
            return integral(2 * node) + integral(2 * node + 1)
        return abs(density(a, n_a, node) - density(b, n_b, node)) * vol(node)

    if at == "finer":
        return integral(1)
    outer = [lab for lab in a if covering(b, lab) in (None, lab)] + [lab for lab in b if covering(a, lab) is None]
    mass = lambda leaves, n, o: sum(c / n for lab, c in leaves.items() if inside(lab, o))  # noqa: E731
    return sum(abs(mass(a, n_a, o) - mass(b, n_b, o)) for o in outer)


@app.cell
def _(D, HI, LO, checks, con, math, mo, n_in, root_volume):
    _ = checks  # rerun when the SEB and SPC trees are rebuilt
    con.execute(f"""CREATE OR REPLACE TABLE h_halves AS
        SELECT 0 AS half, rp_histogram(x, {LO}, {HI}, {D}, threshold := 3) AS h FROM pts WHERE i % 2 = 0
        UNION ALL
        SELECT 1, rp_histogram(x, {LO}, {HI}, {D - 2}, threshold := 7) FROM pts WHERE i % 2 = 1""")

    def _leaves(sql):
        return [(int(lab), c) for lab, c in con.execute(f"SELECT label, count FROM rp_leaves(({sql}))").fetchall()]

    _pairs = {
        "SEB and SPC trees of the same points": ("SELECT h FROM h_seb", "SELECT h FROM h_spc"),
        f"the two halves of the points, at D = {D} and {D - 2}": (
            "SELECT h FROM h_halves WHERE half = 0", "SELECT h FROM h_halves WHERE half = 1"),
    }
    _rows = []
    for _name, (_qa, _qb) in _pairs.items():
        _la, _lb = _leaves(_qa), _leaves(_qb)
        _na, _nb = sum(c for _, c in _la), sum(c for _, c in _lb)
        for _at in ("finer", "coarser"):
            _theirs = con.execute(f"SELECT rp_l1_distance(({_qa}), ({_qb}), at := '{_at}')").fetchone()[0]
            _ours = l1_model(_la, _na, _lb, _nb, root_volume, _at)
            assert math.isclose(_theirs, _ours, rel_tol=1e-12, abs_tol=1e-15), f"{_name}, {_at}: {_theirs} vs {_ours}"
            _parts = con.execute(f"SELECT sum(contribution) FROM rp_l1_parts(({_qa}), ({_qb}), at := '{_at}')").fetchone()[0]
            assert math.isclose(_parts, _theirs, rel_tol=1e-12, abs_tol=1e-15), f"{_name}, {_at}: the parts add to {_parts}"
            _rows.append(f"| {_name} | {_at} | {_theirs:.6f} |")
    assert n_in == sum(c for _, c in _leaves("SELECT h FROM h_seb"))
    mo.md("| histograms | at | `rp_l1_distance` |\n|---|---|---|\n" + "\n".join(_rows) +
          "\n\nEach equals the recursion, and `rp_l1_parts`' contributions add up to it.")
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 13. Same correlations, different densities

    **The point:** five datasets can have exactly the same correlations and still be completely different
    problems. Correlation sees no difference between them; rp, which estimates the whole density, does.

    **The data** is the article's
    ([*Identical correlation matrices hid a 32.6-point MLP accuracy
    gap*](https://towardsdatascience.com/identical-correlation-matrices-hid-a-326-point-mlp-accuracy-gap/),
    Emmimal P Alexander), generated by its own code
    ([Emmimal/correlation-blind](https://github.com/Emmimal/correlation-blind), MIT, copied unchanged to
    `notebooks/correlation_blind_data.py`). Five labelled datasets of two columns, Gaussian, heavy-tailed,
    clusters, rings and XOR-like, are built so that every one has the correlations $r(x_1, x_2) = 0.2$ and
    $r(x_1, y) = r(x_2, y) = 0.3$, with the class $y = \pm 1$. The article trains one MLP on each and gets anything
    from 66% (Gaussian) to 99% (XOR-like): the correlations do not tell the datasets apart, the MLP does.

    **What rp computes** (the columns marked *rp* in the table below): one histogram per class, from the training
    rows, and then

    - the $L_1$ distance between the two class densities (section 12): 0 when the classes have the same density,
      2 when they never overlap. This is the difference the correlations cannot see.
    - the accuracy ceiling it implies: with equal classes no classifier can beat
      $\tfrac{1}{2} + \tfrac{1}{4} L_1$ (from samples the estimate reads a little high).
    - an rp classifier: predict the class whose density is higher at $x$, scored on 20,000 test rows.

    The last column is the article's MLP accuracy, copied from its results, for comparison; nothing here trains a
    network.
    """)
    return


@app.cell
def _(con, math, mo, np, plt):
    import correlation_blind_data as cb

    _mlp = {"Gaussian": 0.663262, "XOR-like": 0.989586, "Rings": 0.95283, "Clusters": 0.884654,  # the article's
            "Heavy-tailed": 0.720114}  # results/tables/summary_by_dataset.csv: means over 5 data and 5 init seeds
    _fig, _axes = plt.subplots(1, 5, figsize=(15, 3), sharex=True, sharey=True)
    _rows, _ours = [], {}
    for _ax, (_name, _fn) in zip(_axes, cb.MAIN.items(), strict=True):
        _xtr, _ytr, _xte, _yte = cb.generate(_fn, 4000, 20000, 0)
        assert np.abs(cb.corr3(_xtr, _ytr) - cb.TARGET_CORR).max() < 1e-12, _name
        _all = np.vstack([_xtr, _xte])
        _lo, _hi, _unit = con.execute("SELECT b.lo, b.hi, b.unit_depth FROM (SELECT rp_root_box($1::DOUBLE[], "
                                      "$2::DOUBLE[]) AS b)", [_all.min(0).tolist(), _all.max(0).tolist()]).fetchone()
        _d = _unit + math.ceil(math.log2(2000)) + 4
        for _c, _t in ((-1, "class_neg"), (1, "class_pos")):
            _x = _xtr[_ytr == _c]
            con.execute("CREATE OR REPLACE TEMP TABLE class_pts AS SELECT unnest($1::DOUBLE[]) AS a, "
                        "unnest($2::DOUBLE[]) AS b", [_x[:, 0].tolist(), _x[:, 1].tolist()])
            con.execute(f"CREATE OR REPLACE TABLE {_t} AS "
                        f"SELECT rp_select(rp_histogram([a, b], {_lo}, {_hi}, {_d})) AS h FROM class_pts")
            _ax.scatter(*_x[:1500].T, s=1, alpha=0.4, label=f"y = {_c}")
        _l1 = con.execute("SELECT rp_l1_distance((SELECT h FROM class_pos), (SELECT h FROM class_neg))").fetchone()[0]
        con.execute("CREATE OR REPLACE TEMP TABLE test_pts AS SELECT unnest($1::DOUBLE[]) AS a, unnest($2::DOUBLE[]) "
                    "AS b, unnest($3::DOUBLE[]) AS y", [_xte[:, 0].tolist(), _xte[:, 1].tolist(), _yte.tolist()])
        _acc = con.execute("""
            SELECT avg(CASE WHEN fp > fm THEN (y > 0)::INT WHEN fp < fm THEN (y < 0)::INT ELSE 0.5 END)
            FROM (SELECT y, rp_density((SELECT h FROM class_pos), [a, b]) AS fp,
                         rp_density((SELECT h FROM class_neg), [a, b]) AS fm FROM test_pts)""").fetchone()[0]
        _ours[_name] = _acc
        _ax.set_title(_name)
        _r = cb.corr3(_xtr, _ytr)
        _rows.append((_l1, f"| {_name} | {_r[0, 1]:.3f}, {_r[0, 2]:.3f}, {_r[1, 2]:.3f} | **{_l1:.3f}** | "
                           f"{0.5 + _l1 / 4:.3f} | {_acc:.3f} | {_mlp[_name]:.3f} |"))
        if _name == "Gaussian":
            _gauss_ceiling = 0.5 + _l1 / 4
    _axes[0].legend(markerscale=8)
    _fig.tight_layout()
    _bayes = cb.gaussian_bayes_accuracy()
    assert sorted(_ours, key=_ours.get) == sorted(_mlp, key=_mlp.get), (_ours, _mlp)  # the same ranking
    assert max(abs(_ours[k] - _mlp[k]) for k in _mlp) < 0.04, _ours
    assert abs(_gauss_ceiling - _bayes) < 0.03, (_gauss_ceiling, _bayes)
    _l1s = sorted(l for l, _ in _rows)
    mo.vstack([_fig, mo.md(
        "| dataset | correlations $r(x_1,x_2)$, $r(x_1,y)$, $r(x_2,y)$ | *rp:* $L_1$ between the classes "
        "| *rp:* accuracy ceiling | *rp:* classifier, test accuracy | the article's MLP |\n"
        "|---|---|---|---|---|---|\n" + "\n".join(row for _, row in sorted(_rows)) +
        f"\n\n**Reading the table.** The correlations column is the same on every row: by correlation the five "
        f"datasets are one. rp's $L_1$ column is not: from {_l1s[0]:.2f}, where the two classes overlap a lot, to "
        f"{_l1s[-1]:.2f}, where they barely overlap. Sorted by rp's $L_1$, the rows are also sorted by the MLP's "
        f"accuracy, so rp's measurement is the difference that decides how learnable each dataset is. rp's own "
        f"classifier, which needs only the two densities, comes within "
        f"{max(abs(_ours[k] - _mlp[k]) for k in _mlp):.3f} of the MLP on every dataset. For the Gaussian the exact "
        f"ceiling is known, {_bayes:.4f} (the article's `gaussian_bayes_accuracy`); rp's estimate from 2,000 rows "
        f"per class is {_gauss_ceiling:.4f}.")])
    return


@app.cell
def _(mo):
    mo.md(r"""
    ### Anscombe's quartet

    The classic of the kind: four datasets of 11 points that F. J. Anscombe built in 1973 (*Graphs in
    Statistical Analysis*, The American Statistician 27(1): 17–21; values from
    [Wikipedia](https://en.wikipedia.org/wiki/Anscombe%27s_quartet)). They share the mean and variance of each
    column, the correlation and the regression line, and look nothing alike. The panels below draw rp's actual
    leaves for each dataset, coloured by density, under its 11 points. Eleven points are very few for a density
    estimate, so the distances are shown at three resolutions: what holds at all three is what the data can
    support.
    """)
    return


@app.cell
def _(Rectangle, con, mo, np, plt):
    _x = [10.0, 8.0, 13.0, 9.0, 11.0, 14.0, 6.0, 4.0, 12.0, 7.0, 5.0]
    quartet = {
        "I": (_x, [8.04, 6.95, 7.58, 8.81, 8.33, 9.96, 7.24, 4.26, 10.84, 4.82, 5.68]),
        "II": (_x, [9.14, 8.14, 8.74, 8.77, 9.26, 8.10, 6.13, 3.10, 9.13, 7.26, 4.74]),
        "III": (_x, [7.46, 6.77, 12.74, 7.11, 7.81, 8.84, 6.08, 5.39, 8.15, 6.42, 5.73]),
        "IV": ([8.0] * 7 + [19.0] + [8.0] * 3, [6.58, 5.76, 7.71, 8.84, 8.47, 7.04, 5.25, 12.50, 5.56, 7.91, 6.89]),
    }
    _stats = []
    for _k, (_a, _b) in quartet.items():
        _a, _b = np.array(_a), np.array(_b)
        _slope, _icept = np.polyfit(_a, _b, 1)
        _r = np.corrcoef(_a, _b)[0, 1]
        # the shared values, to the precision Wikipedia states them
        assert abs(_a.mean() - 9) < 1e-9 and abs(_a.var(ddof=1) - 11) < 1e-9, _k
        assert abs(_b.mean() - 7.50) < 0.005 and abs(_b.var(ddof=1) - 4.125) < 0.003, _k
        assert abs(_r - 0.816) < 0.0015 and abs(_icept - 3.00) < 0.005 and abs(_slope - 0.500) < 0.0005, _k
        _stats.append(f"| {_k} | {_a.mean():.2f} | {_b.mean():.2f} | {_a.var(ddof=1):.2f} | {_b.var(ddof=1):.3f} "
                      f"| {_r:.3f} | y = {_icept:.2f} + {_slope:.3f} x |")

    _xs = [v for a, _ in quartet.values() for v in a]
    _ys = [v for _, b in quartet.values() for v in b]
    _lo, _hi = con.execute("SELECT b.lo, b.hi FROM (SELECT rp_root_box($1::DOUBLE[], $2::DOUBLE[]) AS b)",
                           [[min(_xs), min(_ys)], [max(_xs), max(_ys)]]).fetchone()
    _resolutions = [(4, 1), (6, 1), (10, 2)]  # (D, threshold)

    def _fit(k, depth, threshold):
        _a, _b = quartet[k]
        con.execute("CREATE OR REPLACE TEMP TABLE quartet_pts AS SELECT unnest($1::DOUBLE[]) AS a, "
                    "unnest($2::DOUBLE[]) AS b", [_a, _b])
        con.execute(f"CREATE OR REPLACE TABLE quartet_{k} AS SELECT rp_histogram([a, b], {_lo}, {_hi}, {depth}, "
                    f"threshold := {threshold}) AS h FROM quartet_pts")

    _l1 = {}
    for _depth, _thr in _resolutions:
        for _k in quartet:
            _fit(_k, _depth, _thr)
        for _i, _p in enumerate(quartet):
            for _q in list(quartet)[_i + 1:]:
                _l1[(_depth, _p, _q)] = con.execute(
                    f"SELECT rp_l1_distance((SELECT h FROM quartet_{_p}), (SELECT h FROM quartet_{_q}))").fetchone()[0]
    for _depth, _ in _resolutions:  # what 11 points support: IV is far from each of the others at every resolution
        assert all(_l1[(_depth, _p, "IV")] > 1.2 for _p in ("I", "II", "III")), _l1

    def _rect(label):  # a leaf's box, as in the SEB/SPC figure above
        _low, _high = list(_lo), list(_hi)
        _d = label.bit_length() - 1
        for _j, _axis in enumerate(split_order(_lo, _hi, _d)):
            _mid = (_low[_axis] + _high[_axis]) / 2.0
            _low[_axis], _high[_axis] = ((_mid, _high[_axis]) if (label >> (_d - _j - 1)) & 1
                                         else (_low[_axis], _mid))
        return _low, _high

    _fig, _axes = plt.subplots(1, 4, figsize=(15, 3.4), sharex=True, sharey=True)
    for _ax, _k in zip(_axes, quartet, strict=True):
        _fit(_k, 6, 1)  # the middle resolution, drawn
        _leaves = con.execute(f"SELECT label, density FROM rp_leaves((SELECT h FROM quartet_{_k}))").fetchall()
        _top = max(d for _, d in _leaves)
        for _label, _density in _leaves:
            (_x0, _y0), (_x1, _y1) = _rect(int(_label))
            _ax.add_patch(Rectangle((_x0, _y0), _x1 - _x0, _y1 - _y0, facecolor=plt.cm.viridis(_density / _top),
                                    edgecolor="white", lw=0.6))
        _ax.scatter(*quartet[_k], s=12, c="black")
        _ax.set(xlim=(2, 20), ylim=(2, 14), title=f"{_k}: {len(_leaves)} leaves (D = 6)")
    _fig.tight_layout()

    _pairs = [(p, q) for i, p in enumerate(quartet) for q in list(quartet)[i + 1:]]
    _l1_rows = "\n".join(f"| D = {d}, threshold {t} | " + " | ".join(f"{_l1[(d, p, q)]:.2f}" for p, q in _pairs) + " |"
                         for d, t in _resolutions)
    mo.vstack([
        mo.md("| dataset | mean $x$ | mean $y$ | var $x$ | var $y$ | $r$ | regression |\n|---|---|---|---|---|---|---|\n"
              + "\n".join(_stats)),
        _fig,
        mo.md("| *rp:* $L_1$ at | " + " | ".join(f"{p}–{q}" for p, q in _pairs) + " |\n|---|"
              + "---|" * len(_pairs) + "\n" + _l1_rows +
              "\n\n**Reading it.** Every statistic in the first table is the same on every row. rp's leaves are not: "
              "IV, ten points on one vertical line and one outlier, is far from each of the others at every "
              "resolution. Among I, II and III the distances move with the resolution, because 11 points are too "
              "few for a histogram to say how different those shapes are; it would need more data. The correlation "
              "cannot see even IV's difference."),
    ])
    return


@app.cell
def _(mo):
    mo.md(r"""
    ### The Datasaurus Dozen

    Its successor: thirteen datasets of 142 points each, one of them a dinosaur, which share the mean and standard
    deviation of each column and the correlation to two decimals (J. Matejka and G. Fitzmaurice, *Same Stats,
    Different Graphs*, CHI 2017; the data as the `datasauRus` R package distributes it, MIT, in
    `notebooks/data/datasaurus/`). With 142 points instead of 11, a histogram can say much more: the panels draw
    each dataset's rp leaves, and the table gives the distances between all 78 pairs at three resolutions.
    """)
    return


@app.cell
def _(Rectangle, con, mo, np, plt):
    import csv
    from collections import defaultdict

    _path = mo.notebook_dir() / "data" / "datasaurus" / "DatasaurusDozen-Long.tsv"
    dozen = defaultdict(list)
    with open(_path) as _f:
        for _row in csv.DictReader(_f, delimiter="\t"):
            dozen[_row["dataset"]].append((float(_row["x"]), float(_row["y"])))
    _names = list(dozen)
    assert len(_names) == 13 and all(len(v) == 142 for v in dozen.values())
    for _k, _v in dozen.items():  # the shared statistics, to the two decimals the paper keeps
        _a = np.array(_v)
        assert abs(_a[:, 0].mean() - 54.26) < 0.015 and abs(_a[:, 1].mean() - 47.83) < 0.015, _k
        assert abs(_a[:, 0].std(ddof=1) - 16.76) < 0.015 and abs(_a[:, 1].std(ddof=1) - 26.93) < 0.015, _k
        assert abs(np.corrcoef(_a.T)[0, 1] + 0.065) < 0.0075, _k

    _all = np.array([p for v in dozen.values() for p in v])
    _lo, _hi = con.execute("SELECT b.lo, b.hi FROM (SELECT rp_root_box($1::DOUBLE[], $2::DOUBLE[]) AS b)",
                           [_all.min(0).tolist(), _all.max(0).tolist()]).fetchone()
    _resolutions = [(8, 3), (10, 3), (12, 2)]  # (D, threshold)

    def _fit(i, depth, threshold):
        _a = np.array(dozen[_names[i]])
        con.execute("CREATE OR REPLACE TEMP TABLE dozen_pts AS SELECT unnest($1::DOUBLE[]) AS a, "
                    "unnest($2::DOUBLE[]) AS b", [_a[:, 0].tolist(), _a[:, 1].tolist()])
        con.execute(f"CREATE OR REPLACE TABLE dozen_{i} AS SELECT rp_histogram([a, b], {_lo}, {_hi}, {depth}, "
                    f"threshold := {threshold}) AS h FROM dozen_pts")

    _summary, _closest = [], 2.0
    for _depth, _thr in _resolutions:
        for _i in range(len(_names)):
            _fit(_i, _depth, _thr)
        _d = sorted((con.execute(f"SELECT rp_l1_distance((SELECT h FROM dozen_{i}), (SELECT h FROM dozen_{j}))")
                     .fetchone()[0], _names[i], _names[j]) for i in range(len(_names)) for j in range(i + 1, len(_names)))
        assert _d[0][0] > 0.7, _d[0]  # every pair far apart at every resolution
        _closest = min(_closest, _d[0][0])
        _summary.append(f"| D = {_depth}, threshold {_thr} | {_d[0][0]:.2f} ({_d[0][1]}, {_d[0][2]}) | "
                        f"{_d[len(_d) // 2][0]:.2f} | {_d[-1][0]:.2f} ({_d[-1][1]}, {_d[-1][2]}) |")

    def _rect(label):
        _low, _high = list(_lo), list(_hi)
        _n = label.bit_length() - 1
        for _j, _axis in enumerate(split_order(_lo, _hi, _n)):
            _mid = (_low[_axis] + _high[_axis]) / 2.0
            _low[_axis], _high[_axis] = ((_mid, _high[_axis]) if (label >> (_n - _j - 1)) & 1
                                         else (_low[_axis], _mid))
        return _low, _high

    _fig, _axes = plt.subplots(3, 5, figsize=(15, 9), sharex=True, sharey=True)
    for _ax in _axes.flat[len(_names):]:
        _ax.axis("off")
    for _i, (_ax, _k) in enumerate(zip(_axes.flat, _names)):
        _fit(_i, 10, 3)  # the middle resolution, drawn
        _leaves = con.execute(f"SELECT label, density FROM rp_leaves((SELECT h FROM dozen_{_i}))").fetchall()
        _top = max(d for _, d in _leaves)
        for _label, _density in _leaves:
            (_x0, _y0), (_x1, _y1) = _rect(int(_label))
            _ax.add_patch(Rectangle((_x0, _y0), _x1 - _x0, _y1 - _y0, facecolor=plt.cm.viridis(_density / _top),
                                    edgecolor="white", lw=0.4))
        _ax.scatter(*np.array(dozen[_k]).T, s=3, c="black")
        _ax.set(xlim=(10, 110), ylim=(-5, 105), title=f"{_k}: {len(_leaves)} leaves")
    _fig.tight_layout()
    mo.vstack([_fig, mo.md(
        "| *rp:* $L_1$ at | closest pair | median of the 78 pairs | farthest pair |\n|---|---|---|---|\n"
        + "\n".join(_summary) +
        "\n\n**Reading it.** All thirteen have the same means, standard deviations and correlation, so by those "
        "numbers they are one dataset. rp's leaves follow each shape, and every pair is far apart at every "
        f"resolution: the closest pair at any of the three is {_closest:.2f} apart, where 2 means no overlap at "
        "all.")])
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 14. Heavy tails: the root box and the depth (SparkDensityTree v0.2.0)

    Every histogram so far had a box chosen by hand. For data with heavy tails there is no good choice: a small
    box drops the tail, and a box around all the data is so wide that a fixed depth leaves the centre in a few
    large cells. [SparkDensityTree](https://git.vake.works/lamastex/SparkDensityTree) v0.2.0 (mirrored to
    [GitHub](https://github.com/lamastex/SparkDensityTree); NOTES.md, Section 18), after the book
    [*ScaSCatBiT*](https://vake.works/books/ScaSCatBiT/), builds the root box from the data's hull, with
    every side a power of two (`rp_root_box`), so every midpoint below it is an exact double, and counts the
    depth from the *unit scale*: $D = L + \lceil \log_2 n \rceil$, where $L$ is the depth at which every cell side
    is at most 1 (`unit_depth`). Its consistency guarantee holds for any density, heavy tails included.

    Here: samples of the standard Cauchy density $f(x) = 1 / (\pi (1 + x^2))$, whose tails are so heavy it has no
    mean, at $n$ = 1,000, 10,000 and 100,000, each fitted three ways with the count limit $\lceil \sqrt{n} \rceil$:

    - a fixed box $[-10, 10)$ at $D = 20$, the hand-chosen kind;
    - *arm B*: the hull box, depth $\lceil \log_2 n \rceil$ counted from the root;
    - *arm A*: the hull box, depth $L + \lceil \log_2 n \rceil$, counted from the unit scale;
    - *arm C*: no hull at all: each value mapped by $t(x) = x / (1 + |x|)$ onto $[-1, 1)$, the histogram built
      there at depth $1 + \lceil \log_2 n \rceil$ (the box $[-1, 1)$ has unit depth 1), and its density mapped
      back, $\hat f(x) = h(t(x)) \, (1 + |x|)^{-2}$.

    The error is the exact $L_1$ distance between the histogram and $f$ over the whole line, integrated leaf by
    leaf from $f$'s distribution function, $\tfrac12 + \arctan(x) / \pi$. A histogram is 0 outside its box, so
    the mass of $f$ there counts in full; for the fixed box that is $2(\tfrac12 - \arctan(10)/\pi) \approx 0.063$,
    an error it can never go below. rp's density is of the points inside the box, so it is scaled by their share.
    Arm C's error is the same integral after the change of variables: $\int |\hat f - f| \, dx = \int_{-1}^{1}
    |h - g| \, dt$, where $g(t) = 1 / (\pi ((1 - |t|)^2 + t^2))$ is the density of $t(X)$, with distribution
    function $\tfrac12 + \arctan(t / (1 - |t|)) / \pi$.
    """)
    return


@app.cell
def _(con, math, mo, np, plt):
    def _cdf(x):
        return 0.5 + math.atan(x) / math.pi

    def _leaf_error(a, b, h):
        """The exact integral of |h - f| over [a, b]: f is unimodal at 0, so split where f = h."""
        _cuts = [a, b]
        if 0 < h <= 1 / math.pi:
            _r = math.sqrt(1 / (math.pi * h) - 1)
            _cuts += [c for c in (-_r, _r) if a < c < b]
        _cuts.sort()
        _err = 0.0
        for _u, _v in zip(_cuts, _cuts[1:]):
            _mass, _box = _cdf(_v) - _cdf(_u), h * (_v - _u)
            _mid = (_u + _v) / 2
            _err += (_box - _mass) if h > 1 / (math.pi * (1 + _mid * _mid)) else (_mass - _box)
        return _err

    def _error(lo, hi, depth, cap, n):
        """The histogram's L1 error against f, its leaf count, and its leaves as steps [(a, b, height)]."""
        _h = f"(SELECT rp_histogram(x, [{lo}], [{hi}], {depth}, threshold := {cap}) FROM cauchy_pts)"
        _n_in = con.execute(f"SELECT ({_h}).n").fetchone()[0]
        _err, _covered, _steps = 0.0, 0.0, []
        for _label, _d, _dens in con.execute(f"SELECT label, depth, density FROM rp_leaves({_h})").fetchall():
            _lab, _a, _b = int(_label), lo, hi
            for _k in range(_d):
                _m = (_a + _b) / 2
                _a, _b = (_m, _b) if (_lab >> (_d - 1 - _k)) & 1 else (_a, _m)
            _err += _leaf_error(_a, _b, _dens * _n_in / n)
            _covered += _cdf(_b) - _cdf(_a)
            _steps.append((_a, _b, _dens * _n_in / n))
        return _err + (1.0 - _covered), con.execute(f"SELECT len(({_h}).leaves)").fetchone()[0], sorted(_steps)

    def _tcdf(t):
        """The distribution function of t(X) = X / (1 + |X|), X standard Cauchy."""
        return 1.0 if t >= 1 else 0.0 if t <= -1 else 0.5 + math.atan(t / (1 - abs(t))) / math.pi

    def _tleaf_error(a, b, h):
        """The exact integral of |h - g| over [a, b] in t: g has a peak at each of t = -1/2 and 1/2, so h = g
        at up to two points on each side, t = (1 +- sqrt(2 / (pi h) - 1)) / 2 and their mirror images."""
        _cuts = [a, b]
        if h > 0 and 2 / (math.pi * h) - 1 >= 0:
            _r = math.sqrt(2 / (math.pi * h) - 1)
            for _t in ((1 - _r) / 2, (1 + _r) / 2):
                _cuts += [c for c in (_t, -_t) if a < c < b]
        _cuts.sort()
        _err = 0.0
        for _u, _v in zip(_cuts, _cuts[1:]):
            _mass, _box, _m = _tcdf(_v) - _tcdf(_u), h * (_v - _u), (_u + _v) / 2
            _err += (_box - _mass) if h > 1 / (math.pi * ((1 - abs(_m)) ** 2 + _m * _m)) else (_mass - _box)
        return _err

    def _error_c(depth, cap, n):
        """Arm C: the histogram of t(x) on [-1, 1]; its L1 error against f, its leaves, and its steps in t."""
        _h = (f"(SELECT rp_histogram([x[1] / (1 + abs(x[1]))], [-1.0], [1.0], {depth}, threshold := {cap}) "
              "FROM cauchy_pts)")
        _err, _steps = 0.0, []
        for _label, _d, _dens in con.execute(f"SELECT label, depth, density FROM rp_leaves({_h})").fetchall():
            _lab, _a, _b = int(_label), -1.0, 1.0
            for _k in range(_d):
                _m = (_a + _b) / 2
                _a, _b = (_m, _b) if (_lab >> (_d - 1 - _k)) & 1 else (_a, _m)
            _err += _tleaf_error(_a, _b, _dens)
            _steps.append((_a, _b, _dens))
        _covered = sum(_tcdf(_b) - _tcdf(_a) for _a, _b, _ in _steps)
        return _err + (1.0 - _covered), con.execute(f"SELECT len(({_h}).leaves)").fetchone()[0], sorted(_steps)

    _rng = np.random.default_rng(0)
    _floor = 2 * (0.5 - math.atan(10) / math.pi)
    _rows, _arm_a, _arm_b, _arm_c, _fixed = [], [], [], [], []
    for _n in (1_000, 10_000, 100_000):
        _x = _rng.standard_cauchy(_n)
        con.execute("CREATE OR REPLACE TEMP TABLE cauchy_pts AS SELECT [unnest($1::DOUBLE[])] AS x", [_x.tolist()])
        _lo, _hi, _unit = con.execute("SELECT b.lo[1], b.hi[1], b.unit_depth FROM (SELECT rp_root_box([$1::DOUBLE], "
                                      "[$2::DOUBLE]) AS b)", [float(_x.min()), float(_x.max())]).fetchone()
        assert math.log2(_hi - _lo).is_integer()  # a power-of-two side: every midpoint below is a double
        _dp, _cap = math.ceil(math.log2(_n)), math.ceil(math.sqrt(_n))
        _f, _lf, _sf = _error(-10.0, 10.0, 20, _cap, _n)
        _b, _lb, _sb = _error(_lo, _hi, _dp, _cap, _n)
        _a, _la, _sa = _error(_lo, _hi, _unit + _dp, _cap, _n)
        _c, _lc, _sc = _error_c(1 + _dp, _cap, _n)
        _steps = {"fixed box [-10, 10)": _sf, "arm B: depth from the root": _sb, "arm A: depth from the unit scale": _sa}
        _fixed.append(_f); _arm_b.append(_b); _arm_a.append(_a); _arm_c.append(_c)
        _rows.append(f"| {_n:,} | [{_lo:g}, {_hi:g}), $L$ = {_unit} | {_f:.3f} ({_lf}) | {_b:.3f} ({_lb}, $D$ = {_dp}) "
                     f"| **{_a:.3f}** ({_la}, $D$ = {_unit + _dp}) | {_c:.3f} ({_lc}, $D$ = {1 + _dp}) |")
    assert _arm_a[0] > _arm_a[1] > _arm_a[2], _arm_a  # arm A keeps improving with n
    assert _arm_a[-1] < _floor < min(_fixed), (_arm_a, _fixed)  # and passes the fixed box's floor
    assert min(_arm_b) > 0.3, _arm_b  # depth from the root stalls
    assert _arm_c[0] > _arm_c[1] > _arm_c[2] and _arm_c[-1] < _floor, _arm_c  # arm C converges too, with no hull
    _ns = [1_000, 10_000, 100_000]
    _colours = {"fixed box [-10, 10)": "tab:orange", "arm B: depth from the root": "tab:red",
                "arm A: depth from the unit scale": "tab:green", "arm C: x / (1 + |x|) onto [-1, 1)": "tab:blue"}
    _fig, (_left, _right) = plt.subplots(1, 2, figsize=(14, 4.2))
    _grid = np.linspace(-40, 40, 4001)
    _left.plot(_grid, 1 / (np.pi * (1 + _grid**2)), color="black", lw=2, label="Cauchy density (the truth)")
    for _name, _st in _steps.items():  # the leaves at n = 100,000, as steps; 0 where there is no leaf
        _xs, _ys = [], []
        for _a0, _b0, _h0 in _st:
            if _b0 < -40 or _a0 > 40:
                continue
            _xs += [max(_a0, -40), min(_b0, 40)]
            _ys += [_h0, _h0]
        if _name.startswith("fixed"):  # dashed and on top, dropping to the bottom at the box's ends: 0 beyond
            _xs, _ys = [-10, *_xs, 10], [1e-4, *_ys, 1e-4]
            _left.plot(_xs, _ys, color=_colours[_name], lw=1.6, ls="--", label=_name, zorder=5)
        else:
            _left.plot(_xs, _ys, color=_colours[_name], lw=1.2, label=_name)
    _tg = _grid / (1 + np.abs(_grid))  # arm C's estimate in x: its leaf's height at t(x), times (1 + |x|)^-2
    _starts = np.array([_a0 for _a0, _, _ in _sc])
    _heights = np.array([_h0 for _, _, _h0 in _sc])
    _idx = np.clip(np.searchsorted(_starts, _tg, side="right") - 1, 0, len(_sc) - 1)
    _left.plot(_grid, _heights[_idx] / (1 + np.abs(_grid)) ** 2, color=_colours["arm C: x / (1 + |x|) onto [-1, 1)"],
               lw=1.0, label="arm C: x / (1 + |x|) onto [-1, 1)")
    for _side in (-1, 1):  # the tails the fixed box throws away
        _left.axvspan(10 * _side, 40 * _side, color="tab:orange", alpha=0.07, lw=0)
        _left.text(25 * _side, 2e-4, "fixed box: 0 here", ha="center", fontsize=8, color="tab:orange")
    _left.set(yscale="log", ylim=(1e-4, 0.6), xlim=(-40, 40), xlabel="x", ylabel="density (log scale)",
              title="n = 100,000: the four estimates against the truth")
    _left.legend(fontsize=8, loc="upper right")
    for _name, _errs in (("fixed box [-10, 10)", _fixed), ("arm B: depth from the root", _arm_b),
                         ("arm A: depth from the unit scale", _arm_a), ("arm C: x / (1 + |x|) onto [-1, 1)", _arm_c)):
        _right.plot(_ns, _errs, "o-", color=_colours[_name], label=_name)
    _right.axhline(_floor, color="tab:orange", ls="--", lw=1, label=f"fixed box's floor, {_floor:.3f}")
    _right.set(xscale="log", yscale="log", xlabel="n", ylabel="L1 error against the truth",
               title="Error as n grows")
    _right.legend(fontsize=8)
    _fig.tight_layout()
    mo.vstack([_fig, mo.md("| $n$ | hull box (`rp_root_box`) | fixed box $[-10, 10)$ | *arm B*: depth from the root "
          "| *arm A*: depth from the unit scale | *arm C*: $x / (1 + |x|)$ onto $[-1, 1)$ |\n|---|---|---|---|---|---|\n"
          + "\n".join(_rows) +
          f"\n\n$L_1$ error against the Cauchy density (leaves in brackets). **Reading it.** Arm A's error falls "
          f"with every tenfold $n$, from {_arm_a[0]:.3f} to {_arm_a[-1]:.3f}. Arm B stalls near {_arm_b[-1]:.2f}: a "
          f"box that grows with the tail, split to a depth fixed from the root, leaves the centre in a few cells. "
          f"The fixed box improves but can never pass {_floor:.3f}, the tail mass outside it; arm A is already "
          f"below that at $n$ = 100,000. The hull boxes' sides are powers of two (2^{math.log2(_hi - _lo):.0f} at "
          f"the largest), so their midpoints are exact. Arm C needs no hull and no second pass: its box is always "
          f"$[-1, 1)$, and its error falls from {_arm_c[0]:.3f} to {_arm_c[-1]:.3f}.")])
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 15. Dependence beyond correlation

    **The point:** correlation measures only *linear* dependence. Two columns can be completely dependent, one a
    function of the other, and still have correlation 0. rp can measure dependence of any shape.

    **How.** If $x$ and $y$ are independent, the density of the pairs is the product of the two marginal
    densities. Shuffling the $y$ column breaks the pairing and gives a sample from exactly that product. So the
    $L_1$ distance between rp's histogram of the pairs and rp's histogram of the shuffled pairs (section 12)
    measures dependence: 0 for independent columns, up to 2. It is the idea behind HSIC, which Kornblith et al.
    ([*Similarity of Neural Network Representations
    Revisited*](https://proceedings.mlr.press/v97/kornblith19a/kornblith19a.pdf), ICML 2019) describe as the
    maximum mean discrepancy between the joint distribution and the product of the marginals, and normalise into
    centered kernel alignment (CKA), the measure the article of section 13 used on its networks:

    $$
    \mathrm{HSIC}(K, L) = \frac{\operatorname{tr}(KHLH)}{(n - 1)^2}, \qquad
    \mathrm{CKA}(K, L) = \frac{\mathrm{HSIC}(K, L)}{\sqrt{\mathrm{HSIC}(K, K)\,\mathrm{HSIC}(L, L)}},
    $$

    with $K$, $L$ the $n \times n$ kernel matrices of the two columns and $H = I - \tfrac1n \mathbf{1}\mathbf{1}^T$.
    With linear kernels and one column each, linear CKA is just $r^2$; with RBF kernels (bandwidth 0.4 of the median
    distance, as in the paper's Table 2) it sees nonlinear dependence too, but needs $n \times n$ matrices, so here
    it is computed on 1,500 of the 4,000 pairs.

    **The noise floor.** A histogram of a finite sample is never exactly the density, so even independent columns
    give an rp distance above 0: the *independent* row is the level to compare the others with.
    """)
    return


@app.cell
def _(con, math, mo, np, plt):
    import correlation_blind_data as _cb

    def _cka_rbf(x, y, frac=0.4, m=1500):
        """Kornblith et al.'s RBF CKA, bandwidth frac x the median pairwise distance, on the first m pairs."""
        _x, _y = x[:m, None], y[:m, None]

        def _centred_gram(z):
            _d2 = (z - z.T) ** 2
            _s = frac * np.median(np.sqrt(_d2[np.triu_indices_from(_d2, 1)]))
            _g = np.exp(-_d2 / (2 * _s * _s))
            return _g - _g.mean(0) - _g.mean(1)[:, None] + _g.mean()  # H G H

        _k, _l = _centred_gram(_x), _centred_gram(_y)
        return float((_k * _l).sum() / math.sqrt((_k * _k).sum() * (_l * _l).sum()))

    def _rp_dependence(x, y):
        """L1 between rp's selected histogram of the pairs and of the pairs with y shuffled, on one root box."""
        _shuffled = np.random.default_rng(0).permutation(y)
        _lo, _hi, _unit = con.execute(
            "SELECT b.lo, b.hi, b.unit_depth FROM (SELECT rp_root_box($1::DOUBLE[], $2::DOUBLE[]) AS b)",
            [[float(x.min()), float(y.min())], [float(x.max()), float(y.max())]]).fetchone()
        _d = _unit + math.ceil(math.log2(len(x))) + 4
        for _t, _yy in (("dep_joint", y), ("dep_shuffled", _shuffled)):
            con.execute("CREATE OR REPLACE TEMP TABLE dep_pts AS SELECT unnest($1::DOUBLE[]) AS a, "
                        "unnest($2::DOUBLE[]) AS b", [x.tolist(), _yy.tolist()])
            con.execute(f"CREATE OR REPLACE TABLE {_t} AS "
                        f"SELECT rp_select(rp_histogram([a, b], {_lo}, {_hi}, {_d})) AS h FROM dep_pts")
        return con.execute("SELECT rp_l1_distance((SELECT h FROM dep_joint), (SELECT h FROM dep_shuffled))").fetchone()[0]

    _rng = np.random.default_rng(0)
    _n = 4000
    _cases = {}
    _x = _rng.normal(size=_n)
    _cases["independent"] = (_x, _rng.normal(size=_n))
    _x = _rng.normal(size=_n)
    _cases["linear, y = x + noise"] = (_x, _x + 0.5 * _rng.normal(size=_n))
    _x = _rng.uniform(-2, 2, _n)
    _cases["parabola, y = x² + noise"] = (_x, _x * _x + 0.3 * _rng.normal(size=_n))
    _t = _rng.uniform(0, 2 * np.pi, _n)
    _cases["circle"] = (np.cos(_t) + 0.05 * _rng.normal(size=_n), np.sin(_t) + 0.05 * _rng.normal(size=_n))
    for _name, _fn in _cb.MAIN.items():  # section 13's datasets: x1 against x2, the training rows of data seed 0
        _xx, _, _, _ = _cb.generate(_fn, 4000, 20000, 0)
        _cases[f"article: {_name}"] = (_xx[:, 0], _xx[:, 1])

    _m = {}
    for _name, (_a, _b) in _cases.items():
        _r = float(np.corrcoef(_a, _b)[0, 1])
        _m[_name] = (_r, _r * _r, _cka_rbf(_a, _b), _rp_dependence(_a, _b))
    _floor = _m["independent"][3]
    assert _floor < 0.25, _floor
    for _name in ("parabola, y = x² + noise", "circle"):  # dependent, uncorrelated: correlation misses, rp does not
        assert abs(_m[_name][0]) < 0.05 and _m[_name][3] > 1.0, (_name, _m[_name])
    _article = [v for k, v in _m.items() if k.startswith("article")]
    assert all(abs(v[0] - 0.2) < 1e-12 for v in _article)  # one correlation for all five
    assert max(v[3] for v in _article) > 5 * min(v[3] for v in _article), _article  # rp tells them apart

    _fig, _axes = plt.subplots(1, 4, figsize=(15, 3.4))
    for _ax, _name in zip(_axes, list(_cases)[:4], strict=True):
        _ax.scatter(*np.array(_cases[_name])[:, :1500], s=1, alpha=0.4)
        _ax.set_title(f"{_name}\nr = {_m[_name][0]:+.2f}, rp = {_m[_name][3]:.2f}", fontsize=9)
    _fig.tight_layout()
    _rows = "\n".join(f"| {k} | {v[0]:+.3f} | {v[1]:.3f} | {v[2]:.3f} | **{v[3]:.3f}** |" for k, v in _m.items())
    mo.vstack([_fig, mo.md(
        "| pairs $(x, y)$ | Pearson $r$ | linear CKA ($= r^2$) | RBF CKA | *rp:* $L_1$(pairs, shuffled pairs) |\n"
        "|---|---|---|---|---|\n" + _rows +
        f"\n\n**Reading it.** Against the noise floor of {_floor:.2f} (independent columns), the parabola and the "
        f"circle are far above it, {_m['parabola, y = x² + noise'][3]:.2f} and {_m['circle'][3]:.2f}, while their "
        f"correlation, and so linear CKA, is about 0: they are dependent in a way correlation cannot see. RBF CKA "
        f"sees it too, more weakly. Section 13's five datasets all have $r$ = 0.200 between their two columns; rp "
        f"puts their dependence anywhere from {min(v[3] for v in _article):.2f} to "
        f"{max(v[3] for v in _article):.2f}. rp's measure needs no kernel matrices, so it runs in SQL on the "
        f"whole sample, and it reads on the same scale as the rest of this notebook: half of it is the largest "
        f"difference in probability between the pairs and independent columns.")])
    return


if __name__ == "__main__":
    app.run()
