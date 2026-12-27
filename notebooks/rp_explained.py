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


if __name__ == "__main__":
    app.run()
