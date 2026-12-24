# /// script
# requires-python = ">=3.15"
# dependencies = ["marimo", "duckdb==2.0.1", "numpy", "scipy", "scikit-learn", "pyarrow", "matplotlib"]
# ///
"""Anomaly detection with rp: score rows by the density of an rp histogram, compared with k-means and Isolation
Forest from 2 to 50 dimensions, and with PCA first. The assertions check the comparison's main results, so a
change that breaks them fails `make anomaly`.

Run: RP_EXTENSION=build/release/extension/rp/rp.duckdb_extension uvx marimo edit --sandbox notebooks/anomaly_detection.py
RP_ANOMALY_N sets the number of training points (default 200000; the assertions hold at the default).
"""

import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import os

    import duckdb
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pyarrow as pa
    from scipy.stats import rankdata
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    from sklearn.ensemble import IsolationForest
    from sklearn.metrics import roc_auc_score

    return IsolationForest, KMeans, PCA, duckdb, mo, np, os, pa, plt, rankdata, roc_auc_score


@app.cell
def _(mo):
    mo.md(r"""
    # Anomaly detection with rp

    An rp histogram is a density estimate, so a row in a low-density leaf is a rare row. The recipe is to fit
    a histogram on data you trust, choose its size with `rp_select`, and score rows with `rp_density`: the
    lower the density, the more anomalous the row. A point outside the histogram's box gets density 0.

    This notebook runs the recipe in SQL, then compares it with k-means (distance to the nearest centroid) and
    Isolation Forest on synthetic data with 2 to 50 dimensions, and then with PCA before rp at 50 dimensions.
    The data is synthetic with one seed, so the numbers show how the methods behave rather than rank them in
    general.
    """)
    return


@app.cell
def _(duckdb, os):
    extension = os.environ.get("RP_EXTENSION", "build/release/extension/rp/rp.duckdb_extension")
    con = duckdb.connect(config={"allow_unsigned_extensions": "true"})
    con.execute(f"LOAD '{extension}'")
    N_TRAIN = int(os.environ.get("RP_ANOMALY_N", "200000"))
    return N_TRAIN, con


@app.cell
def _(mo):
    mo.md(r"""
    ## The recipe in SQL

    A table `events` with three numeric columns, 100,000 ordinary rows and two odd ones (ids −1 and −2).
    rp splits the widest side of a box, so the columns are first scaled into the unit cube; otherwise the
    column with the largest units would get most of the splits.
    """)
    return


@app.cell
def _(con, mo):
    recipe = """
    CREATE OR REPLACE TABLE events AS
    SELECT i AS id, sin(i) * 10 AS a, cos(i) * 10 AS b, (i % 97) / 10.0 AS c FROM range(100000) t(i);
    INSERT INTO events VALUES (-1, 0, 0, 5), (-2, 30, 30, 0);

    -- 1. the box: min and max of each column
    CREATE OR REPLACE TABLE box AS
    SELECT [min(a), min(b), min(c)] AS lo, [max(a), max(b), max(c)] AS hi FROM events;

    -- 2. the points scaled into the unit cube
    CREATE OR REPLACE VIEW pts AS
    SELECT id, list_transform([a, b, c], lambda v, i: (v - lo[i]) / (hi[i] - lo[i])) AS x
    FROM events, box;

    -- 3. the histogram, its size chosen by leave-one-out CV
    CREATE OR REPLACE TABLE model AS
    SELECT rp_select(rp_histogram(x, [0.0, 0.0, 0.0], [1.0, 1.0, 1.0], 60, threshold := 10),
                     method := 'loocv') AS h
    FROM pts;
    """
    for _stmt in recipe.split(";"):
        if _stmt.strip():
            con.execute(_stmt).fetchall()
    top = con.execute("""
        SELECT id, rp_density((SELECT h FROM model), x) AS density
        FROM pts ORDER BY density, id LIMIT 5""").fetchall()
    assert {top[0][0], top[1][0]} == {-1, -2}, f"the two odd rows are not the two lowest densities: {top}"
    mo.vstack([
        mo.md(f"```sql\n{recipe.strip()}\n\n-- 4. score: the lowest densities are the most anomalous\n"
              "SELECT id, rp_density((SELECT h FROM model), x) AS density\nFROM pts ORDER BY density LIMIT 5;\n```"),
        mo.ui.table([{"id": i, "density": d} for i, d in top], selection=None),
        mo.md("The two odd rows have the two lowest densities."),
    ])
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## The test data

    Normal points have their structure in the first two columns: a ring of radius 2 (60% of points), a tight
    blob with standard deviation 0.1 (20%) and a wide blob with standard deviation 0.8 (20%). The remaining
    columns are standard normal noise. There are three kinds of anomaly, 200 points each. Points in the ring
    hole lie in the middle of the ring, where a k-means centroid tends to sit. Points near the tight blob lie
    0.8 from its centre, which is 8 of its standard deviations but an ordinary distance in the wide blob.
    Points with one extreme coordinate are ordinary points with one noise column moved to 4 or 5.

    Each method is trained on the normal points and scored on 20,000 new normal points plus the anomalies. The
    measure is ROC AUC: 1 ranks every anomaly above every normal point, 0.5 is chance. All columns are
    min-max scaled with the training data's range.
    """)
    return


@app.cell
def _(np):
    KINDS = ["ring_hole", "near_tight_blob", "one_extreme_coord"]

    def normal(rng, n, d):
        k = rng.choice(3, n, p=[0.6, 0.2, 0.2])
        x = rng.normal(0, 1, (n, d))
        t = rng.uniform(0, 2 * np.pi, n)
        r = 2 + rng.normal(0, 0.1, n)
        ring = np.c_[r * np.cos(t), r * np.sin(t)]
        tight = np.array([5.0, 5.0]) + rng.normal(0, 0.1, (n, 2))
        wide = np.array([-5.0, 4.0]) + rng.normal(0, 0.8, (n, 2))
        x[:, :2] = np.select([k[:, None] == 0, k[:, None] == 1], [ring, tight], wide)
        return x

    def anomalies(rng, n, d):
        a = rng.normal(0, 1, (n, d))
        a[:, :2] = rng.normal(0, 0.3, (n, 2))
        b = rng.normal(0, 1, (n, d))
        t = rng.uniform(0, 2 * np.pi, n)
        b[:, :2] = np.c_[5 + 0.8 * np.cos(t), 5 + 0.8 * np.sin(t)]
        c = normal(rng, n, d)
        c[:, -1] = rng.choice([-1, 1], n) * rng.uniform(4, 5, n)
        return [a, b, c]

    def dataset(d, n_train, seed=7):
        """Training points and test points, min-max scaled with the training range, and the test kinds."""
        rng = np.random.default_rng(seed)
        train = normal(rng, n_train, d)
        test = np.vstack([normal(rng, 20_000, d), *anomalies(rng, 200, d)])
        kind = np.array(["normal"] * 20_000 + [k for k in KINDS for _ in range(200)])
        lo, hi = train.min(0) - 1e-9, train.max(0) + 1e-9
        return (train - lo) / (hi - lo), (test - lo) / (hi - lo), kind

    return KINDS, dataset


@app.cell
def _(KINDS, con, np, pa, roc_auc_score):
    def as_list_table(points):
        """A one-column Arrow table, x DOUBLE[], for DuckDB."""
        n, d = points.shape
        offsets = pa.array(np.arange(0, n * d + 1, d, dtype=np.int32))
        return pa.table({"i": np.arange(n), "x": pa.ListArray.from_arrays(offsets, pa.array(points.ravel()))})

    def rp_density_scores(train, test, depth=100, threshold=10):
        """Fit rp on train in the unit cube, choose by LOO-CV, return the test densities and the leaf count."""
        d = train.shape[1]
        con.register("train_points", as_list_table(train))
        con.register("test_points", as_list_table(test))
        con.execute(f"""
            CREATE OR REPLACE TABLE fitted AS
            SELECT rp_select(rp_histogram(x, repeat([0.0], {d}), repeat([1.0], {d}), {depth},
                                          threshold := {threshold}, keep_cells := false),
                             method := 'loocv') AS h
            FROM train_points""")
        dens = con.execute(
            "SELECT rp_density((SELECT h FROM fitted), x) AS density FROM test_points ORDER BY i").fetchnumpy()["density"]
        leaves = con.execute("SELECT count(*) FROM rp_leaves((SELECT h FROM fitted))").fetchall()[0][0]
        return dens, leaves

    def anomaly_score(density):
        return -np.log(density + 1e-300)  # density 0 (outside the box or an empty leaf) is the highest score

    def aucs(kind, score):
        out = {}
        for k in KINDS:
            m = (kind == "normal") | (kind == k)
            out[k] = roc_auc_score(kind[m] != "normal", score[m])
        out["all"] = roc_auc_score(kind != "normal", score)
        return out

    return anomaly_score, as_list_table, aucs, rp_density_scores


@app.cell
def _(as_list_table, con, np, pa):
    def rp_ensemble_scores(train, test, psi=256, models=50, depth=20, seed=0):
        """The anomaly score of each test point: the mean over `models` rp histograms of -ln density. Train and test
        must lie in the unit cube, as for rp_density_scores. Each histogram is fitted on n_sub = min(psi, rows)
        training rows drawn without replacement (with fewer rows than psi, every model uses them all), as Isolation
        Forest's 256-row trees are. Four details make it work on contaminated data:

        - a small sample, so a group of copied anomalies is small in every model;
        - a fixed depth limit D (20, for samples of 256 rows): copies cannot be split apart, and without the limit
          their leaf would reach the depth limit with an enormous density;
        - each model's box shifted at random, [-u, 2 - u) per axis with u uniform, so the midpoints fall in a
          different place in each model;
        - each model's columns in a random order. Equal sides split in column order, so at depth D a model splits
          at most D columns; a random order lets every column count in some models.

        rp keeps only non-empty leaves, so a point in an empty region has density 0. It gets the empty cell it
        falls in instead, one level below the deepest node of the tree on its path: a pseudo-density of
        0.5 / (n_sub vol(cell)), with vol(cell) = 2^(d - e) at depth e. A point outside the box gets e = 0. The
        score is taken in logs, so a box of volume 2^d does not overflow for large d."""
        d = train.shape[1]
        rng = np.random.default_rng(seed)
        n_sub = min(psi, len(train))
        total = np.zeros(len(test))
        for _m in range(models):
            rows = rng.choice(len(train), size=n_sub, replace=False)
            shift = rng.uniform(0, 1, d)
            cols = rng.permutation(d)
            lo, hi = [-float(u) for u in shift], [2.0 - float(u) for u in shift]
            con.register("ens_train", as_list_table(train[rows][:, cols]))
            con.register("ens_test", as_list_table(test[:, cols]))
            con.execute(f"""
                CREATE OR REPLACE TABLE ens_model AS
                SELECT rp_histogram(x, {lo}, {hi}, {depth}, threshold := 1, keep_cells := false) AS h
                FROM ens_train""")
            kept = con.execute("SELECT h.n FROM ens_model").fetchall()[0][0]
            if kept != n_sub:
                raise ValueError(f"rp_ensemble_scores: {n_sub - (kept or 0)} of {n_sub} sampled training rows lie "
                                 "outside the box; scale the data into the unit cube first")
            dens = con.execute(
                "SELECT rp_density((SELECT h FROM ens_model), x) AS dens FROM ens_test ORDER BY i").fetchnumpy()["dens"]
            # every node of the tree: each leaf and its ancestors, by depth
            con.execute("""
                CREATE OR REPLACE TABLE ens_nodes AS
                SELECT DISTINCT label >> j::UHUGEINT AS node, depth - j AS k
                FROM (SELECT label, depth, unnest(range(depth::BIGINT + 1)) AS j
                      FROM rp_leaves((SELECT h FROM ens_model)))""")
            deepest = con.execute("SELECT max(k) FROM ens_nodes").fetchall()[0][0]
            # each test row's ancestor at every depth k, then an equi-join on (k, node): a hash join
            empty_depth = con.execute(f"""
                WITH lab AS (SELECT i, rp_cell(x, {lo}, {hi}, {deepest}) AS l FROM ens_test),
                anc AS (SELECT i, k, l >> ({deepest} - k)::UHUGEINT AS node FROM lab, range({deepest} + 1) t(k)
                        WHERE l IS NOT NULL),
                on_path AS (SELECT i, max(k) AS k FROM anc JOIN ens_nodes USING (k, node) GROUP BY i)
                SELECT coalesce(on_path.k + 1, 0) AS e FROM ens_test LEFT JOIN on_path USING (i)
                ORDER BY ens_test.i""").fetchnumpy()["e"]
            # -ln(0.5 / (n_sub 2^(d - e))) = ln(2 n_sub) + (d - e) ln 2
            pseudo_score = np.log(2.0 * n_sub) + (d - empty_depth.astype(float)) * np.log(2.0)
            with np.errstate(divide="ignore"):
                total += np.where(dens > 0, -np.log(dens), pseudo_score)
        return total / models

    return (rp_ensemble_scores,)


@app.cell
def _(anomaly_score, mo, np, roc_auc_score, rp_density_scores, rp_ensemble_scores):
    # The ensemble on contaminated data, without the ODDS files, so CI runs it before every merge: 3000 normal rows
    # in 25 columns, fitted together with two planted kinds of anomaly. 10 exact copies of one point (0.3% of the
    # rows, as the attacks in http are 0.4%), which one histogram scores as normal; and 40 rows that differ only in
    # the last column, which an ensemble that splits only the first D = 20 columns cannot see.
    _rng = np.random.default_rng(0)
    _d = 25
    _last = np.clip(_rng.normal(0.5, 0.1, (40, _d)), 0, 1)
    _last[:, -1] = 0.98
    _X = np.vstack([np.clip(_rng.normal(0.5, 0.1, (3000, _d)), 0, 1), np.full((10, _d), 0.85), _last])
    _X = (_X - _X.min(0)) / (_X.max(0) - _X.min(0))
    _kind = np.r_[np.zeros(3000), np.ones(10), np.full(40, 2)]
    _ens = rp_ensemble_scores(_X, _X)
    _one = anomaly_score(rp_density_scores(_X, _X)[0])
    _copies, _moved = _kind != 2, _kind != 1
    smoke = {
        "copies, ensemble": roc_auc_score(_kind[_copies] == 1, _ens[_copies]),
        "copies, one histogram": roc_auc_score(_kind[_copies] == 1, _one[_copies]),
        "last column, ensemble": roc_auc_score(_kind[_moved] == 2, _ens[_moved]),
        "last column, one histogram": roc_auc_score(_kind[_moved] == 2, _one[_moved]),
    }
    assert smoke["copies, ensemble"] > 0.95 and smoke["copies, one histogram"] < 0.5, smoke
    assert smoke["last column, ensemble"] > 0.9, smoke
    mo.md("The ensemble on planted anomalies, fitted on all rows (ROC AUC): " +
          ", ".join(f"{k} {v:.3f}" for k, v in smoke.items()) + ".")
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Two dimensions, seen

    The density rp chose, on a log colour scale, with the three kinds of anomaly over it. The ring hole and
    the ring around the tight blob are in empty or nearly empty leaves; a centroid-based method sees the ring
    hole as the middle of a cluster. With two columns the third kind has its moved value in the second
    column, and 4 to 5 is inside that column's range, so these points are not extreme here: some fall in the
    gap between the clusters and some inside the wide blob.
    """)
    return


@app.cell
def _(N_TRAIN, dataset, np, plt, rp_density_scores):
    tr2, te2, kind2 = dataset(2, N_TRAIN)
    g = np.linspace(0, 1, 300)
    grid = np.array([[u, v] for v in g for u in g])
    dens_grid, leaves2 = rp_density_scores(tr2, grid)
    fig2, ax2 = plt.subplots(figsize=(6.5, 5.5))
    im = ax2.imshow(np.log10(dens_grid.reshape(300, 300) + 1e-3), origin="lower", extent=(0, 1, 0, 1),
                    cmap="Greys")
    fig2.colorbar(im, ax=ax2, label="log10 density (+0.001)")
    for _k, _colour in [("ring_hole", "tab:red"), ("near_tight_blob", "tab:orange"),
                        ("one_extreme_coord", "tab:blue")]:
        _p = te2[kind2 == _k]
        ax2.scatter(_p[:, 0], _p[:, 1], s=6, c=_colour, label=_k)
    ax2.set_xlim(0, 1); ax2.set_ylim(0, 1)
    ax2.set_title(f"rp at 2 dimensions: {leaves2} leaves chosen by LOO-CV")
    ax2.legend(loc="lower right", fontsize=8)
    fig2
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## From 2 to 50 dimensions

    The same data with more noise columns. rp uses depth 100, count threshold 10 and LOO-CV selection;
    k-means is fitted with k = 3 (the true number of clusters) and k = 20; Isolation Forest has 200 trees.
    Without the ODDS datasets the whole notebook takes about half a minute on a laptop; with them, a minute or
    two.
    """)
    return


@app.cell
def _(IsolationForest, KMeans, N_TRAIN, anomaly_score, aucs, dataset, rp_density_scores):
    def compare(train, test, kind):
        dens, leaves = rp_density_scores(train, test)
        res = {"rp": aucs(kind, anomaly_score(dens))}
        for k in (3, 20):
            km = KMeans(k, n_init=3, random_state=0).fit(train)
            res[f"k-means k={k}"] = aucs(kind, km.transform(test).min(1))
        iso = IsolationForest(n_estimators=200, random_state=0).fit(train)
        res["Isolation Forest"] = aucs(kind, -iso.score_samples(test))
        return res, leaves

    DIMS = [2, 5, 10, 20, 50]
    by_dim = {}
    for _d in DIMS:
        by_dim[_d] = compare(*dataset(_d, N_TRAIN))
    return DIMS, by_dim


@app.cell
def _(DIMS, KINDS, by_dim, mo, plt):
    methods = list(by_dim[DIMS[0]][0])
    rows = [{"dimensions": d, "rp leaves": by_dim[d][1],
             **{m: round(by_dim[d][0][m]["all"], 3) for m in methods}} for d in DIMS]
    detail = [{"dimensions": d, "method": m, **{k: round(by_dim[d][0][m][k], 3) for k in KINDS}}
              for d in DIMS for m in methods]
    figd, axd = plt.subplots(figsize=(6.5, 4))
    for _m in methods:
        axd.plot(DIMS, [by_dim[d][0][_m]["all"] for d in DIMS], marker="o", label=_m)
    axd.axhline(0.5, color="grey", lw=0.8, ls=":")
    axd.set_xscale("log"); axd.minorticks_off(); axd.set_xticks(DIMS, [str(d) for d in DIMS])
    axd.set_xlabel("dimensions"); axd.set_ylabel("ROC AUC, all anomalies"); axd.legend(fontsize=8)
    mo.vstack([mo.md("**ROC AUC over all three kinds**"), mo.ui.table(rows, selection=None), figd,
               mo.md("**By kind of anomaly**"), mo.ui.table(detail, selection=None, page_size=20)])
    return


@app.cell
def _(N_TRAIN, by_dim, mo):
    if N_TRAIN == 200_000:
        r2, r5 = by_dim[2][0], by_dim[5][0]
        assert r2["rp"]["all"] > 0.95, r2
        assert r2["rp"]["ring_hole"] > r2["k-means k=3"]["ring_hole"] + 0.5, r2
        best_other5 = max(v["all"] for m, v in r5.items() if m != "rp")
        assert r5["rp"]["all"] > best_other5 + 0.1, r5
        assert by_dim[50][0]["rp"]["all"] < 0.7, by_dim[50][0]
    mo.md(r"""
    Up to about 10 dimensions rp is the best of the three here. It finds the ring hole, which k-means with
    k = 3 scores worse than chance because a centroid sits in the hole, and it finds points near the tight
    blob, because its density adapts to each region where k-means uses one distance scale everywhere. It needs
    no k: LOO-CV chooses the size of the histogram.

    From 20 dimensions on, every method is close to chance overall, and rp falls behind on the ring hole. A
    split halves one side of a box, and in the unit cube the splits go round the dimensions in turn, so at
    depth $D$ each dimension is cut about $D/d$ times: about twice at $d = 50$ and the depth limit of 127.
    Most of those cuts fall on noise columns. A histogram also needs a number of points that grows
    exponentially with the dimension, and LOO-CV chooses a coarse tree when there are too few. The one extreme
    coordinate is the exception: a single large coordinate moves the distance to a centroid a long way, so
    k-means finds it in any dimension.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## PCA first, at 50 dimensions

    Project the 50 columns onto their first $k$ principal components and run rp on those. Anomalies whose
    difference lies in the dropped directions are invisible after the projection, so the squared
    reconstruction error, the distance of a point from the PCA subspace, is scored as well. The combined score
    takes, for each point, the larger of its two ranks: a point is flagged if either view finds it odd. The
    baselines get the same components.

    DuckDB has no eigendecomposition, so the components are fitted outside SQL (here scikit-learn), but the
    projection and the residual are dot products, and the cell below computes them in SQL from a table of
    components and checks them against scikit-learn.
    """)
    return


@app.cell
def _(N_TRAIN, PCA, con, dataset, mo, np, pa):
    tr50, te50, kind50 = dataset(50, N_TRAIN)

    def pca_sql(train, test, k):
        """Fit PCA in Python, then project and take the residual in SQL; return both, and the sklearn PCA."""
        p = PCA(k, random_state=0).fit(train)
        con.execute("CREATE OR REPLACE TABLE pca AS SELECT $1::DOUBLE[] AS mean, $2::DOUBLE[][] AS comps",
                    [p.mean_.tolist(), p.components_.tolist()])

        def project(points, name):
            con.register(name, pa.table({"i": np.arange(len(points)), "x": list(points)}))
            rows = con.execute(f"""
                WITH c AS (
                  SELECT i, list_transform(x, lambda v, j: v - mean[j]) AS xc, comps
                  FROM {name}, pca)
                SELECT list_transform(comps, lambda w: list_inner_product(xc, w)) AS z,
                       list_inner_product(xc, xc)
                         - list_sum(list_transform(comps, lambda w: list_inner_product(xc, w) ^ 2)) AS resid
                FROM c ORDER BY i""").fetchall()
            return np.array([r[0] for r in rows]), np.array([r[1] for r in rows])

        z_tr, _ = project(train, "pca_train")
        z_te, resid = project(test, "pca_test")
        assert np.allclose(z_te, p.transform(test), atol=1e-9), "SQL projection differs from sklearn"
        ref = ((test - p.inverse_transform(p.transform(test))) ** 2).sum(1)
        assert np.allclose(resid, ref, atol=1e-9), "SQL residual differs from sklearn"
        return z_tr, z_te, resid, p

    mo.md("`pca_sql` is defined; it asserts that the SQL projection and residual equal scikit-learn's.")
    return kind50, pca_sql, te50, tr50


@app.cell
def _(mo):
    mo.md(r"""
    The projection in SQL, given a table `pca(mean DOUBLE[], comps DOUBLE[][])` with orthonormal components:

    ```sql
    WITH c AS (SELECT id, list_transform(x, lambda v, j: v - mean[j]) AS xc, comps FROM points, pca)
    SELECT id,
           list_transform(comps, lambda w: list_inner_product(xc, w)) AS z,          -- the k coordinates
           list_inner_product(xc, xc)
             - list_sum(list_transform(comps, lambda w: list_inner_product(xc, w) ^ 2)) AS resid
    FROM c;
    ```

    `z` is then scaled into the unit cube with the training range and goes to `rp_histogram`, as in the recipe.
    """)
    return


@app.cell
def _(
    IsolationForest,
    KMeans,
    anomaly_score,
    aucs,
    kind50,
    np,
    pca_sql,
    rankdata,
    rp_density_scores,
    te50,
    tr50,
):
    def with_pca(k):
        z_tr, z_te, resid, p = pca_sql(tr50, te50, k)
        lo, hi = z_tr.min(0) - 1e-9, z_tr.max(0) + 1e-9
        s_tr, s_te = (z_tr - lo) / (hi - lo), (z_te - lo) / (hi - lo)
        dens, leaves = rp_density_scores(s_tr, s_te)
        rp_s = anomaly_score(dens)
        km = KMeans(20, n_init=3, random_state=0).fit(s_tr).transform(s_te).min(1)
        iso = -IsolationForest(n_estimators=200, random_state=0).fit(s_tr).score_samples(s_te)
        res = {"rp on the components": aucs(kind50, rp_s),
               "k-means k=20 on the components": aucs(kind50, km),
               "Isolation Forest on the components": aucs(kind50, iso),
               "PCA residual alone": aucs(kind50, resid),
               "rp + residual (larger rank)": aucs(kind50, np.maximum(rankdata(rp_s), rankdata(resid)))}
        return res, leaves, p.explained_variance_ratio_.sum()

    PCS = [2, 5, 10]
    by_k = {k: with_pca(k) for k in PCS}
    return PCS, by_k


@app.cell
def _(KINDS, N_TRAIN, PCS, by_dim, by_k, mo):
    prows = [{"features": "the 50 columns", "method": "rp", "explained variance": 1.0,
              **{kk: round(by_dim[50][0]["rp"][kk], 3) for kk in [*KINDS, "all"]}}]
    for _k in PCS:
        _res, _leaves, _ev = by_k[_k]
        prows += [{"features": f"{_k} components", "method": m, "explained variance": round(_ev, 3),
                   **{kk: round(v[kk], 3) for kk in [*KINDS, "all"]}} for m, v in _res.items()]
    if N_TRAIN == 200_000:
        raw = by_dim[50][0]["rp"]["all"]
        two = by_k[2][0]
        assert two["rp on the components"]["ring_hole"] > 0.95, two
        assert two["rp + residual (larger rank)"]["all"] > raw + 0.2, (two, raw)
        assert two["rp + residual (larger rank)"]["one_extreme_coord"] > 0.75, two
    mo.vstack([
        mo.md("**ROC AUC at 50 dimensions, with PCA first**"),
        mo.ui.table(prows, selection=None, page_size=20),
        mo.md(r"""
    On 2 to 5 components rp finds the ring hole and the points near the tight blob almost perfectly again,
    where k-means and Isolation Forest on 5 components are near chance on both. The points with one extreme
    coordinate disappear in the projection; the residual finds them. Together, rp on 2 components and the
    residual reach about 0.93 overall, against 0.57 for rp on the 50 columns.

    More components did worse: at 10, half the splits go to noise directions again. Choose $k$ for the
    structure, not for the explained variance: 2 components explain only 18% of the variance here and work
    best. That PCA found the structure at all is a property of this data, whose structured columns have the
    largest variance. In real data the interesting structure can lie in low-variance directions, which PCA
    discards; try a few values of $k$ on known or planted anomalies before relying on one.
    """),
    ])
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Real data: 14 ODDS datasets

    The test data above is synthetic. This section runs the same methods on 14 datasets from
    [ODDS](https://odds.cs.stonybrook.edu/), the Outlier Detection DataSets collection, in the form
    [ADBench](https://github.com/Minqi824/ADBench) packages them: a matrix `X` and labels `y`, where 1 marks an
    anomaly. They have 3 to 166 columns, 351 to 567,498 rows, and 0.03% to 36% anomalies.
    `scripts/fetch_odds.sh` downloads them from a pinned ADBench commit and checks each file's SHA-256;
    without them this section is skipped.

    Each dataset is scored in two ways. **Unsupervised**: every method is fitted on all rows, anomalies
    included, and scores the same rows, without the labels; this is ADBench's and ODDS's usual protocol.
    **Clean training**: every method is fitted on 70% of the normal rows and scores the other 30% and all the
    anomalies, which is how the recipe above uses rp; the AUC is the mean over three random splits. Columns
    are min-max scaled with the training rows' range. rp on 5 principal components plus the reconstruction
    error, as in the PCA section, is run for the datasets with more than 10 columns.
    """)
    return


@app.cell
def _(mo, np, os):
    odds_dir = os.environ.get("RP_ODDS_DIR", "notebooks/data/odds")
    ODDS = ["2_annthyroid", "6_cardio", "10_cover", "16_http", "18_Ionosphere", "23_mammography", "25_musk",
            "27_PageBlocks", "30_satellite", "31_satimage-2", "32_shuttle", "34_smtp", "38_thyroid", "44_Wilt"]
    odds_data = {}
    if all(os.path.exists(f"{odds_dir}/{_f}.npz") for _f in ODDS):
        for _f in ODDS:
            with np.load(f"{odds_dir}/{_f}.npz", allow_pickle=False) as _z:
                odds_data[_f.split("_", 1)[1]] = (_z["X"].astype(float), _z["y"].astype(int))
        odds_note = mo.ui.table(
            [{"dataset": k, "rows": len(X), "columns": X.shape[1], "anomalies": f"{y.mean():.2%}"}
             for k, (X, y) in odds_data.items()], selection=None, page_size=20)
    else:
        odds_note = mo.md(f"The datasets are not in `{odds_dir}`, so this section is skipped. "
                          "`scripts/fetch_odds.sh` downloads them, or set `RP_ODDS_DIR`.")
    odds_note
    return (odds_data,)


@app.cell
def _(
    IsolationForest,
    KMeans,
    PCA,
    anomaly_score,
    np,
    odds_data,
    rankdata,
    roc_auc_score,
    rp_density_scores,
    rp_ensemble_scores,
):
    def fit_and_score(T, S):
        """Each method fitted on T and scoring S; T and S in the units of the data."""
        lo, hi = T.min(0), T.max(0)
        span = np.where(hi > lo, hi - lo, 1.0)  # a constant column becomes 0
        Tu, Su = (T - lo) / span, (S - lo) / span
        out = {"rp": anomaly_score(rp_density_scores(Tu, Su)[0])}
        out["rp ensemble"] = rp_ensemble_scores(Tu, Su)
        if T.shape[1] > 10:
            pc = PCA(5, random_state=0).fit(Tu)
            ztr, zte = pc.transform(Tu), pc.transform(Su)
            zlo, zhi = ztr.min(0), ztr.max(0)
            dens = rp_density_scores((ztr - zlo) / (zhi - zlo), (zte - zlo) / (zhi - zlo))[0]
            resid = ((Su - pc.inverse_transform(zte)) ** 2).sum(1)
            out["rp, 5 PCs + residual"] = np.maximum(rankdata(anomaly_score(dens)), rankdata(resid))
        out["k-means k=20"] = KMeans(20, n_init=3, random_state=0).fit(Tu).transform(Su).min(1)
        out["Isolation Forest"] = -IsolationForest(n_estimators=200, random_state=0).fit(Tu).score_samples(Su)
        return out

    def unsupervised(X, y):
        return {m: roc_auc_score(y, s) for m, s in fit_and_score(X, X).items()}

    def clean_training(X, y, splits=3):
        res = []
        for seed in range(splits):
            normal_rows = np.random.default_rng(seed).permutation(np.flatnonzero(y == 0))
            cut = int(0.7 * len(normal_rows))
            test_rows = np.r_[normal_rows[cut:], np.flatnonzero(y == 1)]
            res.append({m: roc_auc_score(y[test_rows], s)
                        for m, s in fit_and_score(X[normal_rows[:cut]], X[test_rows]).items()})
        return {m: float(np.mean([r[m] for r in res])) for m in res[0]}

    odds_results = {name: {"unsupervised": unsupervised(X, y), "clean training": clean_training(X, y)}
                    for name, (X, y) in odds_data.items()}
    return (odds_results,)


@app.cell
def _(mo, np, odds_data, odds_results):
    def odds_table(protocol):
        methods = ["rp", "rp ensemble", "rp, 5 PCs + residual", "k-means k=20", "Isolation Forest"]
        per = {name: r[protocol] for name, r in odds_results.items()}
        rows = [{"dataset": name, "columns": odds_data[name][0].shape[1],
                 **{m: round(a[m], 3) if m in a else "" for m in methods}} for name, a in per.items()]
        common = ["rp", "rp ensemble", "k-means k=20", "Isolation Forest"]  # the methods run on every dataset
        rows.append({"dataset": "mean", "columns": "", "rp, 5 PCs + residual": "",
                     **{m: round(float(np.mean([a[m] for a in per.values()])), 3) for m in common}})
        rows.append({"dataset": "best on", "columns": "", "rp, 5 PCs + residual": "",
                     **{m: f"{sum(a[m] == max(a[c] for c in common) for a in per.values())} of {len(per)}"
                        for m in common}})
        return rows

    if odds_results:
        odds_view = mo.vstack([
            mo.md("**ROC AUC, unsupervised (fitted on all rows)**"),
            mo.ui.table(odds_table("unsupervised"), selection=None, page_size=20),
            mo.md("**ROC AUC, clean training (fitted on 70% of the normal rows; mean of 3 splits)**"),
            mo.ui.table(odds_table("clean training"), selection=None, page_size=20),
        ])
    else:
        odds_view = mo.md("")
    odds_view
    return


@app.cell
def _(mo, np, odds_results):
    if odds_results:
        def mean_auc(protocol, method, names=None):
            names = names or list(odds_results)
            return float(np.mean([odds_results[n][protocol][method] for n in names]))

        wide = [n for n, r in odds_results.items() if "rp, 5 PCs + residual" in r["unsupervised"]]
        http = odds_results["http"]
        assert http["unsupervised"]["rp"] < 0.2 and http["clean training"]["rp"] > 0.95, http
        assert mean_auc("clean training", "rp") > mean_auc("unsupervised", "rp") + 0.15
        assert mean_auc("unsupervised", "Isolation Forest") > mean_auc("unsupervised", "rp") + 0.1
        assert abs(mean_auc("clean training", "rp") - mean_auc("clean training", "Isolation Forest")) < 0.05
        # the ensemble: most of the unsupervised gap closed, http among it, and nothing lost with clean training
        assert mean_auc("unsupervised", "rp ensemble") > mean_auc("unsupervised", "rp") + 0.15
        assert abs(mean_auc("unsupervised", "rp ensemble") - mean_auc("unsupervised", "Isolation Forest")) < 0.03
        assert http["unsupervised"]["rp ensemble"] > 0.95, http
        assert mean_auc("clean training", "rp ensemble") > mean_auc("clean training", "rp") - 0.01
        ens_gap = mean_auc("unsupervised", "rp ensemble") - mean_auc("unsupervised", "Isolation Forest")
        assert mean_auc("unsupervised", "rp, 5 PCs + residual", wide) > mean_auc("unsupervised", "rp", wide) + 0.1
        odds_text = mo.md(rf"""
    On real data one rp histogram is not the best method in general. Fitted on all rows, it averages
    {mean_auc("unsupervised", "rp"):.2f} against {mean_auc("unsupervised", "Isolation Forest"):.2f} for
    Isolation Forest. A histogram counts whatever is in the training rows, and where the anomalies come in
    groups of near or exact copies they form dense leaves of their own: the attacks in http are an example,
    and rp scores them as the most normal rows there (AUC {http["unsupervised"]["rp"]:.3f}). Isolation Forest
    builds each tree on a sample of 256 rows, so a group of copies is small in every tree and its points are
    still separated from the rest after few splits.

    An ensemble of small rp histograms takes the same way out. Each of 50 histograms is fitted on 256 rows
    drawn at random (or all the rows, where there are fewer), with a fixed depth limit of 20, its box shifted
    at random and its columns in a random order, and the score is the mean of $-\ln$ density over the 50 (the
    cell defining `rp_ensemble_scores` says why each part is needed). Fitted on all rows it averages
    {mean_auc("unsupervised", "rp ensemble"):.3f}, against {mean_auc("unsupervised", "rp"):.3f} for one
    histogram and {mean_auc("unsupervised", "Isolation Forest"):.3f} for Isolation Forest, and on http it
    scores {http["unsupervised"]["rp ensemble"]:.3f}. That is one random seed, and between seeds the ensemble's
    mean moves by about 0.005, so on these datasets the ensemble is {"level with" if abs(ens_gap) < 0.01 else
    ("behind" if ens_gap < 0 else "ahead of")} Isolation Forest.
    It relies on the sampling as Isolation Forest does: a group of copies that is more than about 1/256 of the
    rows still has several members in every sample and forms a dense leaf.

    Fitted on clean rows, rp's mean is {mean_auc("clean training", "rp"):.2f} (the ensemble's
    {mean_auc("clean training", "rp ensemble"):.2f}), k-means'
    {mean_auc("clean training", "k-means k=20"):.2f} and Isolation Forest's
    {mean_auc("clean training", "Isolation Forest"):.2f}, and each method is the best on some of the datasets.
    On http rp goes from {http["unsupervised"]["rp"]:.3f} to {http["clean training"]["rp"]:.3f}. For the
    {len(wide)} datasets with more than 10 columns, 5 principal components and the reconstruction error raise
    rp's mean from {mean_auc("unsupervised", "rp", wide):.2f} to
    {mean_auc("unsupervised", "rp, 5 PCs + residual", wide):.2f} unsupervised, and from
    {mean_auc("clean training", "rp", wide):.2f} to {mean_auc("clean training", "rp, 5 PCs + residual", wide):.2f}
    with clean training.

    So the recipe's first step matters: fit on rows known to be normal; then one histogram keeps rp's other
    strengths, the ones in the rest of this notebook and the docs: it runs in SQL over data of any size, its
    models merge exactly across partitions, and its densities can be read and checked leaf by leaf. When no
    clean rows are available, use the ensemble or Isolation Forest. The ensemble still runs in SQL, but its
    models have different boxes and no cells, so they do not merge, and a row in an empty region is scored
    from the size of that region, not from a leaf.
    """)
    else:
        odds_text = mo.md("")
    odds_text
    return


if __name__ == "__main__":
    app.run()
