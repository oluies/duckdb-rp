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

    return anomaly_score, aucs, rp_density_scores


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
    The whole notebook takes about half a minute on a laptop.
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


if __name__ == "__main__":
    app.run()
