"""Full-size runs of four SparkDensityTree-examples notebooks on rp, with the MDE of sparkdensitytree_examples.py.

uniform-mde at 10^8 points (d = 1, 10, 100, 1000), Uniform10D-1TB (8.75e9 training and 3.75e9 validation points),
Uniform2D-1TB and 2D-LineMixtures-1TB (4.375e10 and 1.875e10 points each), with the notebooks' settings. The points
are generated in SQL as a function of (row, coordinate, seed), so every pass sees the same points and none is
stored. They stream into the rp_histogram aggregate for D <= 63 (a dense array of counters for D <= 26, flat tables
merged in parallel for deeper D), and into rp_histogram_stream beyond.

Usage (make examples_fullsize runs them all, about 1 h 15 min on 18 threads):
  uv run --python 3.15 --with duckdb==2.0.1 --with numpy --with pyarrow python -I \
      notebooks/sparkdensitytree_fullsize.py EXTENSION \\
      {umde D N | utb D N_TRAIN N_VAL DEPTH | cross2d N_TRAIN N_VAL DEPTH}
Each run adds its results to notebooks/data/sparkdensitytree-examples/fullsize_results.json, or to the file named
by RP_FULLSIZE_RESULTS.

--no-cells (after the arguments) builds the training histogram with keep_cells := false. The chosen states are then
validated as trees (rp_leaf_list), not against the cells, and the tree at twice the count limit comes from a second
count of the points (uniform-mde only: in the 1 TB runs that would double the longest stage).
"""
import ast, sys, time, math, heapq, json, os, platform
from pathlib import Path
from dataclasses import dataclass
import duckdb, numpy as np, pyarrow as pa

def notebook_functions(path):
    """The body of the notebook cell that defines get_mde, run as plain Python."""
    tree = ast.parse(open(path).read())
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and any(isinstance(n, ast.FunctionDef) and n.name == "get_mde" for n in node.body):
            body = [n for n in node.body if not isinstance(n, ast.Return)]
            ns = dict(dataclass=dataclass, heapq=heapq, math=math, np=np, pa=pa, time=time)
            exec(compile(ast.Module(body=body, type_ignores=[]), path, "exec"), ns)
            return ns
    raise SystemExit("cell not found")

DENSE_MAX_DEPTH = 26  # rp::CellCounts::kDenseMaxDepth
AGGREGATE_MAX_DEPTH = 63  # labels that fit 64 bits: rp_histogram's flat tables, merged in parallel

def blocks(con, n):
    """A stored table of row blocks, scanned in parallel (range() is a single-threaded source): about 4e6 rows,
    each expanded to k consecutive point indices. Returns (table, k)."""
    k = max(1, n // 4_000_000)
    tbl = f"blocks_{n}"
    con.execute(f"CREATE TABLE IF NOT EXISTS {tbl} AS SELECT b FROM range({-(-n // k)}) t(b)")
    con.execute("CHECKPOINT")  # committed: rp_histogram_stream runs its query on a connection of its own
    return tbl, k

def gen(con, n, d, seed):
    """A query of n points uniform on [0,1)^d, the same in every pass: 53 bits of the hash of one integer,
    seed * 2^48 + i * 2^10 + j, per coordinate. (DuckDB's hash(i, j, seed) combines its arguments too weakly:
    coordinate i of two seeds correlates at 0.59.) Needs n < 2^38 and d <= 1024."""
    assert n < 2**38 and d <= 1024
    tbl, k = blocks(con, n)
    x = (f"list_transform(range({d}), lambda j: (hash(({seed}::UBIGINT << 48) | (i::UBIGINT << 10) | j::UBIGINT) >> 11)"
         f"::DOUBLE * {2.0**-53})")
    return f"SELECT {x} AS x FROM (SELECT b * {k} + unnest(range({k})) AS i FROM {tbl}) WHERE i < {n}"

CROSS_LO = [-10.846939645598203, -10.971361727253308]  # the notebook's root box, the hull of its data
CROSS_HI = [11.196485984824712, 11.304246038506797]

def cross2d():
    """The 2D crossed_mixture: two lines of 10 unit Gaussians, Beta(0.25, 0.25) weights. Returns (means, weights)."""
    t = (0.5 + np.arange(10)) / 10
    w = t ** -0.75 * (1 - t) ** -0.75
    w /= w.sum()
    line = lambda s, e: np.array(s, float) + np.outer(t, np.array(e, float) - np.array(s, float))
    return np.vstack([line([-5, -5], [5, 5]), line([-5, 5], [5, -5])]), np.concatenate([w, w]) / 2

def gen_cross(con, n, d, seed):
    """n points of the 2D crossed mixture. A hashed uniform u0 picks the component c (0..19: line 1, then line 2) by
    comparison with the cumulative weights; two more give a Box-Muller normal. Component c's mean is
    (-4.5 + c % 10, -4.5 + c % 10) on line 1 and (-4.5 + c % 10, 4.5 - c % 10) on line 2. Plain arithmetic: a
    list_filter lambda and list lookups per row were 14 times slower."""
    assert n < 2**38
    _, weights = cross2d()
    tbl, k = blocks(con, n)
    u = lambda c: f"(((hash(({seed}::UBIGINT << 48) | (i::UBIGINT << 10) | {c}::UBIGINT) >> 11)::DOUBLE + 0.5) * {2.0**-53})"
    comp = " + ".join(f"(u0 > {c!r})::INT" for c in np.cumsum(weights)[:-1].tolist())
    inner = f"SELECT i, {u(0)} AS u0 FROM (SELECT b * {k} + unnest(range({k})) AS i FROM {tbl}) WHERE i < {n}"
    mid = f"SELECT {comp} AS c, sqrt(-2 * ln({u(1)})) AS r, 2 * pi() * {u(2)} AS th FROM ({inner})"
    return (f"SELECT [-5 + (0.5 + c % 10) + r * cos(th), (CASE WHEN c < 10 THEN 1 ELSE -1 END) * (-5 + (0.5 + c % 10)) "
            f"+ r * sin(th)] AS x FROM ({mid})")

def cross_pdf(x):
    means, weights = cross2d()
    sq = ((x[:, None, :] - means[None]) ** 2).sum(2)
    return (weights * np.exp(-0.5 * sq) / (2 * math.pi)).sum(1)

def cross_sample(rng, n):
    means, weights = cross2d()
    c = rng.choice(len(weights), size=n, p=weights)
    return rng.standard_normal((n, 2)) + means[c]

def tree_at(F):
    """The notebook's histogram_at for a finest histogram without cells: rp_leaf_list validates the state's leaves (in
    order, no overlap, counts summing to n) and recomputes their depth, volume and density."""
    def histogram_at(con, step, n, depth, table):
        F["candidates"](con, [step], n)
        con.execute(f"""
            CREATE OR REPLACE TABLE {table} AS
            SELECT struct_update(h, leaves := rp_leaf_list(struct_update(h, leaves := (
                SELECT list({{'label': label, 'depth': depth::INTEGER, 'count': cnt::BIGINT, 'volume': volume,
                              'density': density}} ORDER BY label << ({depth} - depth)::UHUGEINT)
                FROM cand)))) AS h
            FROM finest
        """)
    return histogram_at

def run(con, F, name, d, n_train, n_val, depth, limit, k=10, log=print, lo=None, hi=None, make=None, pdf=None, sampler=None,
        keep_cells=True, recount=True):
    prof = F["Profile"]()
    lo, hi = lo or [0.0] * d, hi or [1.0] * d
    make = make or gen
    box = f"{lo}::DOUBLE[], {hi}::DOUBLE[]"
    t0 = time.perf_counter()
    log(f"== {name}: d {d}, train {n_train:.3g}, validation {n_val:.3g}, depth {depth}, count limit {limit}")
    # D <= 63: the rp_histogram aggregate (a dense array of 2^D counters for D <= 26; deeper, flat tables merged
    # in parallel at finalize); beyond: rp_histogram_stream, which counts with DuckDB's GROUP BY and can spill
    dense = depth <= AGGREGATE_MAX_DEPTH
    tree_only = "" if keep_cells else ", keep_cells := false"
    histogram_at = F["histogram_at"] if keep_cells else tree_at(F)
    how = "dense array" if depth <= DENSE_MAX_DEPTH else "flat tables"
    finest_stage = f"finest: {f'rp_histogram ({how})' if dense else 'rp_histogram_stream'} over generated points"
    val_stage = f"validation: {f'rp_histogram cells ({how})' if dense else 'rp_cell + GROUP BY'} over generated points"
    with prof(finest_stage):
        q = make(con, n_train, d, 1)
        if dense:
            con.execute(f"CREATE OR REPLACE TABLE finest AS SELECT rp_histogram(x, {box}, {depth}, threshold := {limit}{tree_only}) AS h FROM ({q})")
        else:
            con.execute(f"CREATE OR REPLACE TABLE finest AS SELECT h FROM rp_histogram_stream($${q}$$, {box}, {depth}, threshold := {limit}{tree_only})")
    n_in, skipped, cells, finest_leaves = con.execute("SELECT h.n, h.n_skipped, len(h.cells), len(h.leaves) FROM finest").fetchone()
    log(f"   finest: {finest_leaves:,} leaves, {'no' if cells is None else f'{cells:,}'} cells, n {n_in:,}, skipped {skipped:,}  [{prof.seconds[finest_stage]:.1f} s]")
    with prof(val_stage):
        qv = make(con, n_val, d, 2)
        if dense:  # a histogram's cells are the validation points' (depth-D label, count) pairs
            con.execute(f"CREATE OR REPLACE TABLE vcell AS SELECT c.label, c.count AS n FROM "
                        f"(SELECT unnest(rp_histogram(x, {box}, {depth}).cells) AS c FROM ({qv}))")
        else:
            con.execute(f"CREATE OR REPLACE TABLE vcell AS SELECT rp_cell(x, {box}, {depth}) AS label, count(*) AS n "
                        f"FROM ({qv}) WHERE rp_cell(x, {box}, {depth}) IS NOT NULL GROUP BY 1")
    log(f"   validation cells: {con.execute('SELECT count(*) FROM vcell').fetchone()[0]:,}  [{prof.seconds[val_stage]:.1f} s]")

    lo_s, hi_s, cnt, rank = F["finest_nodes"](con, prof)
    curve = F["leaf_curve"](lo_s, hi_s, 0)
    last = int(rank.max()) + 1 if (rank >= 0).any() else 0
    if keep_cells or recount:
        with prof("check: path state vs rp's tree at 2c"):
            histogram_at(con, int((rank >= 0)[cnt <= 2 * limit].sum()), n_in, depth, "derived")
            if keep_cells:
                con.execute(f"CREATE OR REPLACE TABLE seb2 AS SELECT rp_from_blob(rp_merge_states(rp_to_blob(struct_update(h, threshold := {2 * limit}::DOUBLE)), NULL)) AS h FROM finest")
            elif dense:
                con.execute(f"CREATE OR REPLACE TABLE seb2 AS SELECT rp_histogram(x, {box}, {depth}, threshold := {2 * limit}{tree_only}) AS h FROM ({q})")
            else:
                con.execute(f"CREATE OR REPLACE TABLE seb2 AS SELECT h FROM rp_histogram_stream($${q}$$, {box}, {depth}, threshold := {2 * limit}{tree_only})")
            same = "SELECT label, count FROM rp_leaves((SELECT h FROM {}))"
            assert con.execute(f"({same.format('derived')}) EXCEPT ({same.format('seb2')})").fetchall() == []
            assert con.execute(f"({same.format('seb2')}) EXCEPT ({same.format('derived')})").fetchall() == []
    trace = []
    best, warned = F["get_mde"](con, curve, k, depth, n_in, last, trace.append, prof)
    for t in trace:
        log("     " + t)
    histogram_at(con, best, n_in, depth, "mde")
    with prof("LOO-CV: rp_select"):
        con.execute("CREATE OR REPLACE TABLE loocv AS SELECT rp_select(h) AS h FROM finest")
    out = {"name": name, "d": d, "n_train": n_train, "n_val": n_val, "depth": depth, "limit": limit,
           "finest": finest_leaves, "cells": cells, "keep_cells": keep_cells, "warned": warned, "trace": trace, "skipped": skipped,
           "counting": f"rp_histogram ({how})" if dense else "rp_histogram_stream"}
    for t in ("finest", "mde", "loocv"):
        leaves, err_w, vol, err_u = con.execute(
            f"SELECT count(*), sum(volume * abs(density - 1)), sum(volume), sum(abs(density - 1)) FROM rp_leaves((SELECT h FROM {t}))").fetchone()
        out[t] = {"leaves": leaves, "l1": err_w + (1 - vol), "sum_abs": err_u}
        if pdf is not None:  # not uniform: 2 E_f[(1 - fhat(X)/f(X))_+] on 2e5 fresh points
            x = sampler(np.random.default_rng(99), 200_000)
            tbl_mc = pa.table({"x": pa.FixedSizeListArray.from_arrays(pa.array(x.ravel()), d)})  # noqa: F841
            con.execute("CREATE OR REPLACE TABLE mc AS SELECT x::DOUBLE[] AS x FROM tbl_mc")
            fhat = con.execute(f"SELECT rp_density((SELECT h FROM {t}), x) AS f FROM mc ORDER BY rowid").fetchnumpy()["f"]
            out[t] = {"leaves": leaves, "l1": float(2 * np.maximum(1 - fhat / pdf(x), 0).mean()), "sum_abs": None}
    out["profile"] = prof.seconds
    out["total"] = time.perf_counter() - t0
    log(f"   MDE {out['mde']['leaves']} leaves (L1 {out['mde']['l1']:.3g}); "
        f"LOO-CV {out['loocv']['leaves']} leaves (L1 {out['loocv']['l1']:.3g}); finest L1 {out['finest']['l1']:.3g}; total {out['total']:.0f} s")
    for s, v in prof.seconds.items():
        log(f"     {v:8.1f} s  {s}")
    return out

HERE = Path(__file__).resolve().parent
RESULTS = Path(os.environ.get("RP_FULLSIZE_RESULTS", HERE / "data" / "sparkdensitytree-examples" / "fullsize_results.json"))
WORK = HERE.parent / "build" / "fullsize"

if __name__ == "__main__":
    keep_cells = "--no-cells" not in sys.argv
    ext, mode, *args = (a for a in sys.argv[1:] if a != "--no-cells")
    F = notebook_functions(HERE / "sparkdensitytree_examples.py")
    WORK.mkdir(parents=True, exist_ok=True)
    db = WORK / "work.db"
    for f in (db, Path(str(db) + ".wal")):
        f.unlink(missing_ok=True)
    con = duckdb.connect(str(db), config={"allow_unsigned_extensions": "true", "temp_directory": str(WORK / "spill")})
    con.execute(f"LOAD '{ext}'")
    log = lambda s: print(s, flush=True)
    if mode == "umde":   # uniform-mde: [0,1]^d, depth from volume 1/n^2, count limit 6500, n/5 test points
        d, n = int(args[0]), int(float(args[1]))
        depth = math.ceil(math.log2(float(n) ** 2))
        key, res = f"uniform-mde d={d} n={n:.0e}", run(con, F, f"uniform-mde d={d} n={n:.0e}", d, n, n // 5, depth, 6500, log=log, keep_cells=keep_cells)
    elif mode == "cross2d":  # 2D-LineMixtures-1TB: N_TRAIN N_VAL DEPTH, count limit 1e5, the notebook's root box
        n_train, n_val, depth = int(float(args[0])), int(float(args[1])), int(args[2])
        key = "2D-LineMixtures-1TB"
        res = run(con, F, f"{key} n={n_train:.3g}", 2, n_train, n_val, depth, 100_000, log=log,
                  lo=CROSS_LO, hi=CROSS_HI, make=gen_cross, pdf=cross_pdf, sampler=cross_sample, keep_cells=keep_cells, recount=False)
    else:                # Uniform{D}D-1TB: count limit 1e5, depth given (any depth from their tree's on gives the same tree)
        d, n_train, n_val, depth = int(args[0]), int(float(args[1])), int(float(args[2])), int(args[3])
        key = f"Uniform{d}D-1TB"
        res = run(con, F, f"{key} n={n_train:.3g}", d, n_train, n_val, depth, 100_000, log=log, keep_cells=keep_cells, recount=False)
    res["threads"] = con.execute("SELECT current_setting('threads')").fetchone()[0]
    import resource
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # bytes on macOS, KiB on Linux
    res["peak_rss_gb"] = round(rss / 1e9 if platform.system() == "Darwin" else rss * 1024 / 1e9, 1)
    res["machine"] = f"{platform.system()} {platform.machine()}, {os.cpu_count()} cores"
    all_results = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
    all_results[key] = res
    RESULTS.write_text(json.dumps(all_results, indent=1, default=float) + "\n")
