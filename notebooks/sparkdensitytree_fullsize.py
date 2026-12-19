"""Full-size runs of three SparkDensityTree-examples notebooks on rp, with the MDE of sparkdensitytree_examples.py.

uniform-mde at 10^8 points (d = 1, 10, 100, 1000), Uniform10D-1TB (8.75e9 training and 3.75e9 validation points)
and Uniform2D-1TB (4.375e10 and 1.875e10 points), with the notebooks' settings. The points are generated in SQL as
a function of (row, coordinate, seed), so every pass sees the same points and none is stored, and they stream into
rp_histogram_stream.

Usage (make examples_fullsize runs them all, about 53 minutes on 18 threads):
  uv run --python 3.15 --with duckdb==2.0.1 --with numpy --with pyarrow python -I \
      notebooks/sparkdensitytree_fullsize.py EXTENSION {umde D N | utb D N_TRAIN N_VAL DEPTH}
Each run adds its results to notebooks/data/sparkdensitytree-examples/fullsize_results.json.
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

def run(con, F, name, d, n_train, n_val, depth, limit, k=10, log=print):
    prof = F["Profile"]()
    lo, hi = [0.0] * d, [1.0] * d
    box = f"{lo}::DOUBLE[], {hi}::DOUBLE[]"
    t0 = time.perf_counter()
    log(f"== {name}: d {d}, train {n_train:.3g}, validation {n_val:.3g}, depth {depth}, count limit {limit}")
    with prof("finest: rp_histogram_stream over generated points"):
        q = gen(con, n_train, d, 1)
        con.execute(f"CREATE OR REPLACE TABLE finest AS SELECT h FROM rp_histogram_stream($${q}$$, {box}, {depth}, threshold := {limit})")
    n_in, cells, finest_leaves = con.execute("SELECT h.n, len(h.cells), len(h.leaves) FROM finest").fetchone()
    log(f"   finest: {finest_leaves:,} leaves, {cells:,} cells, n {n_in:,}  [{prof.seconds['finest: rp_histogram_stream over generated points']:.1f} s]")
    with prof("validation: rp_cell + GROUP BY over generated points"):
        con.execute(f"CREATE OR REPLACE TABLE vcell AS SELECT rp_cell(x, {box}, {depth}) AS label, count(*) AS n FROM ({gen(con, n_val, d, 2)}) GROUP BY 1")
    log(f"   validation cells: {con.execute('SELECT count(*) FROM vcell').fetchone()[0]:,}  [{prof.seconds['validation: rp_cell + GROUP BY over generated points']:.1f} s]")

    lo_s, hi_s, cnt, rank = F["finest_nodes"](con, prof)
    curve = F["leaf_curve"](lo_s, hi_s, 0)
    last = int(rank.max()) + 1 if (rank >= 0).any() else 0
    with prof("check: path state vs rp's tree at 2c"):
        F["histogram_at"](con, int((rank >= 0)[cnt <= 2 * limit].sum()), n_in, depth, "derived")
        con.execute(f"CREATE OR REPLACE TABLE seb2 AS SELECT rp_from_blob(rp_merge_states(rp_to_blob(struct_update(h, threshold := {2 * limit}::DOUBLE)), NULL)) AS h FROM finest")
        same = "SELECT label, count FROM rp_leaves((SELECT h FROM {}))"
        assert con.execute(f"({same.format('derived')}) EXCEPT ({same.format('seb2')})").fetchall() == []
        assert con.execute(f"({same.format('seb2')}) EXCEPT ({same.format('derived')})").fetchall() == []
    trace = []
    best, warned = F["get_mde"](con, curve, k, depth, n_in, last, trace.append, prof)
    for t in trace:
        log("     " + t)
    F["histogram_at"](con, best, n_in, depth, "mde")
    with prof("LOO-CV: rp_select"):
        con.execute("CREATE OR REPLACE TABLE loocv AS SELECT rp_select(h) AS h FROM finest")
    out = {"name": name, "d": d, "n_train": n_train, "n_val": n_val, "depth": depth, "limit": limit,
           "finest": finest_leaves, "cells": cells, "warned": warned, "trace": trace}
    for t in ("finest", "mde", "loocv"):
        leaves, err_w, vol, err_u = con.execute(
            f"SELECT count(*), sum(volume * abs(density - 1)), sum(volume), sum(abs(density - 1)) FROM rp_leaves((SELECT h FROM {t}))").fetchone()
        out[t] = {"leaves": leaves, "l1": err_w + (1 - vol), "sum_abs": err_u}
    out["profile"] = prof.seconds
    out["total"] = time.perf_counter() - t0
    log(f"   MDE {out['mde']['leaves']} leaves (L1 {out['mde']['l1']:.3g}, sum|f-1| {out['mde']['sum_abs']:.3g}); "
        f"LOO-CV {out['loocv']['leaves']} leaves (L1 {out['loocv']['l1']:.3g}); finest L1 {out['finest']['l1']:.3g}; total {out['total']:.0f} s")
    for s, v in prof.seconds.items():
        log(f"     {v:8.1f} s  {s}")
    return out

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "data" / "sparkdensitytree-examples" / "fullsize_results.json"
WORK = HERE.parent / "build" / "fullsize"

if __name__ == "__main__":
    ext, mode, *args = sys.argv[1:]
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
        key, res = f"uniform-mde d={d} n={n:.0e}", run(con, F, f"uniform-mde d={d} n={n:.0e}", d, n, n // 5, depth, 6500, log=log)
    else:                # Uniform{D}D-1TB: count limit 1e5, depth given (any depth from their tree's on gives the same tree)
        d, n_train, n_val, depth = int(args[0]), int(float(args[1])), int(float(args[2])), int(args[3])
        key = f"Uniform{d}D-1TB"
        res = run(con, F, f"{key} n={n_train:.3g}", d, n_train, n_val, depth, 100_000, log=log)
    res["threads"] = con.execute("SELECT current_setting('threads')").fetchone()[0]
    import resource
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # bytes on macOS, KiB on Linux
    res["peak_rss_gb"] = round(rss / 1e9 if platform.system() == "Darwin" else rss * 1024 / 1e9, 1)
    res["machine"] = f"{platform.system()} {platform.machine()}, {os.cpu_count()} cores"
    all_results = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
    all_results[key] = res
    RESULTS.write_text(json.dumps(all_results, indent=1, default=float) + "\n")
