"""make compare_reference: rp against the Scala/Spark reference on a fixed data set.

Checks out the reference at a pinned commit into build/reference (it is not part of this repository), runs
tools/reference/Compare.scala there with sbt, runs rp on the same points, and compares:

  - the SEB leaves (label, count), exactly: reference quickToLabeled + mergeLeavesHistogram vs rp_histogram;
  - the coarsening paths for the SEB and SPC priorities: n_leaves exactly, loglik and LOO-CV to 1e-9 relative.

RP_REFERENCE picks the reference: "sitd" (default), SparksInTheDark at c0a1837, the code the paper's examples
ran; or "sdt", SparkDensityTree v0.2.0, the same code with the 2026 fixes (CHANGES-2026.md there). With "sdt" a
third path is compared, the SEB path with the count alone as priority, which leaves ties to v0.2.0's own rule
(fix 7): the leftmost cherry first, as in rp (NOTES.md, Section 15). The other two paths pass that rule in the
priority, so they need no fixed tie rule in the reference.

With "sdt" rp_l1_distance is also compared (NOTES.md, Section 16) with v0.2.0's L1 evaluator on rp's histograms
(tools/reference/CompareL1.scala): exactly against the uniform density on the root box, to 1e-12, and by Monte Carlo
for pairs of histograms, within 4 standard errors.

Usage: uv run --python 3.15 --with duckdb==2.0.1 python -I tools/reference/compare.py EXTENSION
Needs git, sbt and a Java 17: JAVA_HOME_17, else JAVA_HOME, else Homebrew's openjdk@17.
"""

import csv
import math
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[2]
REFERENCES = {
    "sitd": ("https://github.com/gallenaxel/SparksInTheDark", "c0a1837379719b445de7d4bcde6f76e41123b8a6"),
    # the GitHub mirror of https://git.vake.works/lamastex/SparkDensityTree; v0.2.0, the head of both on 2026-12-28
    "sdt": ("https://github.com/lamastex/SparkDensityTree", "81bd27c29dfb50b881a90455d45f4f023797f42e"),
}
REFERENCE = os.environ.get("RP_REFERENCE", "sitd")
if REFERENCE not in REFERENCES:
    sys.exit(f"RP_REFERENCE must be one of {', '.join(REFERENCES)}, not {REFERENCE!r}")
REPO, COMMIT = REFERENCES[REFERENCE]
WORK = ROOT / "build" / ("reference" if REFERENCE == "sitd" else f"reference-{REFERENCE}")
HOMEBREW_JAVA_17 = "/opt/homebrew/opt/openjdk@17/libexec/openjdk.jdk/Contents/Home"
JAVA_HOME = os.environ.get("JAVA_HOME_17") or os.environ.get("JAVA_HOME") or HOMEBREW_JAVA_17

N, DEPTH, LIMIT = 3000, 16, 10
LO, HI = [0.0, 0.0], [1.0, 1.0]


@dataclass(frozen=True)
class Step:
    n_leaves: int
    loglik: float
    loocv: float


def uniform(k: int) -> str:
    """A uniform in (0, 1) from hash(i, k)."""
    return f"((hash(i, {k}) % 1000003) + 0.5) / 1000003.0"


def gauss(k: int) -> str:
    """A standard normal (Box-Muller) from the uniforms k and k + 1."""
    return f"sqrt(-2 * ln({uniform(k)})) * cos(2 * pi() * {uniform(k + 1)})"


def points_sql(n: int) -> str:
    """A 2D two-component mixture in the unit square, deterministic (hash-based), points inside the box only."""
    return f"""
        SELECT x FROM (
            SELECT [0.3 + 0.4 * (i % 2) + 0.1 * {gauss(0)}, 0.5 + 0.15 * {gauss(2)}] AS x FROM range({n * 2}) r(i))
        WHERE list_min(x) >= 0 AND list_max(x) <= 1 LIMIT {n}"""


def close(a: float, b: float, scale: float = 1.0) -> bool:
    """Equal to 1e-9 relative, or within 1e-12 of `scale`: a score that cancels to 0 along the path (the
    log-likelihood of an even split) is a sum of terms of size `scale`, exact only up to their rounding."""
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12 * scale)


def compare_paths(ours: list[Step], ref: list[Step]) -> list[str]:
    if len(ours) != len(ref):
        return [f"path length {len(ours)} vs reference {len(ref)}"]
    scale = max(abs(s.loglik) for s in ref)
    return [
        f"step {k}: {o} vs reference {r}"
        for k, (o, r) in enumerate(zip(ours, ref, strict=True))
        if o.n_leaves != r.n_leaves or not close(o.loglik, r.loglik, scale) or not close(o.loocv, r.loocv)
    ]


def leaf_differences(ours: list[tuple[int, int]], ref: list[tuple[int, int]]) -> list[str]:
    """The first differing (label, count) leaves, and any extra on either side."""
    pairs = [f"leaf {k}: {o} vs reference {r}" for k, (o, r) in enumerate(zip(ours, ref)) if o != r]
    extra = [f"{len(ours)} leaves vs reference {len(ref)}"] if len(ours) != len(ref) else []
    return [*pairs[:5], *extra]


def read_reference_path(path: Path) -> list[Step]:
    with path.open() as f:
        return [Step(int(r[2]), float(r[3]), float(r[4])) for r in csv.reader(f)]


def read_reference_leaves(path: Path) -> list[tuple[int, int]]:
    with path.open() as f:
        return [(int(r[0]), int(r[1])) for r in csv.reader(f)]


def checkout() -> Path:
    sitd = WORK / "sitd"
    if not (sitd / ".git").exists():
        subprocess.run(["git", "clone", "--quiet", REPO, str(sitd)], check=True)
    subprocess.run(["git", "-C", str(sitd), "checkout", "--quiet", COMMIT], check=True)
    # a checkout keeps compatible local edits: refuse a modified reference rather than compare against it
    changed = subprocess.run(
        ["git", "-C", str(sitd), "status", "--porcelain", "--untracked-files=no"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    if changed:
        sys.exit(f"the reference checkout in {sitd} has local changes; restore or delete it:\n{changed}")
    (WORK / "driver").mkdir(exist_ok=True)
    (WORK / "project").mkdir(exist_ok=True)
    shutil.copy(ROOT / "tools" / "reference" / "Compare.scala", WORK / "driver" / "Compare.scala")
    if REFERENCE == "sdt":  # uses l1mde.refined, which only v0.2.0 has
        shutil.copy(ROOT / "tools" / "reference" / "CompareL1.scala", WORK / "driver" / "CompareL1.scala")
    shutil.copy(ROOT / "tools" / "reference" / "build.sbt", WORK / "build.sbt")
    (WORK / "project" / "build.properties").write_text("sbt.version=1.9.2\n")
    return sitd


def run_reference(points: Path, out: Path) -> None:
    """Runs the reference. sbt splits runMain's arguments on spaces, so the paths are passed relative to WORK, the
    forked JVM's working directory (build.sbt): the repository's own path, which may hold spaces, never appears."""
    out.mkdir(exist_ok=True)
    main = " ".join(
        [
            "runMain co.wiklund.disthist.Compare",
            str(points.relative_to(WORK)),
            ",".join(map(str, LO)),
            ",".join(map(str, HI)),
        ]
        + [str(DEPTH), str(LIMIT), str(out.relative_to(WORK))]
    )
    if not (Path(JAVA_HOME) / "bin" / "java").exists():
        sys.exit(f"no Java at {JAVA_HOME}: set JAVA_HOME_17 to a Java 17 home")
    env = os.environ | {"JAVA_HOME": JAVA_HOME}
    subprocess.run(["sbt", "-batch", "-error", main], cwd=WORK, env=env, check=True)


L1_HISTOGRAMS = {  # name: (points, D, priority, threshold), all on the root box [0, 1]^2
    "seb": ("pts", 16, "seb", 10),
    "spc": ("pts", 16, "spc", 0.001),
    "deep": ("pts2", 40, "seb", 3),
    "coarse": ("pts2", 8, "seb", 50),
}
L1_PAIRS = [("seb", "spc"), ("seb", "deep"), ("deep", "coarse"), ("spc", "coarse")]
L1_DRAWS = 200_000


def compare_l1(con: duckdb.DuckDBPyConnection) -> list[str]:
    """rp_l1_distance against v0.2.0's L1 evaluator on rp's histograms (CompareL1.scala)."""
    con.execute(f"""CREATE TABLE pts2 AS SELECT [pow({uniform(10)}, 2), {uniform(11)}] AS x FROM range(5000) r(i)""")
    for name, (table, depth, prio, threshold) in L1_HISTOGRAMS.items():
        con.execute(f"""CREATE TABLE l1_{name} AS SELECT rp_histogram(x, {LO}, {HI}, {depth}, priority := '{prio}',
                        threshold := {threshold}) AS h FROM {table}""")
    con.execute(f"CREATE TABLE l1_uniform AS SELECT rp_histogram(x, {LO}, {HI}, 16, threshold := 1e18) AS h FROM pts")
    out = WORK / "out"
    with (out / "l1_leaves.csv").open("w") as leaves, (out / "l1_sizes.csv").open("w") as sizes:
        for name in L1_HISTOGRAMS:
            rows = con.execute(f"SELECT label, count FROM rp_leaves((SELECT h FROM l1_{name}))").fetchall()
            leaves.writelines(f"{name},{int(lab)},{c}\n" for lab, c in rows)
            sizes.write(f"{name},{con.execute(f'SELECT h.n FROM l1_{name}').fetchone()[0]}\n")
    main = " ".join(["runMain rpcheck.CompareL1", "out/l1_leaves.csv", "out/l1_sizes.csv", "0,0",
                     ",".join(f"{a}:{b}" for a, b in L1_PAIRS), str(L1_DRAWS), "out"])
    subprocess.run(["sbt", "-batch", "-error", main], cwd=WORK, env=os.environ | {"JAVA_HOME": JAVA_HOME}, check=True)

    def ours(a: str, b: str) -> float:
        return con.execute(f"SELECT rp_l1_distance(x.h, y.h) FROM l1_{a} x, l1_{b} y").fetchone()[0]

    problems = []
    with (out / "exact.csv").open() as f:
        for name, value in csv.reader(f):
            mine = ours(name, "uniform")
            print(f"  L1 against the uniform: {name}: rp {mine:.15f}, v0.2.0 {float(value):.15f}")
            if not math.isclose(mine, float(value), rel_tol=1e-12, abs_tol=1e-12):
                problems.append(f"L1 {name} against the uniform: rp {mine!r}, v0.2.0 {value}")
    with (out / "mc.csv").open() as f:
        for a, b, value, stderr in csv.reader(f):
            mine, est, se = ours(a, b), float(value), float(stderr)
            finite = all(map(math.isfinite, (mine, est, se)))  # NaN compares false: it must not pass the tolerance
            z = f"{(mine - est) / se:+.2f} SE" if finite and se > 0 else "no standard error"
            print(f"  L1 {a}, {b}: rp {mine:.6f}, v0.2.0 Monte Carlo {est:.6f} ± {se:.6f} ({z})")
            if not finite or abs(mine - est) > 4 * se + 1e-9:
                problems.append(f"L1 {a}, {b}: rp {mine:.6f}, Monte Carlo {est:.6f} ± {se:.6f}")
    return problems


def run_rp(con: duckdb.DuckDBPyConnection) -> tuple[list[tuple[int, int]], dict[str, list[Step]]]:
    con.execute(f"CREATE TABLE h AS SELECT rp_histogram(x, {LO}, {HI}, {DEPTH}, threshold := {LIMIT}) AS h FROM pts")
    leaves = [
        (int(lab), int(c)) for lab, c in con.execute("SELECT label, count FROM rp_leaves((SELECT h FROM h))").fetchall()
    ]

    def path(priority: str) -> list[Step]:
        rows = con.execute(
            f"SELECT n_leaves, loglik, loocv_score FROM rp_coarsening_path("
            f"(SELECT struct_update(h, priority := '{priority}') FROM h)) ORDER BY step"
        ).fetchall()
        return [Step(*row) for row in rows]

    return leaves, {"seb": path("seb"), "spc": path("spc"), "seb_plain": path("seb")}


def main(extension: str) -> int:
    WORK.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(config={"allow_unsigned_extensions": "true"})
    con.execute(f"LOAD '{extension}'")
    con.execute(f"CREATE TABLE pts AS {points_sql(N)}")
    points = WORK / "points.csv"
    with points.open("w") as f:
        f.writelines(f"{x[0]!r},{x[1]!r}\n" for (x,) in con.execute("SELECT x FROM pts").fetchall())
    checkout()
    run_reference(points, WORK / "out")
    ours_leaves, ours_paths = run_rp(con)
    ref_leaves = read_reference_leaves(WORK / "out" / "leaves.csv")
    problems = (
        [] if ours_leaves == ref_leaves else [f"leaves differ: {len(ours_leaves)} vs reference {len(ref_leaves)}"]
    )
    # the count-only path: its ties are left to the heap at c0a1837, so it is compared only with v0.2.0
    compared = ("seb", "spc", "seb_plain") if REFERENCE == "sdt" else ("seb", "spc")
    problems += [
        f"{p} path: {msg}"
        for p in compared
        for msg in compare_paths(ours_paths[p], read_reference_path(WORK / "out" / f"path_{p}.csv"))[:5]
    ]
    if REFERENCE == "sdt":
        problems += compare_l1(con)
    print(
        f"compare_reference ({REFERENCE} {COMMIT[:7]}): {N} points, D = {DEPTH}, SEB limit {LIMIT}: "
        f"{len(ref_leaves)} leaves; "
        f"paths of {len(ours_paths['seb'])} and {len(ours_paths['spc'])} steps"
    )
    for p in problems:
        print(f"  MISMATCH {p}")
    print("compare_reference:", "differs" if problems else "identical")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
