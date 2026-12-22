"""make compare_reference: rp against the Scala/Spark reference on a fixed data set.

Checks out the reference at a pinned commit into build/reference (it is not part of this repository), runs
tools/reference/Compare.scala there with sbt, runs rp on the same points, and compares:

  - the SEB leaves (label, count), exactly: reference quickToLabeled + mergeLeavesHistogram vs rp_histogram;
  - the coarsening paths for the SEB and SPC priorities: n_leaves exactly, loglik and LOO-CV to 1e-9 relative.

RP_REFERENCE picks the reference: "sitd" (default), SparksInTheDark at c0a1837, the code the paper's examples
ran; or "sdt", SparkDensityTree v0.2.0, the same code with the 2026 fixes (CHANGES-2026.md there). With "sdt" a
third path is reported, the SEB path with the count alone as priority. v0.2.0 breaks ties between cherries left
to right (fix 7), rp by the smaller label number (NOTES.md, Section 15), so that path is expected to differ; the
difference is printed and does not fail the comparison.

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
    "sdt": ("https://github.com/lamastex/SparkDensityTree", "81bd27c29dfb50b881a90455d45f4f023797f42e"),  # v0.2.0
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


def tie_report(ours: list[Step], ref: list[Step]) -> str:
    """The count-only SEB path: how many steps differ from v0.2.0's, and the step LOO-CV picks on each."""
    differing = len(compare_paths(ours, ref))

    def pick(path: list[Step]) -> str:
        k = min(range(len(path)), key=lambda i: (path[i].loocv, i))
        return f"step {k} ({path[k].n_leaves} leaves)"

    if not differing:
        return "count-only SEB path: identical (no ties between cherries at different depths)"
    return (
        f"count-only SEB path: {differing} of {len(ref)} steps differ (ties: rp merges the smaller label, v0.2.0 "
        f"the leftmost cherry); LOO-CV picks {pick(ours)} with rp's rule, {pick(ref)} with v0.2.0's"
    )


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
    problems += [
        f"{p} path: {msg}"
        for p in ("seb", "spc")
        for msg in compare_paths(ours_paths[p], read_reference_path(WORK / "out" / f"path_{p}.csv"))[:5]
    ]
    print(
        f"compare_reference ({REFERENCE} {COMMIT[:7]}): {N} points, D = {DEPTH}, SEB limit {LIMIT}: "
        f"{len(ref_leaves)} leaves; "
        f"paths of {len(ours_paths['seb'])} and {len(ours_paths['spc'])} steps"
    )
    for p in problems:
        print(f"  MISMATCH {p}")
    if REFERENCE == "sdt":  # at c0a1837 the count-only path's ties are left to the heap: not reported there
        print(f"  NOTE {tie_report(ours_paths['seb_plain'], read_reference_path(WORK / 'out' / 'path_seb_plain.csv'))}")
    print("compare_reference:", "differs" if problems else "identical")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
