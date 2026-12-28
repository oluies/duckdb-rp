"""rp against the shared test vectors of SparkDensityTree v0.2.0 and ProveDog (NOTES.md, Section 17).

SparkDensityTree: https://git.vake.works/lamastex/SparkDensityTree, mirrored to https://github.com/lamastex/SparkDensityTree.
ProveDog: https://git.vake.works/lamastex/provedog, mirrored to https://github.com/lamastex/provedog. Theory: the book
ScaSCatBiT, https://vake.works/books/ScaSCatBiT/.

The vectors (src/test/resources/l1mde/vectors in SparkDensityTree, written by ProveDog's vectorwriter) are the
contract its Scala library, its Haskell reference and the Lean proofs must meet byte for byte. Four sets describe
something rp computes:

  - L0/label.json: the heap code of a point's depth-D cell on an exact root box, against rp_cell;
  - L0/root-box.json, kinds R and centred: the root box of a hull, against rp_root_box;
  - L1/thresholds.json, kinds sStar and thresholdPaving: the threshold paving S*_D of a depth-D count table with a
    count limit (its leaves, its split nodes), against rp_histogram's SEB tree with threshold := the limit;
  - L1/merge.json, kind thresholdLeaves with every atom at one depth: the same tree's leaves with their counts.

The tree vectors give labels and counts only. Their labels name nodes of the binary tree, the same in any dimension,
so each count becomes points at the centre of its depth-D cell of [0, 1], and rp builds the tree. v0.2.0's leaves
include empty cells, rp keeps only non-empty ones (NOTES.md, Section 4): rp's leaves are compared with the non-empty
ones; the split nodes are the same set in both.

Usage: check.py EXTENSION VECTORS_DIR. Prints a line per set and every disagreement; exits 1 on any.
"""

import json
import math
import sys
from fractions import Fraction
from pathlib import Path

import duckdb


def dyadic(d: dict) -> Fraction:
    """{"m": mantissa, "k": exponent} -> m 2^k, exactly."""
    m, k = int(d["m"]), int(d["k"])
    return Fraction(m) * (Fraction(2) ** k)


def as_double(x: Fraction) -> float | None:
    """x as a double if it is one exactly, else None."""
    try:
        f = float(x)
    except OverflowError:
        return None
    return f if Fraction(f) == x else None


def depth_of(label: int) -> int:
    return label.bit_length() - 1


def rounded_midpoint_depth(x: list[Fraction], lo: list[Fraction], hi: list[Fraction], depth: int, got: int) -> int | None:
    """The first depth where rp's label `got` leaves the exact one, if the exact midpoint there is not a double (rp
    computes mid = (lo + hi) / 2 in doubles; v0.2.0 exactly): the known limit of rp's labels. Else None."""
    low, high = list(lo), list(hi)
    for k in range(depth):
        widths = [h - l for l, h in zip(low, high, strict=True)]
        axis = widths.index(max(widths))  # the first widest side
        mid = (low[axis] + high[axis]) / 2
        exact_bit = 1 if x[axis] >= mid else 0
        rp_bit = (got >> (depth - 1 - k)) & 1
        if exact_bit != rp_bit:
            return k if as_double(mid) is None else None
        if exact_bit:
            low[axis] = mid
        else:
            high[axis] = mid
    return None


def check_labels(con: duckdb.DuckDBPyConnection, vectors: dict) -> tuple[list[str], dict[str, int], list[str]]:
    """L0/label: rp_cell(x, lo, hi, D) gives the vector's label; a refusal is NULL or an error in rp. A label that
    leaves the exact one where the exact midpoint is not a double is listed apart (`limited`), not as a failure."""
    problems, limited, tally = [], [], {"agree": 0, "upper face": 0, "not doubles": 0, "below double resolution": 0}
    for case in vectors["cases"]:
        inp = case["input"]
        corners = [dyadic(c) for c in inp["box"]["corners"]]
        sides = [Fraction(2) ** int(e) for e in inp["box"]["exponents"]]
        point = [dyadic(p) for p in inp["point"]]
        lo, hi = [as_double(c) for c in corners], [as_double(c + s) for c, s in zip(corners, sides, strict=True)]
        x = [as_double(p) for p in point]
        if any(v is None for v in lo + hi + x):  # the case needs numbers that are not doubles
            tally["not doubles"] += 1
            continue
        try:
            got = con.execute("SELECT rp_cell($1::DOUBLE[], $2::DOUBLE[], $3::DOUBLE[], $4)::VARCHAR",
                              [x, lo, hi, inp["depth"]]).fetchone()[0]
        except duckdb.Error as e:
            got = f"error: {str(e).splitlines()[0]}"
        if "output" in case:
            want = case["output"]["label"]
            if got == want:
                tally["agree"] += 1
                continue
            k = None if got is None or got.startswith("error") else rounded_midpoint_depth(
                point, corners, [c + w for c, w in zip(corners, sides, strict=True)], inp["depth"], int(got))
            if k is None:
                problems.append(f"{case['id']}: rp_cell {got}, vector {want}")
            else:
                tally["below double resolution"] += 1
                limited.append(f"{case['id']}: depth {inp['depth']}, rp leaves the exact label at depth {k}, where "
                               f"the exact midpoint is not a double")
            continue
        kind = case["refusal"]["kind"]
        upper = len(x) == len(lo) and all(l <= v <= h for v, l, h in zip(x, lo, hi, strict=True)) and any(
            v == h for v, h in zip(x, hi, strict=True))
        if kind == "NotInRoot" and upper and got is not None and not got.startswith("error"):
            tally["upper face"] += 1  # rp's box is closed, v0.2.0's half-open (NOTES.md, Decisions 1)
        elif (kind == "NotInRoot" and got is None) or (kind == "AxesMismatch" and str(got).startswith("error")):
            tally["agree"] += 1
        else:
            problems.append(f"{case['id']}: rp_cell {got}, vector refuses ({kind})")
    return problems, tally, limited


def check_root_boxes(con: duckdb.DuckDBPyConnection, vectors: dict) -> tuple[list[str], dict[str, int], list[str]]:
    """L0/root-box, kinds R and centred: rp_root_box(mins, maxs, kind) gives the vector's box exactly, and its
    unit depth. R+ (the bursts' variant) has no rp counterpart; a refusal is an error in rp."""
    problems, tally = [], {"agree": 0, "R+ (not in rp)": 0, "not doubles": 0}
    for case in vectors["cases"]:
        inp = case["input"]
        if inp["kind"] == "Rplus":
            tally["R+ (not in rp)"] += 1
            continue
        mins = [as_double(dyadic(lo)) for lo, _ in inp["hull"]]
        maxs = [as_double(dyadic(hi)) for _, hi in inp["hull"]]
        if any(v is None for v in mins + maxs):  # the case needs numbers that are not doubles
            tally["not doubles"] += 1
            continue
        try:
            got = con.execute("SELECT b.lo, b.hi, b.unit_depth FROM "
                              "(SELECT rp_root_box($1::DOUBLE[], $2::DOUBLE[], $3) b)", [mins, maxs, inp["kind"]]).fetchone()
        except duckdb.Error as e:
            got = f"error: {str(e).splitlines()[0]}"
        if "refusal" in case:
            if isinstance(got, str):
                tally["agree"] += 1
            else:
                problems.append(f"{case['id']}: rp_root_box {got}, vector refuses ({case['refusal']['kind']})")
            continue
        box = case["output"]["box"]
        lo = [dyadic(c) for c in box["corners"]]
        exps = [int(e) for e in box["exponents"]]
        want = (lo, [c + Fraction(2) ** e for c, e in zip(lo, exps, strict=True)], sum(max(e, 0) for e in exps))
        if not isinstance(got, str) and ([Fraction(v) for v in got[0]], [Fraction(v) for v in got[1]], got[2]) == want:
            tally["agree"] += 1
        else:
            problems.append(f"{case['id']}: rp_root_box {got}, vector lo {[str(v) for v in want[0]]} "
                            f"hi {[str(v) for v in want[1]]} unit depth {want[2]}")
    return problems, tally, []


def histogram(con: duckdb.DuckDBPyConnection, table: list[list[str]], depth: int, cap: float):
    """rp's SEB tree of a depth-D count table: count points at the centre of each depth-D cell of [0, 1]."""
    points = [((int(lab) - (1 << depth)) + 0.5) / (1 << depth) for lab, c in table for _ in range(int(c))]
    if not points:
        return None
    con.execute("CREATE OR REPLACE TABLE vpts AS SELECT unnest($1::DOUBLE[]) AS x", [points])
    leaves = con.execute(f"""SELECT label::VARCHAR, count FROM rp_leaves((SELECT rp_histogram([x], [0.0], [1.0],
                             {depth}, threshold := {cap}) FROM vpts))""").fetchall()
    return [(int(lab), int(c)) for lab, c in leaves]


def splits_of(leaves: list[tuple[int, int]]) -> set[int]:
    """The split nodes of a tree: the strict ancestors of its leaves."""
    out = set()
    for lab, _ in leaves:
        while lab > 1:
            lab >>= 1
            out.add(lab)
    return out


def nonempty(label: int, table: list[list[str]]) -> bool:
    """Whether some depth-D cell of the table lies at or below label."""
    return any(int(t) >> (depth_of(int(t)) - depth_of(label)) == label for t, c in table
               if depth_of(int(t)) >= depth_of(label) and int(c) > 0)


def check_trees(con: duckdb.DuckDBPyConnection, thresholds: dict, merge: dict) -> tuple[list[str], dict[str, int], list[str]]:
    problems, tally = [], {"agree": 0, "entries off depth D": 0, "atoms at several depths": 0}
    for case in thresholds["cases"]:
        inp = case["input"]
        if inp["kind"] not in ("sStar", "thresholdPaving"):
            continue
        table, depth = inp["table"], inp["depth"]
        if any(depth_of(int(t)) != depth for t, _ in table):  # the "off" cases: rp starts from depth-D cells only
            tally["entries off depth D"] += 1
            continue
        ours = histogram(con, table, depth, inp["cap"]) or []
        if inp["kind"] == "sStar":
            want = sorted(int(l) for l in case["output"]["leaves"] if nonempty(int(l), table))
            got = sorted(lab for lab, _ in ours)
        else:
            want, got = sorted(int(s) for s in case["output"]["splits"]), sorted(splits_of(ours))
        if got == want:
            tally["agree"] += 1
        else:
            problems.append(f"{case['id']} ({inp['kind']}): rp {got}, vector {want}")
    for case in merge["cases"]:
        inp = case["input"]
        if inp["kind"] != "thresholdLeaves":
            continue
        depths = {depth_of(int(a)) for a, _ in inp["atoms"]}
        if len(depths) != 1:  # the walk's atoms may lie at several depths; rp starts from one depth-D table
            tally["atoms at several depths"] += 1
            continue
        ours = histogram(con, inp["atoms"], depths.pop(), inp["cap"]) or []
        want = sorted((int(l), int(c)) for l, c in case["output"]["leaves"] if int(c) > 0)  # rp: non-empty leaves
        if sorted(ours) == want:
            tally["agree"] += 1
        else:
            problems.append(f"{case['id']} (thresholdLeaves): rp {sorted(ours)}, vector {want}")
    return problems, tally, []


def main(extension: str, vectors_dir: str) -> int:
    root = Path(vectors_dir)
    con = duckdb.connect(config={"allow_unsigned_extensions": "true"})
    con.execute(f"LOAD '{extension}'")
    load = lambda name: json.loads((root / name).read_text())  # noqa: E731
    results = {
        "L0/label": check_labels(con, load("L0/label.json")),
        "L0/root-box": check_root_boxes(con, load("L0/root-box.json")),
        "L1/thresholds + merge": check_trees(con, load("L1/thresholds.json"), load("L1/merge.json")),
    }
    failed = False
    for name, (problems, tally, limited) in results.items():
        print(f"{name}: " + ", ".join(f"{v} {k}" for k, v in tally.items()) + f", {len(problems)} disagree")
        for p in problems[:20]:
            print(f"  DISAGREE {p}")
        for p in limited:
            print(f"  limit {p}")
        failed = failed or bool(problems)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
