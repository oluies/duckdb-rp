"""rp's long-running functions stop when their query is interrupted (make test_interrupt).

Each case runs a query on a thread, calls con.interrupt() after `delay` seconds and requires a
duckdb.InterruptException within `limit` seconds. Before that it times the query uninterrupted
and requires it to take at least 3 x delay, so the interrupt lands inside rp's own loops (the
tree build, the coarsening, the stream's fetch) rather than after the query finished.

Usage: uv run --python 3.15 --with duckdb==2.0.1 python -I test/python/interrupt.py EXTENSION
"""

import os
import sys
import threading
import time
from dataclasses import dataclass

import duckdb


@dataclass(frozen=True)
class Case:
    name: str
    threads: int
    setup: str
    query: str
    delay: float = 1.0
    limit: float = 5.0


def points(n: int, d: int) -> str:
    coords = ", ".join(f"(hash(i, {j}) % 1000003) / 1000003.0" for j in range(d))
    return f"SELECT [{coords}] AS x FROM range({n}) r(i)"


def box(d: int, v: float) -> str:
    return "[" + ", ".join([str(v)] * d) + "]"


CASES = [
    *(
        Case(
            name=f"rp_histogram, tree build ({t} threads)",
            threads=t,
            setup=f"CREATE TABLE p AS {points(2_000_000, 10)}",
            query=f"SELECT len((rp_histogram(x, {box(10, 0.0)}, {box(10, 1.0)}, 100, threshold := 0)).leaves) FROM p",
        )
        for t in (1, 8)
    ),
    Case(
        name="rp_select, coarsening loop",
        threads=8,
        setup=(
            f"CREATE TABLE p AS {points(400_000, 10)}; "
            f"CREATE TABLE h AS SELECT rp_histogram(x, {box(10, 0.0)}, {box(10, 1.0)}, 100, threshold := 0) AS h FROM p"
        ),
        query="SELECT len((rp_select(h)).leaves) FROM h",
    ),
    Case(
        name="rp_select, method 'mde'",
        threads=8,
        setup=(
            f"CREATE TABLE p AS SELECT x, row_number() OVER () AS i FROM ({points(200_000, 2)}); "
            "CREATE TABLE h AS SELECT rp_histogram(x, [0.0, 0.0], [1.0, 1.0], 30, threshold := 3) AS h FROM p "
            "WHERE i % 4 <> 0; "
            "CREATE TABLE v AS SELECT rp_histogram(x, [0.0, 0.0], [1.0, 1.0], 30, threshold := 3) AS h FROM p "
            "WHERE i % 4 = 0"
        ),
        # 69k leaves: the path takes under 0.1 s, so the interrupt lands in getMDE's own rounds (the replay, the
        # atoms, k^2 pair passes over them with k = 80)
        query="SELECT len((rp_select(h.h, method := 'mde', validation := v.h, k := 80)).leaves) FROM h, v",
    ),
    Case(
        name="rp_select, method 'mde_exact'",
        threads=8,
        setup=(
            f"CREATE TABLE p AS SELECT x, row_number() OVER () AS i FROM ({points(20_000, 2)}); "
            "CREATE TABLE h AS SELECT rp_histogram(x, [0.0, 0.0], [1.0, 1.0], 20, threshold := 5) AS h FROM p "
            "WHERE i % 4 <> 0; "
            "CREATE TABLE v AS SELECT rp_histogram(x, [0.0, 0.0], [1.0, 1.0], 20, threshold := 5) AS h FROM p "
            "WHERE i % 4 = 0"
        ),
        # 4k leaves: the exact gap search's rounds and its final scoring (each ordered pair of scored states)
        query="SELECT len((rp_select(h.h, method := 'mde_exact', validation := v.h)).leaves) FROM h, v",
    ),
    Case(
        name="rp_histogram_stream",
        threads=8,
        setup=f"CREATE TABLE p AS {points(6_000_000, 10)}",  # large enough to outlast 3 x delay on a 4-core runner
        query=f"SELECT h.n FROM rp_histogram_stream('SELECT x FROM p', {box(10, 0.0)}, {box(10, 1.0)}, 100, threshold := 0)",
    ),
    Case(
        name="rp_histogram_stream, while DuckDB counts",
        threads=8,
        setup="SELECT 1",
        # 150M generated rows, 16 cells: nearly all the time is the counting GROUP BY on the stream's own
        # connection, which must stop with the caller's query (F3, test/ephyra/NOTES.md)
        query="SELECT h.n FROM rp_histogram_stream('SELECT [(hash(i, 0) % 1000003) / 1000003.0, "
        "(hash(i, 1) % 1000003) / 1000003.0] AS x FROM range(150000000) r(i)', [0.0, 0.0], [1.0, 1.0], 4)",
    ),
]


def connect(extension: str, threads: int) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(config={"allow_unsigned_extensions": "true"})
    con.execute(f"LOAD '{extension}'")
    con.execute(f"SET threads = {threads}")
    return con


def timed(con: duckdb.DuckDBPyConnection, query: str) -> float:
    start = time.monotonic()
    con.execute(query).fetchall()
    return time.monotonic() - start


def interrupted(con: duckdb.DuckDBPyConnection, query: str, delay: float, timeout: float) -> tuple[str, float]:
    """Runs query, interrupts it after delay; returns (outcome, seconds from the interrupt to its return), giving up
    after `timeout` seconds."""
    outcome: list[str] = []

    def run() -> None:
        try:
            con.execute(query).fetchall()
            outcome.append("finished")
        except duckdb.InterruptException:
            outcome.append("interrupted")
        except duckdb.Error as e:
            outcome.append(f"error: {e}")

    worker = threading.Thread(target=run, daemon=True)  # daemon: a query that ignores the interrupt cannot hang us
    worker.start()
    time.sleep(delay)
    stop = time.monotonic()
    con.interrupt()
    worker.join(timeout)
    took = time.monotonic() - stop
    return (outcome[0] if outcome else "still running"), took


def check(extension: str, case: Case) -> str | None:
    """None when the case passes, else why it failed."""
    con = connect(extension, case.threads)
    con.execute(case.setup)
    baseline = timed(con, case.query)
    if baseline < 3 * case.delay:
        return f"too fast to interrupt reliably ({baseline:.2f} s < {3 * case.delay:.2f} s)"
    outcome, took = interrupted(con, case.query, case.delay, 2 * case.limit)
    print(f"  {case.name}: uninterrupted {baseline:.2f} s; {outcome} {took:.2f} s after the interrupt", flush=True)
    match outcome:
        case "interrupted" if took <= case.limit:
            return None
        case "interrupted":
            return f"stopped only {took:.2f} s after the interrupt (limit {case.limit} s)"
        case _:
            return outcome


def main(extension: str) -> int:
    failures = {case.name: why for case in CASES if (why := check(extension, case)) is not None}
    for name, why in failures.items():
        print(f"FAIL {name}: {why}")
    print(f"test_interrupt: {len(CASES) - len(failures)}/{len(CASES)} passed", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    os._exit(main(sys.argv[1]))  # _exit: do not wait for a worker stuck in a query that ignored the interrupt
