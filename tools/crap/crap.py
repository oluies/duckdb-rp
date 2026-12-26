#!/usr/bin/env python3
"""CRAP gate for the C++ in src/ (make crap), after duck-emeans' tools/crap/crap.py (MIT).

Builds every test that exercises the code with clang's source-based coverage, runs them, writes one LCOV
report and scores it with crap_cpp.py (lizard's complexity per function, line coverage from the report,
CRAP = CC^2 * (1 - coverage)^3 + CC):
  - test/core/test_core.cpp and test/core/test_threads.cpp (the core, no DuckDB),
  - the SQL logic tests in test/sql, in DuckDB's unittest with the extension linked in and only the
    extension's sources instrumented (RP_COVERAGE).
Exits 2 when any function scores at or above --threshold (default 10).

Unlike emeans' copy, the instrumented DuckDB build (build/crap/duckdb) is kept between runs, so a rerun
recompiles only the extension; only the profiles and the report are cleared. --clean starts over.
Needs clang, llvm-profdata and llvm-cov (xcrun finds them on macOS), lizard (on PATH, or through uvx),
cmake and ninja. `uvx pytest tools/crap` tests the scorer.
"""
import argparse
import glob
import os
import platform
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BUILD = os.path.join(ROOT, "build", "crap")
DUCKDB_BUILD = os.path.join(BUILD, "duckdb")
# Absolute, like cmake's paths, so llvm-cov sees one source file across all the binaries.
CORE = sorted(glob.glob(os.path.join(ROOT, "src", "core", "*.cpp")))
COVERAGE_FLAGS = ["-fprofile-instr-generate", "-fcoverage-mapping", "-O0", "-g"]
TEST_SOURCES = {
    "test_core": [os.path.join(ROOT, "test", "core", f) for f in ("test_core.cpp", "test_hist.cpp", "test_distance.cpp")],
    "test_threads": [os.path.join(ROOT, "test", "core", "test_threads.cpp")],
}
SCORER = os.path.join(ROOT, "tools", "crap", "crap_cpp.py")


def tool(name):
    if platform.system() == "Darwin":
        return ["xcrun", name]
    return [shutil.which(name) or name]


def run(cmd, env=None, both=False):
    """Runs cmd from the repository root; exits on failure. Returns stdout, or stdout + stderr with both."""
    out = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True)
    if out.returncode != 0:
        sys.exit(f"command failed: {' '.join(cmd)}\n{out.stdout[-4000:]}{out.stderr[-4000:]}")
    return out.stdout + out.stderr if both else out.stdout


def lizard():
    """lizard from PATH, or through uvx."""
    return [shutil.which("lizard")] if shutil.which("lizard") else ["uvx", "--quiet", "lizard"]


def profile_env(name):
    return dict(os.environ, LLVM_PROFILE_FILE=os.path.join(BUILD, "profiles", f"{name}-%p.profraw"))


def core_tests():
    """Build and run the core tests with coverage; returns the binaries."""
    binaries = []
    for test in ("test_core", "test_threads"):
        binary = os.path.join(BUILD, test)
        run(["clang++", "-std=c++17", "-pthread", *COVERAGE_FLAGS, "-Isrc/include",
             *TEST_SOURCES[test], *CORE, "-o", binary])
        run([binary], env=profile_env(test))
        binaries.append(binary)
    return binaries


def configure_duckdb():
    run(["cmake", "-G", "Ninja", "-S", "duckdb", "-B", DUCKDB_BUILD, "-DCMAKE_BUILD_TYPE=Release",
         f"-DDUCKDB_EXTENSION_CONFIGS={os.path.join(ROOT, 'extension_config.cmake')}", "-DRP_COVERAGE=ON",
         "-DEXTENSION_STATIC_BUILD=1",
         "-DOVERRIDE_GIT_DESCRIBE=v2.0.1", "-DENABLE_UNITTEST_CPP_TESTS=FALSE",
         f"-DUNITTEST_ROOT_DIRECTORY={ROOT}/", "-DCMAKE_C_COMPILER=clang", "-DCMAKE_CXX_COMPILER=clang++",
         "-DCMAKE_EXE_LINKER_FLAGS=-fprofile-instr-generate",
         "-DCMAKE_SHARED_LINKER_FLAGS=-fprofile-instr-generate"])


def sql_tests():
    """Build DuckDB with this extension (only the extension instrumented) and run the SQL logic tests in its
    unittest; returns the binaries holding the extension's coverage."""
    configure_duckdb()
    # unittest loads the extension from the build's local repository, as `make test` does, so the
    # coverage is in that loadable binary
    run(["cmake", "--build", DUCKDB_BUILD, "--target", "unittest", "rp_loadable_extension",
         "duckdb_local_extension_repo"])
    out = run([os.path.join(DUCKDB_BUILD, "test", "unittest"), "--test-dir", ROOT, "test/sql/*"],
              env=profile_env("sql"), both=True)
    if "require rp" in out or "All tests passed" not in out:  # a missing extension skips every file and still passes
        sys.exit(f"the SQL tests did not all run (skipped on 'require rp'?):\n{out[-4000:]}")
    loaded = glob.glob(os.path.join(DUCKDB_BUILD, "repository", "*", "*", "rp.duckdb_extension"))
    if len(loaded) != 1:
        sys.exit(f"expected one rp.duckdb_extension in the local repository, found {loaded}")
    return loaded


def lcov_report(binaries):
    """One LCOV report over every binary, from the merged profiles; returns its path."""
    raw = glob.glob(os.path.join(BUILD, "profiles", "*.profraw"))
    profdata = os.path.join(BUILD, "all.profdata")
    run([*tool("llvm-profdata"), "merge", "-sparse", *raw, "-o", profdata])
    objects = [arg for binary in binaries[1:] for arg in ("-object", binary)]
    report = os.path.join(BUILD, "coverage.lcov")
    lcov = run([*tool("llvm-cov"), "export", "-format=lcov", f"-instr-profile={profdata}", binaries[0], *objects,
                os.path.join(ROOT, "src")])
    with open(report, "w") as out:
        out.write(lcov)
    return report


def lizard_csv():
    """lizard's csv over src/; returns its path."""
    path = os.path.join(BUILD, "lizard.csv")
    with open(path, "w") as out:
        out.write(run([*lizard(), "--csv", "-l", "cpp", "src"]))
    return path


def reset(clean):
    if clean:
        shutil.rmtree(BUILD, ignore_errors=True)
    shutil.rmtree(os.path.join(BUILD, "profiles"), ignore_errors=True)
    os.makedirs(os.path.join(BUILD, "profiles"))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--threshold", type=float, default=10.0)
    parser.add_argument("--all", action="store_true", help="list every function, not only the worst 30")
    parser.add_argument("--clean", action="store_true", help="rebuild the instrumented DuckDB from scratch")
    return parser.parse_args()


def main():
    args = parse_args()
    reset(args.clean)
    report = lcov_report(core_tests() + sql_tests())
    scorer = [sys.executable, SCORER, "--lizard-csv", lizard_csv(), "--lcov", report, "--threshold",
              str(args.threshold), "--limit", "0" if args.all else "30", "src"]
    return subprocess.run(scorer, cwd=ROOT).returncode


if __name__ == "__main__":
    sys.exit(main())
