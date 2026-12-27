#!/usr/bin/env bash
# Memory-leak check of the extension inside the DuckDB CLI: test/leaks/workload.sql (every function, its error
# paths, an interrupted rp_histogram_stream) run under LeakSanitizer on Linux (the standalone runtime preloaded
# into the release CLI, no rebuild) or Apple's leaks on macOS (ASan's leak detection does not run there).
# Before the workload, a program with one deliberate leak must be caught, so a detector that silently finds
# nothing fails the check instead of passing it.
#
#   test/leaks/run.sh <duckdb CLI> <rp.duckdb_extension>
set -euo pipefail
DUCKDB=$1
EXT=$2
HERE=$(cd "$(dirname "$0")" && pwd)
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT

SQL=$WORK/run.sql
{
	echo ".bail on" # until the deliberate errors: an unexpected one stops the CLI before the end marker
	echo "LOAD '$EXT';"
	cat "$HERE/workload.sql"
	echo "SELECT 'leaks workload done';"
} >"$SQL"
printf '#include <stdlib.h>\nvoid *volatile sink;\nint main(void) { sink = malloc(4096); sink = 0; return 0; }\n' \
	>"$WORK/canary.c"
cc -g -O0 "$WORK/canary.c" -o "$WORK/canary"

case "$(uname -s)" in
Linux)
	LSAN=$(gcc -print-file-name=liblsan.so)
	if [[ ! -f $LSAN ]]; then
		echo "test_leaks: no LeakSanitizer runtime ($LSAN); install liblsan0" >&2
		exit 1
	fi
	export LSAN_OPTIONS=exitcode=23:report_objects=1
	# run <log> <command...>: the command under LeakSanitizer; its status, 23 when it leaked
	run() {
		local log=$1
		shift
		local status=0
		LD_PRELOAD=$LSAN "$@" >"$log" 2>&1 || status=$?
		return "$status"
	}
	;;
Darwin)
	run() {
		local log=$1
		shift
		local status=0
		MallocStackLogging=1 leaks --atExit -- "$@" >"$log" 2>&1 || status=$?
		# leaks exits 1 when it found leaks; report that as LeakSanitizer's 23
		[[ $status -eq 1 ]] && grep -qE '[1-9][0-9]* leaks? for' "$log" && status=23
		return "$status"
	}
	;;
*)
	echo "test_leaks: unsupported OS $(uname -s)" >&2
	exit 1
	;;
esac

status=0
run "$WORK/canary.log" "$WORK/canary" || status=$?
if [[ $status -ne 23 ]]; then
	cat "$WORK/canary.log" >&2
	echo "test_leaks: the detector missed a deliberate leak (status $status); the check is not working" >&2
	exit 1
fi

status=0
run "$WORK/rp.log" "$DUCKDB" -unsigned -csv -f "$SQL" || status=$?
# The workload's error statements make the CLI exit 1 (with .bail off it goes on); 23 is a leak, above 128 a
# signal.
if [[ $status -ne 0 && $status -ne 1 ]]; then
	cat "$WORK/rp.log" >&2
	echo "test_leaks: leaks or a crash in the workload (status $status)" >&2
	exit 1
fi
if ! grep -q 'leaks workload done' "$WORK/rp.log"; then
	cat "$WORK/rp.log" >&2
	echo "test_leaks: the workload did not run to its end (an unexpected error stops it)" >&2
	exit 1
fi
# every deliberate error path was reached
for expected in 'maximum execution time' 'rp_max_cells = 1000' 'between 0 and 127' "not 'nope'" 'one column of points' 'has min > max' 'rp_l1_parts: the histograms must have the same root box'; do
	if ! grep -qF "$expected" "$WORK/rp.log"; then
		cat "$WORK/rp.log" >&2
		echo "test_leaks: the expected error '$expected' did not occur" >&2
		exit 1
	fi
done
echo "test_leaks: no leaks ($(uname -s); the deliberate leak was caught)"
