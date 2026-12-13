#!/usr/bin/env bash
# rp benchmarks: n points in d dimensions (uniform, or a 3-component Gaussian mixture), histogram by the aggregate
# (rp_histogram) or the GROUP BY path (rp_histogram_stream). Wall time and peak RSS from /usr/bin/time.
#
#   benchmark/run.sh [config ...]      config = n:d:D:dist:path[:threshold], e.g. 1e6:2:40:uniform:agg:100
#   benchmark/run.sh                   the default grid below
#
# Points are generated in SQL from range(n) with hash-based uniforms (deterministic, no data files). Results are
# appended as Markdown rows to benchmark/results.md.
set -euo pipefail
cd "$(dirname "$0")/.."
DUCKDB=${DUCKDB:-build/release/duckdb}
EXT=${EXT:-build/release/extension/rp/rp.duckdb_extension}
OUT=${OUT:-benchmark/results.md}
TIMEOUT=${TIMEOUT:-1800}
TIME_BIN=${TIME_BIN:-/usr/bin/time}   # BSD time (macOS) or GNU time

# For each d a coarse D (cells << n: the aggregate) and a fine D (cells -> n: the GROUP BY path); at 1e7 the fine
# configurations also through the aggregate, to compare the two paths' memory.
DEFAULT=()
for n in 1e6 1e7 1e8; do
  for dist in uniform mixture; do
    DEFAULT+=("$n:2:20:$dist:agg" "$n:2:40:$dist:stream" "$n:10:20:$dist:agg" "$n:10:60:$dist:stream")
  done
done
DEFAULT+=(1e7:2:40:uniform:agg 1e7:10:60:uniform:agg)

# u(i, j): a uniform in (0, 1) from hash(i * 256 + j). (Not hash(i, j): its coordinates are correlated, r = 0.06,
# which puts 10-dimensional "uniform" points on a thinner set and undercounts the distinct cells.)
u() { echo "((hash($1 * 256 + $2) % 2147483629) + 1) / 2147483630.0"; }

# the point expression for dimension d
point() {
  local d=$1 dist=$2 coords=()
  for ((j = 0; j < d; j++)); do
    if [[ $dist == uniform ]]; then
      coords+=("$(u i $j)")
    else # mixture: centre 0.25 / 0.5 / 0.75 by i % 3, sd 0.08, Box-Muller
      coords+=("(0.25 + 0.25 * (i % 3) + 0.08 * sqrt(-2 * ln($(u i $((2 * j + 100))))) * cos(2 * pi() * $(u i $((2 * j + 101)))))")
    fi
  done
  local IFS=,
  echo "[${coords[*]}]"
}

box() { local d=$1 v=$2 xs=(); for ((j = 0; j < d; j++)); do xs+=("$v"); done; local IFS=,; echo "[${xs[*]}]"; }

query() {
  local n=$1 d=$2 D=$3 dist=$4 path=$5 thr=$6 lo hi pts
  lo=$(box "$d" 0.0); hi=$(box "$d" 1.0)
  pts="SELECT $(point "$d" "$dist") AS x FROM range($(printf '%.0f' "$n")) r(i)"
  if [[ $path == agg ]]; then
    echo "CREATE TEMP TABLE r AS SELECT rp_histogram(x, $lo, $hi, $D, threshold := $thr) AS h FROM ($pts);"
  else
    echo "CREATE VIEW pts AS $pts; CREATE TEMP TABLE r AS SELECT h FROM rp_histogram_stream('SELECT x FROM pts', $lo, $hi, $D, threshold := $thr);"
  fi
  echo "SELECT h.n, h.n_skipped, len(h.cells), round(len(h.cells) / h.n, 4), len(h.leaves) FROM r;"
}

# Runs the command with /usr/bin/time and writes "wall_seconds peak_rss_mib" to $1 (BSD time -l on macOS, GNU
# time -f elsewhere); the command's stderr goes to $2.
measure() {
  local stats=$1 err=$2
  shift 2
  if "$TIME_BIN" --version 2>&1 | grep -q GNU; then
    "$TIME_BIN" -f '%e %M' -o "$stats.raw" "$@" 2>"$err" || { rm -f "$stats.raw"; return 1; }
    awk '{printf "%s %.0f\n", $1, $2 / 1024}' "$stats.raw" >"$stats"   # %M is in KiB
    rm -f "$stats.raw"
  else
    "$TIME_BIN" -l "$@" 2>"$err" || return 1
    awk '/ real / {w = $1} /maximum resident set size/ {r = $1 / 2^20} END {printf "%s %.0f\n", w, r}' "$err" >"$stats"
  fi
}

# The first line of the command's stderr that is not a statistic of BSD time -l, nor the CLI's agent-mode
# banner: the error.
first_error() {
  grep -vE '^[[:space:]]*[0-9.]+[[:space:]]+(real|user|sys)|^[[:space:]]+[0-9]+[[:space:]]+[a-z]|agent mode on' "$1" |
    grep -v '^[[:space:]]*$' | head -1
}

run() {
  IFS=: read -r n d D dist path thr <<<"$1"
  thr=${thr:-100}
  local sql tmp
  sql="LOAD '$EXT'; $(query "$n" "$d" "$D" "$dist" "$path" "$thr")"
  tmp=$(mktemp)
  if ! measure "$tmp.stats" "$tmp.err" timeout "$TIMEOUT" "$DUCKDB" -unsigned -csv -noheader -c "$sql" >"$tmp.out"; then
    # 13 columns, as the header: the error in "wall s", the 6 measured columns empty
    printf '| %s | %s | %s | %s | %s | %s | failed or timed out: %s | | | | | | |\n' \
      "$n" "$d" "$D" "$dist" "$path" "$thr" "$(first_error "$tmp.err" | tr '|' '/')" | tee -a "$OUT"
    rm -f "$tmp" "$tmp.stats" "$tmp.err" "$tmp.out"
    return
  fi
  local wall rss row
  read -r wall rss <"$tmp.stats"
  row=$(grep -v '^$' "$tmp.out" | tail -1 | tr ',' '|')
  echo "| $n | $d | $D | $dist | $path | $thr | $(printf '%.1f' "$wall") | $rss | $row |" | tee -a "$OUT"
  rm -f "$tmp" "$tmp.stats" "$tmp.err" "$tmp.out"
}

if [[ ! -s $OUT ]]; then
  {
    echo "| n | d | D | data | path | threshold | wall s | peak RSS MiB | n in box | skipped | cells | cells / n | leaves |"
    echo "|---|---|---|---|---|---|---|---|---|---|---|---|---|"
  } >"$OUT"
fi
for config in "${@:-${DEFAULT[@]}}"; do
  run "$config"
done
