#!/usr/bin/env bash
# SparkDensityTree: https://git.vake.works/lamastex/SparkDensityTree, mirrored to github.com/lamastex/SparkDensityTree
# (downloaded from the mirror below); ProveDog: https://git.vake.works/lamastex/provedog, mirrored to GitHub.
# Downloads the four shared test vector sets of SparkDensityTree v0.2.0 (Apache-2.0; written by ProveDog's
# vectorwriter) that tools/vectors/check.py compares rp with. Pinned to the v0.2.0 commit; every file is checked
# against its SHA-256 and deleted if it differs. Usage: scripts/fetch_vectors.sh [DIR] (default build/vectors).
set -euo pipefail
DIR=${1:-build/vectors}
COMMIT=81bd27c29dfb50b881a90455d45f4f023797f42e
BASE=https://raw.githubusercontent.com/lamastex/SparkDensityTree/$COMMIT/src/test/resources/l1mde/vectors
SUMS="d0c062fb48d5cca80b8d8f180b96dfb0d36848329c1656f5b3eb690a16fefc50  L0/label.json
4d1be8c2aab4e9797717d040941231e690026bce21ac85bee3e87ca66e2144c2  L0/root-box.json
f38cf21330637a0d3e5030735dd904b9c0a012e990330acbeb24fd3caf90078d  L1/thresholds.json
ee017095f4079040b40a323c9e0577429e63235de53ae9c23c2b99060d95b866  L1/merge.json"
hash_of() { if command -v sha256sum >/dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d' ' -f1; }
mkdir -p "$DIR/L0" "$DIR/L1"
cd "$DIR"
while read -r sum file; do
  if [ -f "$file" ] && [ "$(hash_of "$file")" = "$sum" ]; then continue; fi
  for i in 1 2 3; do curl -sSfL -o "$file" "$BASE/$file" && break; sleep $((i * 10)); done
  if [ "$(hash_of "$file")" != "$sum" ]; then rm -f "$file"; echo "checksum mismatch: $file" >&2; exit 1; fi
done <<< "$SUMS"
echo "4 vector sets in $DIR"
