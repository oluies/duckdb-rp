#!/usr/bin/env bash
# Downloads 14 ODDS datasets, as ADBench packages them (X and y in an .npz, BSD-2-Clause repository), for the
# ODDS section of notebooks/anomaly_detection.py. Pinned to one ADBench commit; every file is checked against
# its SHA-256 and deleted if it differs. Usage: scripts/fetch_odds.sh [DIR] (default notebooks/data/odds).
set -euo pipefail
DIR=${1:-notebooks/data/odds}
COMMIT=3dac8221081e190f157d78e93bfa8867f90d0965
BASE=https://raw.githubusercontent.com/Minqi824/ADBench/$COMMIT/adbench/datasets/Classical
SUMS="945a097c3542ae81a551bf1c06dcad78a755d94f84fcaf1d60687e42d1a656df  10_cover.npz
9d98710091551587f4740cfc851a6b064fff6319a337c2dc77ee6da4bcc2e02c  16_http.npz
bca46cb0cfd1bf9ddef6cde5ad2215d54fb0189508d0d4c4eb98e788cad69001  18_Ionosphere.npz
e738f7c58a8740d2c4aac4c71ff49ce5e1d1aa16f44178135fc9c09df05fad1b  2_annthyroid.npz
a0308ac9712d78321073b1c2dc98dc37665c0f35c1cc33019416fe8f8d7de7ea  23_mammography.npz
2ed3f4392197b76a1e59116ff880c7720a4b026cf4842073a53b56fdea265017  25_musk.npz
10a9b4d5bb5d3b9083caab4c4062f665610eada703c3d927bf7c34b1f2d0d223  27_PageBlocks.npz
1f048f5686f1b8c16a227fdfa3c81a62cd9a92715714a6b24c69b1c5ad96b46e  30_satellite.npz
1b056e357f801b8b20c3f380a30224a3c4088d7ed764ec5a24828dc9b1918d6f  31_satimage-2.npz
26900b0f6be45d9ddb7a402c9b2f956ceda42d23a8ca4cf4406b8bc1352823d1  32_shuttle.npz
d2569fc9bc12115419e3f5b37d19921e10e6c26e5ad1e61064cfb0fbc402dfdd  34_smtp.npz
8de161b3f235b7647bb0b39a836d983ff61d67bf234edac461da2d71e889cb87  38_thyroid.npz
c70b72aa611ec87b20efb400943ef3ce4f8bf7aa58fcef825fbd28cc5cee3cc9  44_Wilt.npz
bc5009bde6930b4d298b594f31b34485a9a17210cff0e8fb00a8c3068b885a2d  6_cardio.npz"
hash_of() { if command -v sha256sum >/dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d' ' -f1; }
mkdir -p "$DIR"
cd "$DIR"
while read -r sum file; do
  if [ -f "$file" ] && [ "$(hash_of "$file")" = "$sum" ]; then continue; fi
  for i in 1 2 3; do curl -sSfL -o "$file" "$BASE/$file" && break; sleep $((i * 10)); done
  if [ "$(hash_of "$file")" != "$sum" ]; then rm -f "$file"; echo "checksum mismatch: $file" >&2; exit 1; fi
done <<< "$SUMS"
echo "14 datasets in $DIR"
