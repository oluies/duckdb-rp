# rp histogram binary format, version 1

`rp_to_blob(h)` writes this and `rp_from_blob(b)` reads it. `rp_merge_states(a, b)` reads two and writes one.
Code: `src/core/rp_format.cpp`.

The format is platform-independent. Every integer is **little-endian**, whatever the host byte order, and
each double is the little-endian bit pattern of its IEEE 754 binary64 value. A blob round-trips exactly:
`rp_to_blob(rp_from_blob(b)) = b` byte for byte, and `rp_from_blob(rp_to_blob(h)) = h`.

## Layout

| Offset | Size | Field | Notes |
|---|---|---|---|
| 0 | 4 | magic | ASCII `RPHG` (`52 50 48 47`) |
| 4 | 1 | version | `1` |
| 5 | 1 | priority | `0` = seb, `1` = spc |
| 6 | 2 | reserved | `0` |
| 8 | 4 | dim | u32, d >= 1 |
| 12 | 4 | max_depth | u32, D in 0..127 |
| 16 | 8 | threshold | f64, not NaN |
| 24 | 8 | n | u64, points in the root box (= sum of cell counts) |
| 32 | 8 | n_skipped | u64, rows outside the box, with NaN or NULL coordinates |
| 40 | 8·d | lo | f64[d] |
| 40 + 8d | 8·d | hi | f64[d] |
| 40 + 16d | 8 | n_cells | u64 |
| 48 + 16d | 24·n_cells | cells | (label_low u64, label_high u64, count u64) each |
| ... | 8 | n_leaves | u64 |
| ... | 24·n_leaves | leaves | (label_low u64, label_high u64, count u64) each |

The blob ends at the last leaf.

A label is a node of the binary tree: root = 1, left child = 2n, right child = 2n + 1. Its depth is the
index of its most significant bit. It is stored as `label_low + 2^64 · label_high`, the same value as SQL
`UHUGEINT`.

- **cells** is the sufficient statistic: the depth-D cells with their counts, sorted by label (which, at
  one depth, is left-to-right order). Merging two histograms adds the counts per label, which is exact.
  Thresholded leaves alone would not be (NOTES.md, Decisions 4).
- **leaves** is the tree being described, left to right: the threshold tree as built, or a coarsened tree
  chosen by `rp_select`. Leaf depth, volume (`root_volume · 2^-depth`) and density (`count / (n · volume)`)
  are derived, not stored.

## Validation on read

`rp_from_blob` rejects with an error, and never crashes on, any blob that is not exactly of this form:

- wrong magic, unknown version, unknown priority, or non-zero reserved bytes;
- d = 0, D > 127, or a root box `rp_cell` would reject (non-finite values, lo >= hi, a width or midpoint
  that overflows, or a cell volume outside DOUBLE's range);
- a truncated blob, an entry count larger than the bytes left, or trailing bytes;
- cells not strictly increasing, not at depth D, with count 0, or whose counts do not sum to n;
- leaves that do not partition the cells: each leaf must cover a contiguous run of cells (its descendants
  at depth D), the runs must be in order and cover every cell, each leaf's count must equal its run's sum,
  and no leaf may be deeper than D or empty.

The core tests try every truncation of a valid blob and 2000 random bit flips (`test/core/test_hist.cpp`,
under AddressSanitizer).

## Versioning

A reader accepts only the versions it knows. A format change bumps the version byte. Version 1 has no
optional fields. Deeper trees (D > 127, TODO: BIT/BLOB labels) will need a new version.
