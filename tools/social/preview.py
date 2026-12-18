"""The repository's social preview image (1280 x 640, GitHub's size) from a real rp histogram.

    make social_preview      # writes .github/social-preview.png

A 2-d Gaussian mixture is histogrammed by the extension (rp_histogram, SEB), and its leaves are drawn as the
boxes of the regular paving, shaded by density. Each leaf's box is rebuilt from its label: the bits below the
leading 1 are the left (0) / right (1) choices from the root, and in [0, 1]^2 the splits alternate x, y (the
first widest side, ties to the lowest index). Everything that matters stays 40 px inside the edges.
"""

import sys

import matplotlib

import duckdb

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.colors import LogNorm
from matplotlib.patches import Rectangle

W, H, DPI = 1280, 640, 100
SAFE = 40  # px kept clear on every side

POINTS = """
SELECT [0.25 + 0.25 * (i % 3) + 0.08 * sqrt(-2 * ln(u1)) * cos(2 * pi() * u2),
        0.30 + 0.20 * (i % 3) + 0.09 * sqrt(-2 * ln(u3)) * sin(2 * pi() * u4)] AS x
FROM (SELECT i, ((hash(i * 256 + 1) % 2147483629) + 1) / 2147483630.0 AS u1,
                ((hash(i * 256 + 2) % 2147483629) + 1) / 2147483630.0 AS u2,
                ((hash(i * 256 + 3) % 2147483629) + 1) / 2147483630.0 AS u3,
                ((hash(i * 256 + 4) % 2147483629) + 1) / 2147483630.0 AS u4
      FROM range(400000) r(i))
"""


def leaves(extension: str) -> list[tuple[int, float]]:
    """(label, density) of every leaf of the histogram."""
    con = duckdb.connect(config={"allow_unsigned_extensions": "true"})
    con.load_extension(extension)
    con.execute(
        f"CREATE TABLE h AS SELECT rp_histogram(x, [0.0, 0.0], [1.0, 1.0], 30, threshold := 700) AS h FROM ({POINTS})"
    )
    rows = con.execute("SELECT label::VARCHAR, density FROM rp_leaves((SELECT h FROM h))").fetchall()
    return [(int(label), density) for label, density in rows]


def box(label: int) -> tuple[float, float, float, float]:
    """(x, y, width, height) of a label's cell in [0, 1]^2."""
    lo, hi = [0.0, 0.0], [1.0, 1.0]
    for k, bit in enumerate(bin(label)[3:]):
        axis = k % 2
        mid = (lo[axis] + hi[axis]) / 2
        if bit == "1":
            lo[axis] = mid
        else:
            hi[axis] = mid
    return lo[0], lo[1], hi[0] - lo[0], hi[1] - lo[1]


def draw(cells: list[tuple[int, float]], out: str) -> None:
    ink, paper, muted = "#1d1b17", "#faf7f0", "#5f5a50"
    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI, facecolor=paper)

    # the paving: a square inside the safe area on the left
    side = H - 2 * (SAFE + 24)
    ax = fig.add_axes([(SAFE + 24) / W, (SAFE + 24) / H, side / W, side / H])
    positive = [d for _, d in cells if d > 0]
    norm = LogNorm(vmin=min(positive), vmax=max(positive))
    rects = PatchCollection(
        [Rectangle(box(label)[:2], *box(label)[2:]) for label, _ in cells],
        cmap="magma_r",
        norm=norm,
        edgecolor=paper,
        linewidth=0.5,
    )
    rects.set_array([max(d, norm.vmin) for _, d in cells])
    # the root box: leaves with no point are not listed, so it shows through as the lowest density
    ax.add_patch(Rectangle((0, 0), 1, 1, facecolor=plt.get_cmap("magma_r")(0.0), edgecolor=muted, linewidth=0.8))
    ax.add_collection(rects)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.axis("off")

    # the text on the right
    left = (SAFE + 24 + side + 56) / W
    fig.text(left, 0.70, "duckdb-rp", fontsize=58, fontweight="bold", color=ink, family="DejaVu Sans")
    fig.text(left, 0.59, "Adaptive multivariate histograms", fontsize=25, color=ink, family="DejaVu Sans")
    fig.text(left, 0.53, "as regular pavings, in DuckDB", fontsize=25, color=ink, family="DejaVu Sans")
    fig.text(
        left, 0.40, "SELECT rp_histogram(x, lo, hi, D) FROM points", fontsize=15, color=muted, family="DejaVu Sans Mono"
    )
    fig.text(
        left,
        0.20,
        f"{len(cells):,} leaves of 400,000 points\nSainudiin, Tucker & Wiklund (arXiv:2012.14847)",
        fontsize=14,
        color=muted,
        family="DejaVu Sans",
        linespacing=1.6,
    )
    fig.savefig(out, dpi=DPI, facecolor=paper)


if __name__ == "__main__":
    extension, out = sys.argv[1], sys.argv[2]
    draw(leaves(extension), out)
    print(f"wrote {out}")
