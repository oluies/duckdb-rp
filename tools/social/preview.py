"""The social preview card (1280 x 640, GitHub's size) from a real rp histogram.

    make social_preview      # writes .github/social-preview.png and website/static/img/social-card.png

Two million points on a two-armed spiral are histogrammed by the extension (rp_histogram, SEB) on the box
[0, 2] x [0, 1], and its leaves are drawn as the boxes of the regular paving, coloured by density. Each leaf's box
is rebuilt from its label: the bits below the leading 1 are the left (0) / right (1) choices from the root.
"""

import sys

import matplotlib

import duckdb

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.patches import Rectangle

W, H, DPI, N = 1280, 640, 100, 2_000_000
PAPER, INK, MUTED = "#0f0d1a", "#ffffff", "#c9c3dc"
CMAP = LinearSegmentedColormap.from_list(
    "rp", ["#17132b", "#2c1a55", "#6a1f7c", "#b5367a", "#f0605d", "#feb078", "#fdf6b5"]
)

POINTS = f"""
SELECT [1.47 + 0.95 * r * cos(a) + 0.015 * (0.4 + 3 * r) * g1, 0.5 + 0.78 * r * sin(a) + 0.015 * (0.4 + 3 * r) * g2] AS x
FROM (SELECT 0.50 * sqrt(u1) * u1 ** 0.25 AS r, 7.5 * sqrt(u1) + pi() * (i % 2) AS a,
             sqrt(-2 * ln(u2)) * cos(2 * pi() * u3) * 1.6 AS g1, sqrt(-2 * ln(u2)) * sin(2 * pi() * u3) * 1.6 AS g2
      FROM (SELECT i, {", ".join(f"((hash(i * 256 + {k}) % 2147483629) + 1) / 2147483630.0 AS u{k}" for k in (1, 2, 3))}
            FROM range({N}) r(i)))
"""


def leaves(extension: str) -> list[tuple[int, float]]:
    con = duckdb.connect(config={"allow_unsigned_extensions": "true"})
    con.load_extension(extension)
    rows = con.execute(f"""
        WITH h AS (SELECT rp_histogram(x, [0.0, 0.0], [2.0, 1.0], 30, threshold := 1500, keep_cells := false) AS h
                   FROM ({POINTS}))
        SELECT label::VARCHAR, density FROM rp_leaves((SELECT h FROM h))""").fetchall()
    return [(int(label), density) for label, density in rows]


def box(label: int) -> tuple[float, float, float, float]:
    """(x, y, width, height) of a label's cell: halve the first widest side at every bit."""
    lo, hi = [0.0, 0.0], [2.0, 1.0]
    for bit in bin(label)[3:]:
        axis = 0 if hi[0] - lo[0] >= hi[1] - lo[1] else 1
        (lo if bit == "1" else hi)[axis] = (lo[axis] + hi[axis]) / 2
    return lo[0], lo[1], hi[0] - lo[0], hi[1] - lo[1]


def draw(cells: list[tuple[int, float]], out: str) -> None:
    fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI, facecolor=PAPER)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 2), ylim=(0, 1))
    ax.axis("off")
    d = [density for _, density in cells]
    rects = PatchCollection(
        [Rectangle(b[:2], *b[2:]) for b in (box(label) for label, _ in cells)],
        cmap=CMAP,
        norm=LogNorm(min(d), max(d)),
        edgecolor=PAPER,
        linewidth=0.6,
    )
    rects.set_array(d)
    ax.add_collection(rects)
    # darken towards the left, so the text stays readable over the paving
    fade = LinearSegmentedColormap.from_list(
        "fade",
        [
            (0, (*matplotlib.colors.to_rgb(PAPER), 0.97)),
            (0.55, (*matplotlib.colors.to_rgb(PAPER), 0.86)),
            (1, (*matplotlib.colors.to_rgb(PAPER), 0.0)),
        ],
    )
    ax.imshow([[k / 255 for k in range(256)]], cmap=fade, extent=(0, 1.08, 0, 1), aspect="auto", zorder=2)
    font = {"family": ["Helvetica Neue", "DejaVu Sans"], "zorder": 3}
    ax.text(0.095, 0.66, "duckdb-rp", fontsize=74, fontweight="bold", color=INK, **font)
    ax.text(
        0.10,
        0.475,
        "Adaptive multivariate\nhistograms in SQL",
        fontsize=33,
        color=INK,
        linespacing=1.3,
        va="center",
        **font,
    )
    ax.text(
        0.10,
        0.27,
        "rp_histogram(x, lo, hi, D)",
        fontsize=20,
        color="#feb078",
        zorder=3,
        family=["Menlo", "DejaVu Sans Mono"],
    )
    ax.text(0.10, 0.165, f"{N // 1_000_000} million points, {len(cells):,} boxes", fontsize=20, color=MUTED, **font)
    # the references, kept in the dark left half: the estimator's paper, and the book SparkDensityTree v0.2.0 builds on
    ax.text(0.10, 0.075, "After Sainudiin, Tucker & Wiklund, arXiv:2012.14847,\nand the book ScaSCatBiT (vake.works)",
            fontsize=14, color=MUTED, linespacing=1.35, va="center", **font)
    fig.savefig(out, dpi=DPI, facecolor=PAPER)


if __name__ == "__main__":
    draw(leaves(sys.argv[1]), sys.argv[2])
    print(f"wrote {sys.argv[2]}")
