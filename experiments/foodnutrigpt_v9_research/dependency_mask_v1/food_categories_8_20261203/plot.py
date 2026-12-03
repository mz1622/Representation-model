"""Redraw the paired UMAP from the released points. No model or fitting required."""
import argparse
import csv
import gzip
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parent
COLORS = {
    "Meat": "#CB3C3D",
    "Grains, legumes, nuts and oilseeds": "#DE9208",
    "Vegetables": "#159453",
    "Fish and seafood": "#176EB4",
    "Fruit": "#8751BD",
    "Dairy": "#00A8BB",
    "Fats and oils": "#69432D",
    "Sugar and desserts": "#EE5199",
}


def draw(output, legend):
    with gzip.open(ROOT / "points.csv.gz", "rt", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 24284 or set(r["category"] for r in rows) != set(COLORS):
        raise ValueError("Expected 24,284 points from eight food categories")
    if Counter(r["split"] for r in rows) != {"train": 19573, "internal": 2421, "external": 2290}:
        raise ValueError("Unexpected split counts")
    counts = Counter(r["category"] for r in rows)
    colors = np.array([COLORS[r["category"]] for r in rows])
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams["font.family"] = "Arial" if "Arial" in fonts else "DejaVu Sans"
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, prefix, title in zip(axes, ("cls", "pca"), ("CLS", "PCA")):
        xy = np.array([[r[prefix + "_x"], r[prefix + "_y"]] for r in rows], dtype=np.float32)
        if not np.isfinite(xy).all():
            raise ValueError("Non-finite point coordinates")
        ax.scatter(*xy.T, c=colors, s=2.4, lw=0, alpha=0.84)
        ax.set_aspect("equal", adjustable="box")
        ax.axis("off")
        ax.margins(0.028)
        ax.set_title(title)
    if legend:
        handles = [Line2D([], [], marker="o", color=v, lw=0, markersize=6,
                          label=f"{k} ({counts[k]:,})") for k, v in COLORS.items()]
        fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False,
                   fontsize=9, columnspacing=1.5, handletextpad=0.35)
        fig.tight_layout(rect=(0, 0.115, 1, 1))
    else:
        fig.tight_layout()
    fig.savefig(output, dpi=95 if not legend else 220)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("redrawn.png"))
    parser.add_argument("--legend", action="store_true")
    args = parser.parse_args()
    draw(args.output, args.legend)
