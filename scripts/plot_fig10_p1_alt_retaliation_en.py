"""English paper figure 10: ring shuffle vs local placement, alternation
count and retaliation rate against TFT/GRA/RAN opponents (P1, from
docs/exploratory_spatial_network/p1_alt_retaliation.csv -- B=shuffle,
C=local placement, 50 seeds each, m=8, global competition).

Two panels, value labels on every bar. Legend: shuffled / local
placement.

Usage:
    python3 scripts/plot_fig10_p1_alt_retaliation_en.py
"""

import csv
from pathlib import Path

DATA_PATH = Path("docs/exploratory_spatial_network/p1_alt_retaliation.csv")
OUT_DIR = Path("docs/figures_en")

OPPONENTS = ["TFT", "GRA", "RAN"]
SHUFFLE_COLOR = "#eb6834"
LOCAL_COLOR = "#2a78d6"

PANELS = [
    ("alt_count", "Number of alternations (20 rounds)"),
    ("retaliation", "Retaliation rate\n(defection right after being exploited, i.e., after S)"),
]


def load_data():
    rows = {}
    with open(DATA_PATH) as f:
        for row in csv.DictReader(f):
            rows[(row["opponent"], row["metric"])] = row
    return rows


def main():
    rows = load_data()

    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams["font.family"] = "DejaVu Sans"
    import matplotlib.pyplot as plt
    import numpy as np

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))

    for ax, (metric, title) in zip(axes, PANELS):
        x = np.arange(len(OPPONENTS))
        width = 0.35
        shuffle_vals = [float(rows[(opp, metric)]["b_mean"]) for opp in OPPONENTS]
        local_vals = [float(rows[(opp, metric)]["c_mean"]) for opp in OPPONENTS]

        bars_shuffle = ax.bar(x - width / 2, shuffle_vals, width, label="shuffled", color=SHUFFLE_COLOR)
        bars_local = ax.bar(x + width / 2, local_vals, width, label="local placement", color=LOCAL_COLOR)

        for bars in (bars_shuffle, bars_local):
            for b in bars:
                h = b.get_height()
                ax.text(b.get_x() + b.get_width() / 2, h, f"{h:.2f}", ha="center", va="bottom", fontsize=9)

        ax.set_xticks(x)
        ax.set_xticklabels([f"vs {opp}" for opp in OPPONENTS])
        ax.set_title(title, fontsize=11)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_ylim(0, max(shuffle_vals + local_vals) * 1.18)

    fig.suptitle("Ring model, m=8, global competition: shuffle vs local placement (50 lineages each)", fontsize=12)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.94), ncol=2, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.88))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        out_path = OUT_DIR / f"fig10_en.{ext}"
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
        print(f"wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
