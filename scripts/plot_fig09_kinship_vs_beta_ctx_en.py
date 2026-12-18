"""English paper figure 9: kin assortment (x) vs beta_ctx(K_out) (y) --
ring local placement (m=4,8,16,32, global competition), the N=1000 2D
scent-movement lattice (M0/M1/M2/M1-low/M2-low), and the local-
competition point (ring, m=8).

Ring m=4,8,16,32 points: computed here from scripts/output/
local_placement_sweep/ via analyze_local_placement_full.py's own
helpers (same values as fig8; no new computation). A dotted
least-squares line is fit through just these 4 points.

N=1000 lattice points (M0/M1/M2/M1-low/M2-low): isolated-individual-
excluded values, read directly from docs/SCENT_MODEL_N1000_RESULTS.md's
own committed tables (section D's N=1000 columns, and section 3's A2/
B(a)-equivalent tables) -- not recomputed here, since the raw N=1000
per-agent logs this would need are Mac-local only.

Local-competition point (ring, m=8): kin assortment and the expected-
offspring beta_ctx(K_out), from docs/LOCAL_COMPETITION_RESULTS.md
(already independently re-verified against the merged production data
in that doc's own commit).

Usage:
    python3 scripts/plot_fig09_kinship_vs_beta_ctx_en.py
"""

import importlib.util
from pathlib import Path

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("analyze_local_placement_full", SCRIPTS_DIR / "analyze_local_placement_full.py")
full_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(full_mod)

LOCAL_ROOT = Path("scripts/output/local_placement_sweep")
K_VALUES = [4, 8, 16, 32]
SEEDS = list(range(50))
STEADY_STATE_MIN_GEN = full_mod.STEADY_STATE_MIN_GEN  # 2000
OUT_DIR = Path("docs/figures_en")


def seed_mean_kinship(sweep_dir: Path, seed: int, min_gen: int) -> float:
    rows = full_mod.load_timeseries(sweep_dir / f"seed_{seed}_timeseries.csv")
    total, count = 0.0, 0
    for row in rows:
        if int(row["generation"]) < min_gen:
            continue
        v = row.get("k_out_assortativity", "")
        if v == "":
            continue
        total += float(v)
        count += 1
    return total / count if count else float("nan")


def ring_point(k: int):
    sweep_dir = LOCAL_ROOT / f"k{k}"
    kinship = np.nanmedian([seed_mean_kinship(sweep_dir, s, STEADY_STATE_MIN_GEN) for s in SEEDS])
    betas = [full_mod.seed_median_context_betas(sweep_dir, s, STEADY_STATE_MIN_GEN)["beta_ctx_kout"] for s in SEEDS]
    beta_ctx_kout = np.nanmedian(betas)
    return float(kinship), float(beta_ctx_kout)


# docs/SCENT_MODEL_N1000_RESULTS.md's own committed tables (isolated-excluded,
# "official" values -- section D for M0/M1/M2, section 3 A2/B(a)-equiv for
# M1-low/M2-low). Not recomputed: the raw N=1000 per-agent logs are Mac-local.
N1000_POINTS = {
    "M0": dict(kinship=0.443821, beta_ctx_kout=-0.006036, marker="D", label="M0 (stationary)"),
    "M1": dict(kinship=0.190498, beta_ctx_kout=-0.000376, marker="s", label="random movement (M1/M1-low)"),
    "M1-low": dict(kinship=0.403532, beta_ctx_kout=-0.005825, marker="s", label=None),
    "M2": dict(kinship=0.165458, beta_ctx_kout=-0.002170, marker="^", label="payoff-based movement (M2/M2-low)"),
    "M2-low": dict(kinship=0.386090, beta_ctx_kout=-0.006158, marker="^", label=None),
}

# docs/LOCAL_COMPETITION_RESULTS.md (ring, m=8, expected-offspring fitness)
LOCAL_COMPETITION_POINT = dict(kinship=0.33453, beta_ctx_kout=-0.00010)


def main():
    print("Computing ring m=4,8,16,32 points from scripts/output/local_placement_sweep/ ...", flush=True)
    ring_points = {k: ring_point(k) for k in K_VALUES}
    for k, (x, y) in ring_points.items():
        print(f"  m={k}: kinship={x:+.5f} beta_ctx_kout={y:+.5f}", flush=True)

    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams["font.family"] = "DejaVu Sans"
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 6.5))

    ring_x = np.array([ring_points[k][0] for k in K_VALUES])
    ring_y = np.array([ring_points[k][1] for k in K_VALUES])
    slope, intercept = np.polyfit(ring_x, ring_y, 1)
    line_x = np.linspace(min(ring_x.min(), LOCAL_COMPETITION_POINT["kinship"]) - 0.03, ring_x.max() + 0.03, 100)
    ax.plot(line_x, slope * line_x + intercept, linestyle=":", color="#444444", linewidth=1.5, zorder=1,
             label="ring local placement, regression (m=4,8,16,32)")

    ax.scatter(ring_x, ring_y, marker="o", s=80, color="#2a78d6", zorder=3,
               label="ring local placement, global competition (m=4,8,16,32)")
    for k in K_VALUES:
        x, y = ring_points[k]
        ax.annotate(f"m={k}", (x, y), textcoords="offset points", xytext=(6, 6), fontsize=9, color="#2a78d6")

    seen_labels = set()
    for name, d in N1000_POINTS.items():
        label = d["label"]
        if label is not None and label not in seen_labels:
            seen_labels.add(label)
        else:
            label = None
        color = "#7a7a7a" if d["marker"] == "D" else ("#c23b22" if d["marker"] == "s" else "#2e8b57")
        ax.scatter(d["kinship"], d["beta_ctx_kout"], marker=d["marker"], s=90, color=color, zorder=3, label=label)
        ax.annotate(name, (d["kinship"], d["beta_ctx_kout"]), textcoords="offset points", xytext=(6, -10), fontsize=8, color=color)

    ax.scatter(
        LOCAL_COMPETITION_POINT["kinship"], LOCAL_COMPETITION_POINT["beta_ctx_kout"],
        marker="o", s=140, facecolors="white", edgecolors="black", linewidths=1.8, zorder=4,
        label="local competition (ring, m=8)",
    )
    ax.annotate(
        "local competition", (LOCAL_COMPETITION_POINT["kinship"], LOCAL_COMPETITION_POINT["beta_ctx_kout"]),
        textcoords="offset points", xytext=(8, 8), fontsize=9, color="black",
    )

    ax.axhline(0, color="#bbbbbb", linewidth=0.8, linestyle="-", zorder=0)
    ax.set_xlabel("Kin assortment (K_out correlation between partners)")
    ax.set_ylabel("Neighbor effect of K_out (β_ctx(K_out))")
    ax.set_title("Kin assortment vs neighbor effect of K_out\nring (1D) and N=1,000 scent-movement lattice (2D)")
    ax.legend(loc="upper right", fontsize=8.5, framealpha=1.0)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        out_path = OUT_DIR / f"fig09_en.{ext}"
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
        print(f"wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
