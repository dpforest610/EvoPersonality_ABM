"""English paper figure 8: ring local placement vs shuffle, m=4,8,16,32,
2x2 panels (kin assortment, cooperation rate, K_out mean, beta_ctx(K_out)).

Point = seed median (gen>=2000), whiskers = seed interquartile range
(25th-75th percentile across the 50 seeds), local (blue) vs shuffle
(orange) side by side per m. A "*" above each m marks a Holm-corrected
(across the 4 m's, within each panel/metric) Mann-Whitney significant
difference between local and shuffle at that m -- same convention as
scripts/analyze_local_placement_full.py's own section B/C.

Reuses analyze_local_placement_full.py's loaders/regression/stats
helpers via importlib (established project convention for these
standalone analysis scripts) -- does not duplicate them. The only new
metric here is kin assortment (k_out_assortativity), read directly from
the existing timeseries.csv column (already used the same way in
scripts/analyze_local_competition.py).

Usage:
    python3 scripts/plot_fig08_ring_local_vs_shuffle_en.py
"""

import csv
import importlib.util
from pathlib import Path

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("analyze_local_placement_full", SCRIPTS_DIR / "analyze_local_placement_full.py")
full_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(full_mod)

LOCAL_ROOT = Path("scripts/output/local_placement_sweep")
SHUFFLE_ROOT = Path("scripts/output/local_placement_sweep_shuffle_replay")
K_VALUES = [4, 8, 16, 32]
SEEDS = list(range(50))
STEADY_STATE_MIN_GEN = full_mod.STEADY_STATE_MIN_GEN  # 2000
OUT_DIR = Path("docs/figures_en")

LOCAL_COLOR = "#2a78d6"
SHUFFLE_COLOR = "#eb6834"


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


def collect_metric_values(root: Path, k: int) -> dict:
    """{metric: [per-seed values, 50 seeds]} for one (condition, k)."""
    kinship, coop, kout, beta_ctx_kout = [], [], [], []
    for s in SEEDS:
        sweep_dir = root / f"k{k}"
        env = full_mod.seed_mean_env(sweep_dir, s, STEADY_STATE_MIN_GEN)
        kinship.append(seed_mean_kinship(sweep_dir, s, STEADY_STATE_MIN_GEN))
        coop.append(env["cooperation_rate"])
        kout.append(env["mean_k_out"])
        betas = full_mod.seed_median_context_betas(sweep_dir, s, STEADY_STATE_MIN_GEN)
        beta_ctx_kout.append(betas["beta_ctx_kout"])
    return {
        "kinship": np.array(kinship),
        "cooperation_rate": np.array(coop),
        "mean_k_out": np.array(kout),
        "beta_ctx_kout": np.array(beta_ctx_kout),
    }


def iqr(values: np.ndarray):
    med = float(np.nanmedian(values))
    q1 = float(np.nanpercentile(values, 25))
    q3 = float(np.nanpercentile(values, 75))
    return med, med - q1, q3 - med


PANELS = [
    ("kinship", "Kin assortment\n(K_out correlation between partners)"),
    ("cooperation_rate", "Cooperation rate"),
    ("mean_k_out", "K_out average"),
    ("beta_ctx_kout", "Neighbor effect of K_out (β_ctx(K_out))"),
]


def main():
    print("Loading per-seed values for k=4,8,16,32, local and shuffle...", flush=True)
    data = {}
    for k in K_VALUES:
        data[("local", k)] = collect_metric_values(LOCAL_ROOT, k)
        data[("shuffle", k)] = collect_metric_values(SHUFFLE_ROOT, k)
        print(f"  k={k} done", flush=True)

    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams["font.family"] = "DejaVu Sans"
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    axes = axes.flatten()

    print("\n" + "=" * 100)
    print("Fig.8 data table (seed median [IQR], n=50) and Holm-corrected local-vs-shuffle tests")
    print("=" * 100)

    for ax, (metric, title) in zip(axes, PANELS):
        raw_p = []
        rows = []
        for k in K_VALUES:
            local_vals = data[("local", k)][metric]
            shuffle_vals = data[("shuffle", k)][metric]
            _, p, _ = full_mod.mannwhitney_effect(local_vals, shuffle_vals)
            raw_p.append(p)
            rows.append((k, local_vals, shuffle_vals))
        holm_p = full_mod.holm_correction(np.array(raw_p))

        print(f"\n--- {metric} ---")
        x_positions = np.arange(len(K_VALUES))
        offset = 0.12
        for i, ((k, local_vals, shuffle_vals), hp) in enumerate(zip(rows, holm_p)):
            lmed, llo, lhi = iqr(local_vals)
            smed, slo, shi = iqr(shuffle_vals)
            xi = x_positions[i]
            ax.errorbar(xi - offset, lmed, yerr=[[llo], [lhi]], fmt="o", color=LOCAL_COLOR,
                        capsize=4, markersize=7, label="local placement" if i == 0 else None)
            ax.errorbar(xi + offset, smed, yerr=[[slo], [shi]], fmt="o", color=SHUFFLE_COLOR,
                        capsize=4, markersize=7, label="shuffled" if i == 0 else None)
            sig = hp < 0.05
            print(f"  m={k}: local median={lmed:+.4f} [IQR {lmed-llo:+.4f}, {lmed+lhi:+.4f}]  "
                  f"shuffle median={smed:+.4f} [IQR {smed-slo:+.4f}, {smed+shi:+.4f}]  "
                  f"Holm_p={hp:.4f} {'*' if sig else 'n.s.'}")
            if sig:
                y_top = max(lmed + lhi, smed + shi)
                ax.text(xi, y_top, "*", ha="center", va="bottom", fontsize=16, color="black")

        ax.set_xticks(x_positions)
        ax.set_xticklabels([f"m={k}" for k in K_VALUES])
        ax.set_title(title, fontsize=11)
        ax.axhline(0, color="#999999", linewidth=0.8, linestyle=":", zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(loc="best", fontsize=9)

    fig.suptitle("Ring model: local placement vs shuffle, m=4,8,16,32 (gen≥2000, seed median, n=50)", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.96))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        out_path = OUT_DIR / f"fig08_en.{ext}"
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
        print(f"\nwrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
