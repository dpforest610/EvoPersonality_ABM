"""Local-competition experiment: compares "local competition" (new,
docs/DECISION_local_competition.md) against the existing local-placement
(global competition) and shuffle conditions, all at k=8.

Reuses scripts/analyze_local_placement_full.py's own functions (loaded
as a module, not duplicated) for: loading individual_log.csv/
timeseries.csv, the Heisler & Damuth (1987) context-analysis regression
(context_lande_arnold), per-seed median aggregation, Mann-Whitney +
Holm correction. This script only adds what's new: the expected-
offspring fitness definition (b) for the local-competition condition,
and the two comparisons (local-competition vs existing-local,
local-competition vs existing-shuffle).

Metrics (gen>=2000, seed median, n=50 seeds per condition):
  - mean_k_out, mean_k_self, cooperation_rate, k_out_assortativity
    ("kinship" -- correlation between actually-dueled partners' K_out)
    from timeseries.csv -- unaffected by fitness definition.
  - beta_self(K_self/K_out), beta_ctx(K_self/K_out) -- computed with
    BOTH fitness definitions for local-competition:
      (a) payoff-based (same as existing conditions) -- used for the
          statistical comparison against existing-local/existing-shuffle,
          since those conditions only have this definition.
      (b) expected-offspring-count (primary; see docs/
          DECISION_local_competition.md) -- reported descriptively,
          not statistically tested against (a)-based values elsewhere
          (different fitness definitions aren't a fair Mann-Whitney
          comparison).

Primary judgment: mean_k_out, local-competition vs existing-local and
vs existing-shuffle (Mann-Whitney U, Holm-corrected across the 2
comparisons). cooperation_rate, k_out_assortativity, and all four betas
((a)-based only) are reported the same way as secondary/reference
comparisons (their own Holm correction across their own 2 comparisons
each, not pooled with the primary one).

Usage (run only once scripts/run_local_placement_sweep.py --competition
local --k-values 8 has completed all 50 seeds -- checked below):
    python3 scripts/analyze_local_competition.py
"""

import csv
import importlib.util
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
_full_spec = importlib.util.spec_from_file_location("analyze_local_placement_full", SCRIPTS_DIR / "analyze_local_placement_full.py")
full_mod = importlib.util.module_from_spec(_full_spec)
sys.modules["analyze_local_placement_full"] = full_mod
_full_spec.loader.exec_module(full_mod)

LOCAL_COMPETITION_ROOT = Path("scripts/output/local_placement_sweep_local_competition")
EXISTING_LOCAL_ROOT = Path("scripts/output/local_placement_sweep")
EXISTING_SHUFFLE_ROOT = Path("scripts/output/local_placement_sweep_shuffle_replay")
K = 8
SEEDS = list(range(50))
STEADY_STATE_MIN_GEN = full_mod.STEADY_STATE_MIN_GEN  # 2000


def ring_candidate_pools(population_size: int, k: int):
    """Same construction as evopersonality_abm.spatial.
    local_competition_candidate_pools (duplicated here, not imported,
    since this is an analysis script reading logged CSVs by agent_index
    -- agent_index IS the ring position for placement="local", so this
    needs no simulation-side state, just the same geometry)."""
    half_before = k // 2
    half_after = k - half_before
    offsets = list(range(1, half_after + 1)) + list(range(-half_before, 0))
    return [[i] + [(i + o) % population_size for o in offsets] for i in range(population_size)]


def load_individual_log_with_agent_index(path):
    """Like analyze_local_placement_full.load_individual_log, but keeps
    agent_index (needed for the expected-offspring fitness calculation,
    which the existing loader doesn't need and doesn't keep)."""
    by_gen = defaultdict(lambda: {"agent_index": [], "k_out": [], "k_self": [], "payoff": [],
                                   "opp_k_self": [], "opp_k_out": []})
    with open(path) as f:
        for row in csv.DictReader(f):
            gen = int(row["generation"])
            g = by_gen[gen]
            g["agent_index"].append(int(row["agent_index"]))
            g["k_out"].append(float(row["k_out"]))
            g["k_self"].append(float(row["k_self"]))
            g["payoff"].append(float(row["payoff"]))
            g["opp_k_self"].append(float(row["opponent_mean_k_self"]))
            g["opp_k_out"].append(float(row["opponent_mean_k_out"]))
    return by_gen


def expected_offspring_counts(agent_index, payoff, k):
    """fitness definition (b): E[offspring_j] for each row j, given this
    generation's agent_index (= ring/seat position, placement="local")
    and payoff (= per-round-average payoff, the roulette weight).
    docs/DECISION_local_competition.md's candidate-set symmetry (even k)
    means "seats where j is a candidate" == "j's own candidate pool"."""
    population_size = len(agent_index)
    pools = ring_candidate_pools(population_size, k)
    payoff_by_seat = {a: p for a, p in zip(agent_index, payoff)}
    pool_weight_sum = {s: sum(payoff_by_seat[c] for c in pools[s]) for s in range(population_size)}
    out = []
    for j_row, seat in enumerate(agent_index):
        total = sum(payoff_by_seat[seat] / pool_weight_sum[s] for s in pools[seat])
        out.append(total)
    return out


def context_lande_arnold_with_fitness(k_self, k_out, opp_k_self, opp_k_out, fitness):
    """Same regression as analyze_local_placement_full.context_lande_arnold,
    but takes a pre-computed (already seed-relative) fitness array
    instead of deriving it from payoff -- lets the same Heisler & Damuth
    (1987) linear model be run with the expected-offspring fitness (b)."""
    def standardize(v):
        v = np.asarray(v)
        sd = np.std(v)
        return (v - np.mean(v)) / sd if sd > 0 else np.zeros_like(v)

    z1_self, z2_self = standardize(k_self), standardize(k_out)
    z1_ctx, z2_ctx = standardize(opp_k_self), standardize(opp_k_out)
    w = np.asarray(fitness, dtype=float)
    w = w / np.mean(w)
    X = np.column_stack([np.ones_like(z1_self), z1_self, z2_self, z1_ctx, z2_ctx])
    coef, _, _, _ = np.linalg.lstsq(X, w, rcond=None)
    return coef[1], coef[2], coef[3], coef[4]


def seed_median_context_betas_both_fitness(sweep_dir, seed, min_gen, k):
    """Like analyze_local_placement_full.seed_median_context_betas, but
    returns both fitness-(a) (payoff-based) and fitness-(b) (expected-
    offspring) betas for one seed of the local-competition condition."""
    by_gen = load_individual_log_with_agent_index(Path(sweep_dir) / f"seed_{seed}_individual_log.csv")
    names = ["beta_self_kself", "beta_self_kout", "beta_ctx_kself", "beta_ctx_kout"]
    per_gen_a = {n: [] for n in names}
    per_gen_b = {n: [] for n in names}
    for gen, g in by_gen.items():
        if gen < min_gen:
            continue
        if (len(set(g["k_self"])) < 2 or len(set(g["k_out"])) < 2 or len(set(g["payoff"])) < 2
                or len(set(g["opp_k_self"])) < 2 or len(set(g["opp_k_out"])) < 2):
            continue
        betas_a = full_mod.context_lande_arnold(g["k_self"], g["k_out"], g["opp_k_self"], g["opp_k_out"], g["payoff"])
        expected_offspring = expected_offspring_counts(g["agent_index"], g["payoff"], k)
        betas_b = context_lande_arnold_with_fitness(g["k_self"], g["k_out"], g["opp_k_self"], g["opp_k_out"], expected_offspring)
        for n, b in zip(names, betas_a):
            per_gen_a[n].append(b)
        for n, b in zip(names, betas_b):
            per_gen_b[n].append(b)
    a = {n: (np.median(v) if v else np.nan) for n, v in per_gen_a.items()}
    b = {n: (np.median(v) if v else np.nan) for n, v in per_gen_b.items()}
    return a, b


def check_complete(root, k, seeds):
    n = 0
    for s in seeds:
        agg = root / f"k{k}" / f"seed_{s}_timeseries.csv"
        ind = root / f"k{k}" / f"seed_{s}_individual_log.csv"
        if agg.exists() and ind.exists():
            n += 1
    return n


def compare_two(label_a, vals_a, label_b, vals_b):
    stat, p, r = full_mod.mannwhitney_effect(vals_a, vals_b)
    return {"label_a": label_a, "label_b": label_b,
            "median_a": np.nanmedian(vals_a), "median_b": np.nanmedian(vals_b),
            "U": stat, "p": p, "r": r}


def main():
    missing = []
    for label, root in [("local_competition", LOCAL_COMPETITION_ROOT),
                         ("existing_local", EXISTING_LOCAL_ROOT),
                         ("existing_shuffle", EXISTING_SHUFFLE_ROOT)]:
        n = check_complete(root, K, SEEDS)
        print(f"{label} k={K}: {n}/{len(SEEDS)}")
        if n < len(SEEDS):
            missing.append(label)
    if missing:
        print(f"\nNot yet complete: {missing}. Stopping -- run this only after all three are fully done.")
        return
    print()

    # ---------------------------------------------------------------- environment-table metrics
    env_metrics = ["mean_k_out", "mean_k_self", "cooperation_rate", "k_out_assortativity"]
    env_vals = {"local_competition": defaultdict(list), "existing_local": defaultdict(list), "existing_shuffle": defaultdict(list)}
    for label, root in [("local_competition", LOCAL_COMPETITION_ROOT),
                         ("existing_local", EXISTING_LOCAL_ROOT),
                         ("existing_shuffle", EXISTING_SHUFFLE_ROOT)]:
        for s in SEEDS:
            rows = full_mod.load_timeseries(root / f"k{K}" / f"seed_{s}_timeseries.csv")
            sums = {m: 0.0 for m in env_metrics}
            counts = {m: 0 for m in env_metrics}
            for row in rows:
                if int(row["generation"]) < STEADY_STATE_MIN_GEN:
                    continue
                for m in env_metrics:
                    v = row.get(m, "")
                    if v == "":
                        continue
                    sums[m] += float(v)
                    counts[m] += 1
            for m in env_metrics:
                env_vals[label][m].append(sums[m] / counts[m] if counts[m] else np.nan)

    print("=" * 100)
    print("Environment-table metrics (gen>=2000, seed median), k=8")
    print("=" * 100)
    raw_p_primary = []
    comparisons_primary = []
    raw_p_secondary = []
    comparisons_secondary = []
    for m in env_metrics:
        cmp_local = compare_two("local_competition", env_vals["local_competition"][m], "existing_local", env_vals["existing_local"][m])
        cmp_shuffle = compare_two("local_competition", env_vals["local_competition"][m], "existing_shuffle", env_vals["existing_shuffle"][m])
        print(f"\n--- {m} ---")
        print(f"  local_competition median={cmp_local['median_a']:+.5f}  "
              f"existing_local median={cmp_local['median_b']:+.5f}  "
              f"existing_shuffle median={cmp_shuffle['median_b']:+.5f}")
        if m == "mean_k_out":
            raw_p_primary += [cmp_local["p"], cmp_shuffle["p"]]
            comparisons_primary += [(m, "vs existing_local", cmp_local), (m, "vs existing_shuffle", cmp_shuffle)]
        else:
            raw_p_secondary += [cmp_local["p"], cmp_shuffle["p"]]
            comparisons_secondary += [(m, "vs existing_local", cmp_local), (m, "vs existing_shuffle", cmp_shuffle)]

    # ---------------------------------------------------------------- context-analysis betas
    beta_names = ["beta_self_kself", "beta_self_kout", "beta_ctx_kself", "beta_ctx_kout"]
    beta_a_local_competition = {n: [] for n in beta_names}
    beta_b_local_competition = {n: [] for n in beta_names}
    for s in SEEDS:
        a, b = seed_median_context_betas_both_fitness(LOCAL_COMPETITION_ROOT / f"k{K}", s, STEADY_STATE_MIN_GEN, K)
        for n in beta_names:
            beta_a_local_competition[n].append(a[n])
            beta_b_local_competition[n].append(b[n])

    beta_existing = {"existing_local": {n: [] for n in beta_names}, "existing_shuffle": {n: [] for n in beta_names}}
    for label, root in [("existing_local", EXISTING_LOCAL_ROOT), ("existing_shuffle", EXISTING_SHUFFLE_ROOT)]:
        for s in SEEDS:
            betas = full_mod.seed_median_context_betas(root / f"k{K}", s, STEADY_STATE_MIN_GEN)
            for n in beta_names:
                beta_existing[label][n].append(betas[n])

    print("\n" + "=" * 100)
    print("Context-analysis betas (gen>=2000, seed median), k=8")
    print("=" * 100)
    for n in beta_names:
        cmp_local = compare_two("local_competition(a)", beta_a_local_competition[n], "existing_local", beta_existing["existing_local"][n])
        cmp_shuffle = compare_two("local_competition(a)", beta_a_local_competition[n], "existing_shuffle", beta_existing["existing_shuffle"][n])
        print(f"\n--- {n} ---")
        print(f"  local_competition (a, payoff-based) median={cmp_local['median_a']:+.5f}")
        print(f"  local_competition (b, expected-offspring, PRIMARY) median={np.nanmedian(beta_b_local_competition[n]):+.5f}  "
              f"(descriptive only -- not statistically compared against (a)-based values below)")
        print(f"  existing_local (a) median={cmp_local['median_b']:+.5f}")
        print(f"  existing_shuffle (a) median={cmp_shuffle['median_b']:+.5f}")
        raw_p_secondary += [cmp_local["p"], cmp_shuffle["p"]]
        comparisons_secondary += [(n, "vs existing_local", cmp_local), (n, "vs existing_shuffle", cmp_shuffle)]

    # ---------------------------------------------------------------- Holm correction + verdict
    print("\n" + "=" * 100)
    print("PRIMARY judgment (mean_k_out, Holm-corrected across its own 2 comparisons)")
    print("=" * 100)
    holm_p_primary = full_mod.holm_correction(np.array(raw_p_primary))
    for (m, vs, cmp), hp in zip(comparisons_primary, holm_p_primary):
        verdict = "差があると言える" if hp < 0.05 else "差があるとは言えない"
        print(f"{m} {vs}: U={cmp['U']:.1f} raw_p={cmp['p']:.4f} Holm_p={hp:.4f} r={cmp['r']:+.3f} -> {verdict}")

    print("\n" + "=" * 100)
    print("Secondary/reference comparisons (own Holm correction across all of them together)")
    print("=" * 100)
    holm_p_secondary = full_mod.holm_correction(np.array(raw_p_secondary))
    for (m, vs, cmp), hp in zip(comparisons_secondary, holm_p_secondary):
        verdict = "差があると言える" if hp < 0.05 else "差があるとは言えない"
        print(f"{m} {vs}: U={cmp['U']:.1f} raw_p={cmp['p']:.4f} Holm_p={hp:.4f} r={cmp['r']:+.3f} -> {verdict}")


if __name__ == "__main__":
    main()
