"""P2・P3(docs/SPATIAL_NETWORK_PREDICTIONS.md):「全体」(Mix相当の合成群、
目標人数46)・K-安定型(目標人数56)それぞれで、TFT相手(GRA・RANは探索的)の
底底底→和和和のwidest path(j*)を計算し、
  - P2: 条件C(局所配置)−条件B(シャッフル)の差
  - P3: 条件B(シャッフル)−条件A(総当たり)の差
をseedブートストラップの95%範囲で見る。

網の作り方は`scripts/exploratory_hbes2026/k_depth_viewer_all.py`と同じ
系統間抽出(人と同じ人数、一系統一個体、頻度重みつき、--n-draws回の抽出を
平均してエッジ重みにする)。既存の`evopersonality_abm.k_model_cross_lineage`
(`scripts/run_k_model_confirmatory_analysis.py`が使っているのと同じ関数)・
`evopersonality_abm.markov_recovery`をそのまま再利用する。

型の分け方は2通り(docs/SPATIAL_NETWORK_PREDICTIONS.md):
  (a) 相対:各条件自身の全seedをプールした中央値分割
  (b) 絶対:条件Aの`type_thresholds.json`をB・C・Dにそのまま適用
(b)での各条件の4型構成比もあわせて出力する。

ブートストラップCIの作り方(`scripts/run_k_model_confirmatory_analysis.py`の
seed-bootstrap diffと同じ流儀):各反復で、条件ごとにseedを復元抽出し、その
中から型を持つseedだけを使って一系統一個体を**1回**抽出・網を作りj*を計算
する(表示用の点推定だけは--n-draws回averagingする。反復の中で毎回averaging
すると計算量が「反復数×n-draws」倍になり、既存の確証的分析スクリプトの
流儀とも異なるため、1反復=1抽出とした)。P2(C−B)はB・Cを同じseed番号で
対にして**共通の**ブートストラップ再標本を使う(B・Cは同じseed番号で対応づけ
られる規約——docs/PREREGISTRATION_local_placement.md)。P3(B−A)はAとBが
無関係な別実験(seed番号の対応がない)なので、各反復でA・Bそれぞれ独立に
再標本する。

出力(docs/exploratory_spatial_network/、集計値のみ・生データは含まない):
  - p2_j_star_bc.csv / p3_j_star_b_vs_a.csv
  - p2_judgment.json / p3_judgment.json
  - type_composition_absolute.csv((b)での各条件の4型構成比)

Mac上で実行すること(生の census/moves はMacにしかないため):
    venv/bin/python scripts/exploratory_spatial_network/p2_p3_network_jstar.py \\
        --local-dir scripts/output/exploratory_spatial_network/local_k8 \\
        --shuffle-dir scripts/output/exploratory_spatial_network/shuffle_k8 \\
        --production-dir scripts/output/coupling_markov_production \\
        --thresholds-json-a scripts/output/coupling_markov_production/analysis/type_thresholds.json \\
        --out-dir docs/exploratory_spatial_network --workers 5
"""

import argparse
import csv
import gzip
import importlib.util
import json
import random
import statistics
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
sys.path.insert(0, str(REPO_ROOT))

from evopersonality_abm.k_model_cross_lineage import (  # noqa: E402
    SeedPool,
    draw_cross_lineage_identities,
    draw_cross_lineage_identities_from_resampled_seeds,
    effective_group_size,
    load_series_first_rounds,
    lookup_series,
    merge_type_membership,
    seeds_with_type,
    type_membership_from_labels,
)
from evopersonality_abm.markov_recovery import build_edges, load_vocab, self_loop_edges, widest_path_threshold  # noqa: E402

_viewer_spec = importlib.util.spec_from_file_location("export_k_model_markov_viewer", SCRIPTS_DIR / "export_k_model_markov_viewer.py")
viewer_mod = importlib.util.module_from_spec(_viewer_spec)
sys.modules["export_k_model_markov_viewer"] = viewer_mod
_viewer_spec.loader.exec_module(viewer_mod)
load_census_with_k = viewer_mod.load_census_with_k
classify_type = viewer_mod.classify_type

TARGET = {"K_Secure": 56, "全体": 46}
GROUPING_TYPES = {"K_Secure": ["K_Secure"], "全体": ["K_Dismissing", "K_Preoccupied"]}
VOCAB_NAME = {"TFT": "TFT", "Gradual": "GRA", "Random": "RAN"}
JUDGED_OPPONENTS = {"TFT"}
MIN_GROUP = 15


def census_path_for(d: Path, seed: int, age: int) -> Path:
    return d / f"seed_{seed}_probe_age_{age}_census.csv.gz"


def moves_path_for(d: Path, seed: int, age: int) -> Path:
    return d / f"seed_{seed}_probe_age_{age}_moves.csv.gz"


def load_condition(data_dir: Path, seeds: List[int], age: int):
    """({seed: census_rows}, {seed: series_by_opponent}) for every seed
    whose census/moves files exist."""
    census_by_seed, series_by_seed = {}, {}
    for s in seeds:
        c, m = census_path_for(data_dir, s, age), moves_path_for(data_dir, s, age)
        if c.exists() and m.exists():
            census_by_seed[s] = load_census_with_k(c)
            series_by_seed[s] = load_series_first_rounds(m)
    return census_by_seed, series_by_seed


def pooled_median_threshold(census_by_seed: Dict[int, list]) -> Tuple[float, float]:
    """Method (a): frequency-weighted pooled median k_out/k_self across
    every seed of ONE condition at its single probed age -- same
    procedure as scripts/compute_k_model_type_thresholds.py, just pooling
    this condition's own seeds instead of (seed, age) pairs."""
    k_outs, k_selfs = [], []
    for rows in census_by_seed.values():
        for gid, freq, _md, _t, _p, k_out, k_self in rows:
            k_outs.extend([k_out] * freq)
            k_selfs.extend([k_self] * freq)
    return statistics.median(k_outs), statistics.median(k_selfs)


def classify_census(census_by_seed: Dict[int, list], tko: float, tks: float) -> Dict[int, Dict[int, str]]:
    """{seed: {gid: type}}"""
    return {
        s: {gid: classify_type(k_out, k_self, tko, tks) for gid, _f, _md, _t, _p, k_out, k_self in rows}
        for s, rows in census_by_seed.items()
    }


def build_type_pools(census_by_seed: Dict[int, list], gid_to_type_by_seed: Dict[int, Dict[int, str]], grouping: str) -> Dict[int, SeedPool]:
    """{seed: SeedPool} for the types belonging to `grouping` ("K_Secure"
    or "全体"=Mix-equivalent: K_Dismissing + K_Preoccupied), merged within
    each seed via merge_type_membership."""
    types = GROUPING_TYPES[grouping]
    pools: Dict[int, SeedPool] = {}
    for s, rows in census_by_seed.items():
        gid_to_type = gid_to_type_by_seed[s]
        merged: Optional[SeedPool] = None
        for t in types:
            pool = type_membership_from_labels(rows, gid_to_type, t)
            merged = pool if merged is None else merge_type_membership(merged, pool)
        pools[s] = merged if merged is not None else ({}, {})
    return pools


def composition(census_by_seed: Dict[int, list], gid_to_type_by_seed: Dict[int, Dict[int, str]]) -> Dict[str, float]:
    """Frequency-weighted fraction of each of the 4 types, pooled over all seeds."""
    counts = defaultdict(int)
    total = 0
    for s, rows in census_by_seed.items():
        gid_to_type = gid_to_type_by_seed[s]
        for gid, freq, _md, _t, _p, _ko, _ks in rows:
            counts[gid_to_type[gid]] += freq
            total += freq
    return {t: counts[t] / total for t in ("K_Secure", "K_Dismissing", "K_Preoccupied", "K_Fearful")} if total else {}


def build_edges_for_series(series_list: List[str], vocab) -> Dict[Tuple[str, str], float]:
    edges = dict(build_edges(series_list, vocab))
    edges.update({(n, n): w for n, w in self_loop_edges(series_list, vocab).items()})
    return edges


def widest_path_or_zero(edges: Dict[Tuple[str, str], float], start: str = "底底底", goal: str = "和和和") -> Optional[float]:
    """Like markov_recovery.widest_path_threshold, but distinguishes two
    reasons a widest path can fail to exist, which that function conflates
    into a single None:
      - start/goal BOTH present as nodes, but no threshold ever connects
        them (even using every edge, i.e. the lowest threshold) -- a
        genuine "never recovers" network. Returns 0.0 (the natural floor:
        j* is a Jaccard threshold in [0, 1], so "unreachable at any
        strength" is below every attainable value).
      - start or goal is ABSENT from this draw's small virtual-group
        sample entirely (nobody in it ever visited that 3-move state) --
        not evidence the type-grouping can't recover, just that this
        particular draw didn't happen to sample it. Returns None
        (genuinely undefined; callers should drop it, not treat it as 0 --
        see docs/exploratory_spatial_network/P2_P3_N_BOOT_NOTE.md)."""
    nodes = {x for e in edges for x in e}
    if start not in nodes or goal not in nodes:
        return None
    t = widest_path_threshold(edges, start=start, goal=goal)
    return t if t is not None else 0.0


def average_edges(identities_draws: List[List[Tuple[int, int]]], series_by_seed_opponent, opponent: str, vocab, rng: random.Random) -> Dict[Tuple[str, str], float]:
    sums: Dict[Tuple[str, str], float] = defaultdict(float)
    n = len(identities_draws)
    for identities in identities_draws:
        series = lookup_series(identities, series_by_seed_opponent, opponent, rng)
        for k, v in build_edges_for_series(series, vocab).items():
            sums[k] += v
    return {k: v / n for k, v in sums.items()}


def point_estimate_j_star(pools: Dict[int, SeedPool], series_by_seed_opponent, opponent: str, vocab,
                           target: int, n_draws: int, rng: random.Random) -> Optional[float]:
    n_avail = len(seeds_with_type(pools))
    gs = effective_group_size(target, n_avail)
    if gs < MIN_GROUP:
        return None
    draws = [draw_cross_lineage_identities(pools, gs, rng) for _ in range(n_draws)]
    edges = average_edges(draws, series_by_seed_opponent, opponent, vocab, rng)
    return widest_path_or_zero(edges)


def one_bootstrap_draw_j_star(pools: Dict[int, SeedPool], series_by_seed_opponent, opponent: str, vocab,
                               target: int, resampled_seeds: List[int], rng: random.Random,
                               draws_per_bootstrap: int = 1) -> Optional[float]:
    """draws_per_bootstrap=1 (pre-registered): one cross-lineage draw per
    bootstrap iteration. draws_per_bootstrap>1 (sensitivity analysis,
    deviation from pre-registration -- see docs/exploratory_spatial_network/
    P2_P3_N_BOOT_NOTE.md): averages that many draws' edges within this one
    bootstrap iteration, same as the point estimate's own averaging, to
    separate within-iteration draw noise from seed-to-seed variation."""
    resampled_with_type = [s for s in resampled_seeds if pools.get(s, ({}, {}))[0]]
    gs = effective_group_size(target, len(resampled_with_type))
    if gs < MIN_GROUP:
        return None
    if draws_per_bootstrap <= 1:
        identities = draw_cross_lineage_identities_from_resampled_seeds(pools, resampled_with_type, gs, rng)
        edges = build_edges_for_series(lookup_series(identities, series_by_seed_opponent, opponent, rng), vocab)
    else:
        draws = [draw_cross_lineage_identities_from_resampled_seeds(pools, resampled_with_type, gs, rng)
                 for _ in range(draws_per_bootstrap)]
        edges = average_edges(draws, series_by_seed_opponent, opponent, vocab, rng)
    return widest_path_or_zero(edges)


def bootstrap_percentile_ci(values: List[float], lo_q=0.025, hi_q=0.975) -> Tuple[float, float]:
    s = sorted(values)
    n = len(s)
    return s[int(lo_q * n)], s[min(int(hi_q * n), n - 1)]


def compute_one_combo(args):
    """One (grouping, method_label, opponent) combo: point estimates for
    both conditions of the pair, plus the seed-bootstrap difference
    distribution. `paired`: True shares one resampled seed list across
    both conditions per iteration (P2, same seed numbers); False
    resamples each condition independently (P3, unrelated seed ranges)."""
    (grouping, method_label, opponent, target,
     pools_1, series_1, seeds_1,
     pools_2, series_2, seeds_2,
     n_draws, n_bootstrap, master_seed, paired, draws_per_bootstrap) = args
    vocab = load_vocab(VOCAB_NAME[opponent])
    rng = random.Random(f"{master_seed}_{grouping}_{method_label}_{opponent}_point")
    j1 = point_estimate_j_star(pools_1, series_1, opponent, vocab, target, n_draws, rng)
    j2 = point_estimate_j_star(pools_2, series_2, opponent, vocab, target, n_draws, rng)

    diffs = []
    for i in range(n_bootstrap):
        rng_i = random.Random(f"{master_seed}_{grouping}_{method_label}_{opponent}_boot_{i}")
        if paired:
            resampled = [rng_i.choice(seeds_1) for _ in seeds_1]  # seeds_1 == seeds_2 (same numbers)
            r1 = one_bootstrap_draw_j_star(pools_1, series_1, opponent, vocab, target, resampled, rng_i, draws_per_bootstrap)
            r2 = one_bootstrap_draw_j_star(pools_2, series_2, opponent, vocab, target, resampled, rng_i, draws_per_bootstrap)
        else:
            resampled_1 = [rng_i.choice(seeds_1) for _ in seeds_1]
            resampled_2 = [rng_i.choice(seeds_2) for _ in seeds_2]
            r1 = one_bootstrap_draw_j_star(pools_1, series_1, opponent, vocab, target, resampled_1, rng_i, draws_per_bootstrap)
            r2 = one_bootstrap_draw_j_star(pools_2, series_2, opponent, vocab, target, resampled_2, rng_i, draws_per_bootstrap)
        if r1 is not None and r2 is not None:
            diffs.append(r2 - r1)

    undefined_rate = 1 - (len(diffs) / n_bootstrap if n_bootstrap else 0)
    return grouping, method_label, opponent, j1, j2, diffs, undefined_rate


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--local-dir", default="scripts/output/exploratory_spatial_network/local_k8")
    ap.add_argument("--shuffle-dir", default="scripts/output/exploratory_spatial_network/shuffle_k8")
    ap.add_argument("--production-dir", default="scripts/output/coupling_markov_production")
    ap.add_argument("--thresholds-json-a", default="scripts/output/coupling_markov_production/analysis/type_thresholds.json")
    ap.add_argument("--bc-seeds", type=str, default="0-49")
    ap.add_argument("--a-seed-offset", type=int, default=200)
    ap.add_argument("--a-seeds", type=int, default=70)
    ap.add_argument("--age", type=int, default=5000)
    ap.add_argument("--n-draws", type=int, default=100)
    ap.add_argument("--n-bootstrap-seed", type=int, default=2000)
    ap.add_argument("--draws-per-bootstrap", type=int, default=1,
                     help="1 (default, pre-registered): one cross-lineage draw per bootstrap iteration. "
                          ">1 is a sensitivity analysis (deviation from pre-registration) that averages "
                          "that many draws' edges within each bootstrap iteration -- use with --out-suffix "
                          "so it doesn't overwrite the main results.")
    ap.add_argument("--out-suffix", type=str, default="",
                     help='appended to output filenames, e.g. "_sensitivity20" for the draws-per-bootstrap>1 run')
    ap.add_argument("--master-seed", type=str, default="spatial_network_p2_p3_v1")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out-dir", default="docs/exploratory_spatial_network")
    a = ap.parse_args()

    def parse_seeds(spec):
        out = []
        for part in spec.split(","):
            if "-" in part:
                lo, hi = part.split("-")
                out.extend(range(int(lo), int(hi) + 1))
            else:
                out.append(int(part))
        return out

    bc_seeds = parse_seeds(a.bc_seeds)
    a_seeds = [a.a_seed_offset + i for i in range(a.a_seeds)]

    t0 = time.time()
    print("loading C (local placement)...", flush=True)
    c_census, c_series = load_condition(Path(a.local_dir), bc_seeds, a.age)
    print("loading B (shuffle)...", flush=True)
    b_census, b_series = load_condition(Path(a.shuffle_dir), bc_seeds, a.age)
    print("loading A (round-robin production)...", flush=True)
    prod_a_census, prod_a_series = load_condition(Path(a.production_dir), a_seeds, a.age)
    print(f"loaded: C={len(c_census)} B={len(b_census)} A={len(prod_a_census)} seeds, {time.time()-t0:.0f}s", flush=True)

    with open(a.thresholds_json_a) as f:
        th_a = json.load(f)
    tko_abs, tks_abs = th_a["threshold_kout"], th_a["threshold_kself"]

    tko_c_rel, tks_c_rel = pooled_median_threshold(c_census)
    tko_b_rel, tks_b_rel = pooled_median_threshold(b_census)
    tko_a_rel, tks_a_rel = pooled_median_threshold(prod_a_census)

    thresholds = {
        ("C", "a"): (tko_c_rel, tks_c_rel), ("C", "b"): (tko_abs, tks_abs),
        ("B", "a"): (tko_b_rel, tks_b_rel), ("B", "b"): (tko_abs, tks_abs),
        ("A", "a"): (tko_a_rel, tks_a_rel), ("A", "b"): (tko_abs, tks_abs),
    }
    gid_to_type = {}
    for cond, census in (("C", c_census), ("B", b_census), ("A", prod_a_census)):
        for method in ("a", "b"):
            tko, tks = thresholds[(cond, method)]
            gid_to_type[(cond, method)] = classify_census(census, tko, tks)

    pools = {}
    for cond, census in (("C", c_census), ("B", b_census), ("A", prod_a_census)):
        for method in ("a", "b"):
            for grouping in GROUPING_TYPES:
                pools[(cond, method, grouping)] = build_type_pools(census, gid_to_type[(cond, method)], grouping)

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------- type composition (method b)
    comp_rows = []
    for cond, census in (("C", c_census), ("B", b_census)):
        comp = composition(census, gid_to_type[(cond, "b")])
        for t, frac in comp.items():
            comp_rows.append({"condition": cond, "type": t, "fraction": f"{frac:.4f}"})
    with open(out_dir / "type_composition_absolute.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["condition", "type", "fraction"])
        w.writeheader()
        w.writerows(comp_rows)

    def run_pair(condition_1, condition_2, seeds_1, seeds_2, paired, out_csv_name, out_json_name, diff_label):
        jobs = []
        for method in ("a", "b"):
            for grouping, target in TARGET.items():
                for opp in ("TFT", "Gradual", "Random"):
                    jobs.append((
                        grouping, method, opp, target,
                        pools[(condition_1, method, grouping)], (c_series if condition_1 == "C" else b_series if condition_1 == "B" else prod_a_series), seeds_1,
                        pools[(condition_2, method, grouping)], (c_series if condition_2 == "C" else b_series if condition_2 == "B" else prod_a_series), seeds_2,
                        a.n_draws, a.n_bootstrap_seed, a.master_seed, paired, a.draws_per_bootstrap,
                    ))
        results = []
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            futs = [ex.submit(compute_one_combo, j) for j in jobs]
            for n_done, fut in enumerate(as_completed(futs), start=1):
                results.append(fut.result())
                print(f"{out_csv_name}: {n_done}/{len(jobs)} combos done, {time.time()-t0:.0f}s", flush=True)

        rows, judgments = [], {}
        for grouping, method, opp, j1, j2, diffs, undefined_rate in results:
            opp_label = "RAN" if opp == "Random" else "GRA" if opp == "Gradual" else opp
            if j1 is None or j2 is None or not diffs:
                rows.append({"grouping": grouping, "method": method, "opponent": opp_label,
                             f"{condition_1}_j_star": j1, f"{condition_2}_j_star": j2,
                             diff_label: None, "ci_lo": None, "ci_hi": None, "n_boot": len(diffs),
                             "undefined_rate": round(undefined_rate, 4)})
                continue
            diff_mean = j2 - j1
            ci_lo, ci_hi = bootstrap_percentile_ci(diffs)
            rows.append({
                "grouping": grouping, "method": method, "opponent": opp_label,
                f"{condition_1}_j_star": round(j1, 4), f"{condition_2}_j_star": round(j2, 4),
                diff_label: round(diff_mean, 4), "ci_lo": round(ci_lo, 4), "ci_hi": round(ci_hi, 4),
                "n_boot": len(diffs), "undefined_rate": round(undefined_rate, 4),
            })
            if opp_label in JUDGED_OPPONENTS:
                judgments[(grouping, method)] = {
                    "diff": diff_mean, "ci_lo": ci_lo, "ci_hi": ci_hi,
                }

        fieldnames = ["grouping", "method", "opponent", f"{condition_1}_j_star", f"{condition_2}_j_star", diff_label, "ci_lo", "ci_hi", "n_boot", "undefined_rate"]
        with open(out_dir / out_csv_name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(rows)
        with open(out_dir / out_json_name, "w", encoding="utf-8") as f:
            json.dump({f"{g}|{m}": v for (g, m), v in judgments.items()}, f, ensure_ascii=False, indent=2)
        print("wrote", out_dir / out_csv_name, out_dir / out_json_name, flush=True)
        return judgments

    suffix = a.out_suffix
    if a.draws_per_bootstrap > 1:
        print(f"*** SENSITIVITY ANALYSIS (deviation from pre-registration): "
              f"draws_per_bootstrap={a.draws_per_bootstrap} ***", flush=True)

    print("=== P2: C (local) vs B (shuffle) ===", flush=True)
    run_pair("B", "C", bc_seeds, bc_seeds, True, f"p2_j_star_bc{suffix}.csv", f"p2_judgment{suffix}.json", "diff_c_minus_b")

    print("=== P3: B (shuffle) vs A (round-robin) ===", flush=True)
    run_pair("A", "B", a_seeds, bc_seeds, False, f"p3_j_star_b_vs_a{suffix}.csv", f"p3_judgment{suffix}.json", "diff_b_minus_a")

    print(f"all done, total elapsed={time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
