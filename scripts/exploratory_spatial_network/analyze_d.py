"""P4(docs/SPATIAL_NETWORK_PREDICTIONS.md):条件D(M2・M2-low)の
alt_count・retaliation(TFT/GRA/RAN)とj*(全体[Mix相当]・K-安定型、型の
分け方(a)(b))を、B・Cの既存の点推定値(docs/exploratory_spatial_network/
p1_alt_retaliation.csv・p2_j_star_bc*.csv)と比較できる形で出す。あわせて
(b)条件Aのしきい値での4型構成比と、K_self・K_outの平均も出す。

P4自体の判定基準は「M2・M2-lowそれぞれの点推定値が、B・Cのどちらの点推定値
に近いか(絶対差)」であり、M2とM2-lowを統計的に比較するものではない。
このスクリプトはM2・M2-low**それぞれ単独の**点推定値と、参考情報として
各条件単独のseedブートストラップCI(その条件内での標本変動の目安——
B・Cとの有意差検定ではない)を出力する。P4の判定そのものは、この出力を
読んだうえでdocs/SPATIAL_NETWORK_RESULTS.mdに記録する。

j*は`scripts/exploratory_spatial_network/p2_p3_network_jstar.py`と全く同じ
手順(系統間抽出・widest_path_or_zero・seedブートストラップ)を、B・Cとの
差ではなく各条件単独の値として計算する。`--draws-per-bootstrap`で、主判定
(1、既定)と感度分析(20)の両方を別々に実行する(p2・p3と同じ区別)。

出力(docs/exploratory_spatial_network/、集計値のみ・生データは含まない):
  - p4_alt_retaliation_d{suffix}.csv
  - p4_j_star_d{suffix}.csv
  - p4_type_composition_and_k_means.csv((b)構成比+K_self/K_out平均。
    draws-per-bootstrapに依存しないので、サフィックスなしで1回だけ書く)

Mac上で実行すること(M2・M2-lowの本走出力はMacにしかないため):
    # 主判定
    venv/bin/python scripts/exploratory_spatial_network/analyze_d.py \\
        --workers 5 --out-dir docs/exploratory_spatial_network --out-suffix _v2
    # 感度分析(事前登録からの逸脱)
    venv/bin/python scripts/exploratory_spatial_network/analyze_d.py \\
        --workers 5 --out-dir docs/exploratory_spatial_network \\
        --out-suffix _sensitivity20 --draws-per-bootstrap 20 --skip-type-composition
"""

import argparse
import csv
import importlib.util
import json
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts" / "exploratory_spatial_network"
sys.path.insert(0, str(REPO_ROOT))

_p1_spec = importlib.util.spec_from_file_location("p1_alt_retaliation", SCRIPTS_DIR / "p1_alt_retaliation.py")
p1_mod = importlib.util.module_from_spec(_p1_spec)
sys.modules["p1_alt_retaliation"] = p1_mod
_p1_spec.loader.exec_module(p1_mod)

_p2p3_spec = importlib.util.spec_from_file_location("p2_p3_network_jstar", SCRIPTS_DIR / "p2_p3_network_jstar.py")
p2p3_mod = importlib.util.module_from_spec(_p2p3_spec)
sys.modules["p2_p3_network_jstar"] = p2p3_mod
_p2p3_spec.loader.exec_module(p2p3_mod)


def parse_seeds(spec: str) -> List[int]:
    out: List[int] = []
    for part in spec.split(","):
        if "-" in part:
            lo, hi = part.split("-")
            out.extend(range(int(lo), int(hi) + 1))
        else:
            out.append(int(part))
    return out


def pooled_mean_k(census_by_seed: Dict[int, list]) -> Tuple[float, float]:
    """Frequency-weighted mean k_out/k_self, pooled over every seed of
    one condition at its single probed age (companion to p2_p3's own
    pooled_median_threshold, which computes the median instead)."""
    num_ko = num_ks = den = 0.0
    for rows in census_by_seed.values():
        for _gid, freq, _md, _t, _p, k_out, k_self in rows:
            num_ko += freq * k_out
            num_ks += freq * k_self
            den += freq
    return (num_ko / den, num_ks / den) if den else (float("nan"), float("nan"))


def bootstrap_single_condition_j_star(pools, series_by_seed_opponent, opponent: str, vocab,
                                       target: int, seeds: List[int], n_bootstrap: int,
                                       draws_per_bootstrap: int, master_seed: str) -> List[float]:
    """Like p2_p3_network_jstar's compute_one_combo, but for ONE condition
    alone (no diff against a second condition) -- the seed-bootstrap
    distribution of this condition's own j*, for reporting a CI alongside
    its point estimate."""
    values = []
    for i in range(n_bootstrap):
        rng_i = random.Random(f"{master_seed}_boot_{i}")
        resampled = [rng_i.choice(seeds) for _ in seeds]
        r = p2p3_mod.one_bootstrap_draw_j_star(pools, series_by_seed_opponent, opponent, vocab,
                                                target, resampled, rng_i, draws_per_bootstrap)
        if r is not None:
            values.append(r)
    return values


def compute_one_j_star_combo(args):
    (label, grouping, method, opponent, target, pools, series, seeds,
     n_draws, n_bootstrap, draws_per_bootstrap, master_seed) = args
    vocab = p2p3_mod.load_vocab(p2p3_mod.VOCAB_NAME[opponent])
    rng = random.Random(f"{master_seed}_{label}_{grouping}_{method}_{opponent}_point")
    j_star = p2p3_mod.point_estimate_j_star(pools, series, opponent, vocab, target, n_draws, rng)
    values = bootstrap_single_condition_j_star(
        pools, series, opponent, vocab, target, seeds, n_bootstrap, draws_per_bootstrap,
        f"{master_seed}_{label}_{grouping}_{method}_{opponent}",
    )
    undefined_rate = 1 - (len(values) / n_bootstrap if n_bootstrap else 0)
    ci = p2p3_mod.bootstrap_percentile_ci(values) if values else (None, None)
    return label, grouping, method, opponent, j_star, ci[0], ci[1], len(values), undefined_rate


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scent-dir", default="scripts/output/exploratory_spatial_network/scent_n1000")
    ap.add_argument("--scent-low-dir", default="scripts/output/exploratory_spatial_network/scent_low_n1000")
    ap.add_argument("--thresholds-json-a", default="scripts/output/coupling_markov_production/analysis/type_thresholds.json")
    ap.add_argument("--seeds", type=str, default="0-29")
    ap.add_argument("--age", type=int, default=5000)
    ap.add_argument("--n-draws", type=int, default=100)
    ap.add_argument("--n-bootstrap-seed", type=int, default=2000)
    ap.add_argument("--draws-per-bootstrap", type=int, default=1,
                     help="1 (default, matches P2/P3's pre-registered _v2 procedure); "
                          ">1 is the sensitivity-analysis variant (e.g. 20)")
    ap.add_argument("--out-suffix", type=str, default="_v2")
    ap.add_argument("--skip-type-composition", action="store_true",
                     help="skip the (b) composition + K-mean output (identical across draws-per-bootstrap, "
                          "so only needs to be written once)")
    ap.add_argument("--master-seed", type=str, default="spatial_network_p4_v1")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out-dir", default="docs/exploratory_spatial_network")
    a = ap.parse_args()

    seeds = parse_seeds(a.seeds)
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    conditions = {"M2": Path(a.scent_dir), "M2-low": Path(a.scent_low_dir)}

    # ------------------------------------------------------------- P1-style: alt_count / retaliation
    print("loading alt_count/retaliation data...", flush=True)
    rng = random.Random(a.master_seed)
    alt_rows = []
    for label, data_dir in conditions.items():
        by_seed = p1_mod.load_condition(data_dir, seeds, a.age)
        print(f"{label}: {len(by_seed)}/{len(seeds)} seeds found", flush=True)
        for opp_label in ("TFT", "GRA", "RAN"):
            for metric in ("alt_count", "retaliation"):
                vals = [by_seed[s][opp_label][metric] for s in by_seed
                        if opp_label in by_seed[s] and by_seed[s][opp_label][metric] == by_seed[s][opp_label][metric]]
                if not vals:
                    continue
                ci_lo, ci_hi = p1_mod.bootstrap_ci(vals, a.n_bootstrap_seed, rng)
                alt_rows.append({
                    "condition": label, "opponent": opp_label, "metric": metric,
                    "mean": f"{sum(vals)/len(vals):.4f}", "ci_lo": f"{ci_lo:.4f}", "ci_hi": f"{ci_hi:.4f}",
                    "n_seeds": len(vals),
                })
    with open(out_dir / f"p4_alt_retaliation_d{a.out_suffix}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["condition", "opponent", "metric", "mean", "ci_lo", "ci_hi", "n_seeds"])
        w.writeheader()
        w.writerows(alt_rows)
    print("wrote", out_dir / f"p4_alt_retaliation_d{a.out_suffix}.csv", flush=True)

    # ------------------------------------------------------------- j* (全体/K-安定 x (a)/(b))
    print("loading census/series for j*...", flush=True)
    census_by_cond, series_by_cond = {}, {}
    for label, data_dir in conditions.items():
        census_by_cond[label], series_by_cond[label] = p2p3_mod.load_condition(data_dir, seeds, a.age)

    with open(a.thresholds_json_a) as f:
        th_a = json.load(f)
    tko_abs, tks_abs = th_a["threshold_kout"], th_a["threshold_kself"]

    pools = {}
    comp_rows = []
    for label in conditions:
        tko_rel, tks_rel = p2p3_mod.pooled_median_threshold(census_by_cond[label])
        thresholds = {"a": (tko_rel, tks_rel), "b": (tko_abs, tks_abs)}
        for method, (tko, tks) in thresholds.items():
            gid_to_type = p2p3_mod.classify_census(census_by_cond[label], tko, tks)
            for grouping in p2p3_mod.GROUPING_TYPES:
                pools[(label, method, grouping)] = p2p3_mod.build_type_pools(census_by_cond[label], gid_to_type, grouping)
            if method == "b" and not a.skip_type_composition:
                comp = p2p3_mod.composition(census_by_cond[label], gid_to_type)
                for t, frac in comp.items():
                    comp_rows.append({"condition": label, "type": t, "fraction": f"{frac:.4f}"})

    if not a.skip_type_composition:
        mean_rows = []
        for label in conditions:
            mko, mks = pooled_mean_k(census_by_cond[label])
            mean_rows.append({"condition": label, "mean_k_out": f"{mko:.4f}", "mean_k_self": f"{mks:.4f}"})
        with open(out_dir / "p4_type_composition_and_k_means.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["condition", "type", "fraction"])
            w.writeheader()
            w.writerows(comp_rows)
            w.writerow({})
            w2 = csv.DictWriter(f, fieldnames=["condition", "mean_k_out", "mean_k_self"])
            w2.writeheader()
            w2.writerows(mean_rows)
        print("wrote", out_dir / "p4_type_composition_and_k_means.csv", flush=True)

    print(f"=== j*: --draws-per-bootstrap={a.draws_per_bootstrap} ===", flush=True)
    jobs = []
    for label in conditions:
        for method in ("a", "b"):
            for grouping, target in p2p3_mod.TARGET.items():
                for opp in ("TFT", "Gradual", "Random"):
                    jobs.append((
                        label, grouping, method, opp, target, pools[(label, method, grouping)],
                        series_by_cond[label], seeds, a.n_draws, a.n_bootstrap_seed,
                        a.draws_per_bootstrap, a.master_seed,
                    ))
    results = []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(compute_one_j_star_combo, j) for j in jobs]
        for n_done, fut in enumerate(as_completed(futs), start=1):
            results.append(fut.result())
            print(f"j*: {n_done}/{len(jobs)} combos done, {time.time()-t0:.0f}s", flush=True)

    j_rows = []
    for label, grouping, method, opp, j_star, ci_lo, ci_hi, n_boot, undefined_rate in results:
        opp_label = "RAN" if opp == "Random" else "GRA" if opp == "Gradual" else opp
        j_rows.append({
            "condition": label, "grouping": grouping, "method": method, "opponent": opp_label,
            "j_star": (round(j_star, 4) if j_star is not None else None),
            "ci_lo": (round(ci_lo, 4) if ci_lo is not None else None),
            "ci_hi": (round(ci_hi, 4) if ci_hi is not None else None),
            "n_boot": n_boot, "undefined_rate": round(undefined_rate, 4),
        })
    j_rows.sort(key=lambda r: (r["condition"], r["grouping"], r["method"], r["opponent"]))
    with open(out_dir / f"p4_j_star_d{a.out_suffix}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["condition", "grouping", "method", "opponent", "j_star", "ci_lo", "ci_hi", "n_boot", "undefined_rate"])
        w.writeheader()
        w.writerows(j_rows)
    print("wrote", out_dir / f"p4_j_star_d{a.out_suffix}.csv", flush=True)

    print(f"all done, total elapsed={time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
