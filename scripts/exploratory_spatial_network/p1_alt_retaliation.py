"""P1(docs/SPATIAL_NETWORK_PREDICTIONS.md):条件B(シャッフル k=8)とC(局所配置
k=8)で、TFT相手の`alt_count`(交代の回数)・`retaliation`(報復率)を比較する。

`scripts/exploratory_hbes2026/k_alt.py`と同じ指標の定義(`per_series`)・
集計規約(頻度重みつき、最初の20回のみ)を使うが、型による分割はしない
(P1は「各条件の全個体」なので、型は無関係)。GRA・RANも同じ指標を計算するが、
判定の対象はTFTのみ(予測はTFT相手についてのもの。GRA・RANは探索的に報告する
だけ——docs/SPATIAL_NETWORK_PREDICTIONS.md「GRA・RAN相手の扱い」)。

差の検定は、B・Cを同じseed番号で対にした、seedに関するブートストラップ
(C−Bのseedごとの差を、復元抽出で何度も再標本化し、その標本平均の分布から
95%範囲を取る)。

出力(docs/exploratory_spatial_network/、集計値のみ・生データは含まない):
  - p1_alt_retaliation.csv: opponent,metric,b_mean,c_mean,diff_c_minus_b,ci_lo,ci_hi,n_seeds
  - p1_judgment.json: 指標ごとの当たり/外れとP1全体の判定(当たり/一部当たり/外れ)

Mac上で実行すること(B・Cの本走出力はMacにしかないため):
    venv/bin/python scripts/exploratory_spatial_network/p1_alt_retaliation.py \\
        --local-dir scripts/output/exploratory_spatial_network/local_k8 \\
        --shuffle-dir scripts/output/exploratory_spatial_network/shuffle_k8 \\
        --out-dir docs/exploratory_spatial_network
"""

import argparse
import csv
import gzip
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

OPP = {"Gradual": "GRA", "Random": "RAN", "TFT": "TFT"}
STATE = {"CC": "和", "CD": "惨", "DC": "搾", "DD": "底"}
ALT = {("惨", "搾"), ("搾", "惨")}
N_ROUNDS = 20
JUDGED_OPPONENTS = {"TFT"}  # P1's prediction is TFT-only; GRA/RAN are exploratory (reported, not judged)


def per_series(st: List[str]) -> Tuple[float, Optional[float]]:
    """(alt_count, retaliation) for one N_ROUNDS-length 3-move-state
    sequence -- same definitions as k_alt.py's per_series (alt3_any /
    alt_longest are not needed for P1, so omitted)."""
    alt_count = sum((st[t], st[t + 1]) in ALT for t in range(len(st) - 1))
    after = [st[t + 1] for t in range(len(st) - 1) if st[t] == "惨"]
    retaliation = sum(s in ("搾", "底") for s in after) / len(after) if after else None
    return float(alt_count), retaliation


def pooled_metrics_for_seed(census_path: Path, moves_path: Path) -> Dict[str, Dict[str, float]]:
    """{opponent_label: {"alt_count": v, "retaliation": v}} for one seed:
    frequency-weighted mean over ALL genotypes (no type split) -- each
    genotype's own value is first averaged over its probe repeats."""
    freq: Dict[int, int] = {}
    with gzip.open(census_path, "rt", newline="") as f:
        for row in csv.DictReader(f):
            freq[int(row["genotype_id"])] = int(row["frequency"])

    own: Dict[Tuple[str, int, int], Dict[int, str]] = defaultdict(dict)
    opp: Dict[Tuple[str, int, int], Dict[int, str]] = defaultdict(dict)
    with gzip.open(moves_path, "rt", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        ig, io, ir, iR, im, iom = (
            header.index(c) for c in ("genotype_id", "opponent", "repeat", "round", "own_move", "opp_move")
        )
        for row in reader:
            rnd = int(row[iR])
            if rnd > N_ROUNDS or row[io] not in OPP:
                continue
            key = (row[io], int(row[ig]), int(row[ir]))
            own[key][rnd] = row[im]
            opp[key][rnd] = row[iom]

    per_genotype: Dict[str, Dict[int, List[Tuple[float, Optional[float]]]]] = defaultdict(lambda: defaultdict(list))
    for (o, gid, _rep), own_by_round in own.items():
        if gid not in freq or len(own_by_round) < N_ROUNDS:
            continue
        opp_by_round = opp[(o, gid, _rep)]
        st = [STATE[own_by_round[i] + opp_by_round[i]] for i in range(1, N_ROUNDS + 1)]
        per_genotype[OPP[o]][gid].append(per_series(st))

    result: Dict[str, Dict[str, float]] = {}
    for label, by_gid in per_genotype.items():
        num = {"alt_count": 0.0, "retaliation": 0.0}
        den = {"alt_count": 0.0, "retaliation": 0.0}
        for gid, reps in by_gid.items():
            alt_vals = [r[0] for r in reps]
            ret_vals = [r[1] for r in reps if r[1] is not None]
            if alt_vals:
                num["alt_count"] += freq[gid] * (sum(alt_vals) / len(alt_vals))
                den["alt_count"] += freq[gid]
            if ret_vals:
                num["retaliation"] += freq[gid] * (sum(ret_vals) / len(ret_vals))
                den["retaliation"] += freq[gid]
        result[label] = {m: (num[m] / den[m] if den[m] else float("nan")) for m in ("alt_count", "retaliation")}
    return result


def census_path_for(condition_dir: Path, seed: int, age: int) -> Path:
    return condition_dir / f"seed_{seed}_probe_age_{age}_census.csv.gz"


def moves_path_for(condition_dir: Path, seed: int, age: int) -> Path:
    return condition_dir / f"seed_{seed}_probe_age_{age}_moves.csv.gz"


def load_condition(condition_dir: Path, seeds: List[int], age: int) -> Dict[int, Dict[str, Dict[str, float]]]:
    """{seed: {opponent_label: {metric: value}}} for every seed whose
    census/moves files exist under condition_dir."""
    out = {}
    for seed in seeds:
        cpath, mpath = census_path_for(condition_dir, seed, age), moves_path_for(condition_dir, seed, age)
        if cpath.exists() and mpath.exists():
            out[seed] = pooled_metrics_for_seed(cpath, mpath)
    return out


def bootstrap_ci(values: List[float], n_boot: int, rng: random.Random) -> Tuple[float, float]:
    boots = sorted(sum(rng.choice(values) for _ in values) / len(values) for _ in range(n_boot))
    return boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot) - 1]


def judge_metric(diff_mean: float, ci_lo: float, ci_hi: float) -> str:
    """当たり: C<B(diff<0)かつ95%範囲が0を含まない。外れ: 符号が逆。それ以外
    (符号は予測通りだが0を含む): "不明瞭"(当たり/外れのいずれでもない)。"""
    if ci_lo > 0 or ci_hi < 0:  # significant
        return "当たり" if diff_mean < 0 else "外れ"
    return "不明瞭" if diff_mean < 0 else "外れ"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--local-dir", default="scripts/output/exploratory_spatial_network/local_k8")
    ap.add_argument("--shuffle-dir", default="scripts/output/exploratory_spatial_network/shuffle_k8")
    ap.add_argument("--seeds", type=str, default="0-49")
    ap.add_argument("--age", type=int, default=5000)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--master-seed", type=str, default="spatial_network_p1_v1")
    ap.add_argument("--out-dir", default="docs/exploratory_spatial_network")
    a = ap.parse_args()

    seeds = []
    for part in a.seeds.split(","):
        if "-" in part:
            lo, hi = part.split("-")
            seeds.extend(range(int(lo), int(hi) + 1))
        else:
            seeds.append(int(part))

    c_data = load_condition(Path(a.local_dir), seeds, a.age)  # C = local placement
    b_data = load_condition(Path(a.shuffle_dir), seeds, a.age)  # B = shuffle
    common_seeds = sorted(set(c_data) & set(b_data))
    print(f"C(local): {len(c_data)}/{len(seeds)} seeds found; B(shuffle): {len(b_data)}/{len(seeds)} seeds found; "
          f"common: {len(common_seeds)}", flush=True)

    rng = random.Random(a.master_seed)
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    judgments = {}
    for opp_label in ("TFT", "GRA", "RAN"):
        for metric in ("alt_count", "retaliation"):
            b_vals, c_vals, diffs = [], [], []
            for s in common_seeds:
                bv = b_data[s].get(opp_label, {}).get(metric)
                cv = c_data[s].get(opp_label, {}).get(metric)
                if bv is None or cv is None or bv != bv or cv != cv:  # NaN guard
                    continue
                b_vals.append(bv)
                c_vals.append(cv)
                diffs.append(cv - bv)
            if not diffs:
                continue
            ci_lo, ci_hi = bootstrap_ci(diffs, a.n_boot, rng)
            diff_mean = sum(diffs) / len(diffs)
            rows.append({
                "opponent": opp_label, "metric": metric,
                "b_mean": sum(b_vals) / len(b_vals), "c_mean": sum(c_vals) / len(c_vals),
                "diff_c_minus_b": diff_mean, "ci_lo": ci_lo, "ci_hi": ci_hi, "n_seeds": len(diffs),
            })
            if opp_label in JUDGED_OPPONENTS:
                judgments[metric] = {
                    "diff_c_minus_b": diff_mean, "ci_lo": ci_lo, "ci_hi": ci_hi,
                    "hit": judge_metric(diff_mean, ci_lo, ci_hi) == "当たり",
                    "per_metric_judgment": judge_metric(diff_mean, ci_lo, ci_hi),
                }

    n_hits = sum(1 for v in judgments.values() if v["hit"])
    overall = "当たり" if n_hits == 2 else "一部当たり" if n_hits == 1 else "外れ"

    float_fields = ("b_mean", "c_mean", "diff_c_minus_b", "ci_lo", "ci_hi")
    with open(out_dir / "p1_alt_retaliation.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["opponent", "metric", "b_mean", "c_mean", "diff_c_minus_b", "ci_lo", "ci_hi", "n_seeds"])
        w.writeheader()
        for r in rows:
            w.writerow({**r, **{k: f"{r[k]:.4f}" for k in float_fields}})

    with open(out_dir / "p1_judgment.json", "w", encoding="utf-8") as f:
        json.dump({"per_metric": judgments, "overall": overall, "n_hits": n_hits}, f, ensure_ascii=False, indent=2)

    print(f"P1 overall judgment: {overall} ({n_hits}/2 metrics hit)", flush=True)
    print("wrote", out_dir / "p1_alt_retaliation.csv", out_dir / "p1_judgment.json", flush=True)


if __name__ == "__main__":
    main()
