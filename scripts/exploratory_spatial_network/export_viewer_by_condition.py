"""条件ごとの網(ビューア用データ):`scripts/exploratory_hbes2026/
k_depth_viewer_all.py`と同じ手順(人と同じ人数の群を、系統間抽出[一系統
一個体]・頻度重みつきリザーバ抽出で選び、Jaccardの網を--n-draws回の抽出
平均で作る)だが、**記憶の深さでは分けず(全深度をまとめる)、代わりに
「条件」(A/B/C/D-scent/D-scent-low)を軸にする**。型の分け方は**(b)条件A
のしきい値のみ**(空間条件どうしを同じ物差しで比べるため、相対(a)は使わ
ない)。相手(8種)・群の大きさ(TARGET)・n_draws=100はk_depth_viewer_all.py
と同じ値を使う。

対象の5条件(いずれも世代5000のみ——窓ではなく単一時点):
  A  総当たり       scripts/output/coupling_markov_production          seed 200-269 (70)
  B  環シャッフル    scripts/output/exploratory_spatial_network/shuffle_k8  seed 0-49 (50)
  C  環局所配置      scripts/output/exploratory_spatial_network/local_k8    seed 0-49 (50)
  D_scent     M2     scripts/output/exploratory_spatial_network/scent_n1000      seed 0-29 (30)
  D_scent_low M2-low  scripts/output/exploratory_spatial_network/scent_low_n1000  seed 0-29 (30)

出力(--out-dir、既定docs/exploratory_spatial_network/viewer/、集計値のみ):
  - condition_network_edges.json:  {"abm": {opp: {grouping: {condition: [[a,b,w],...]}}}, "meta": {...}}
  - condition_network_nodes.json:  同じ構造でnode頻度
  - condition_network_group_size.csv: condition,grouping,seeds_available,group_size,individuals

Mac上で実行すること(各条件の生データはMacにしかないため):
    venv/bin/python scripts/exploratory_spatial_network/export_viewer_by_condition.py \\
        --thresholds-json-a scripts/output/coupling_markov_production/analysis/type_thresholds.json \\
        --out-dir docs/exploratory_spatial_network/viewer --workers 5 < /dev/null
"""

import argparse
import csv
import gzip
import heapq
import importlib.util
import json
import random
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
sys.path.insert(0, str(REPO_ROOT))

from evopersonality_abm.k_model_cross_lineage import load_series_first_rounds  # noqa: E402
from evopersonality_abm.markov_recovery import build_edges, load_vocab, self_loop_edges  # noqa: E402

_kdv_spec = importlib.util.spec_from_file_location("k_depth_viewer_all", SCRIPTS_DIR / "exploratory_hbes2026" / "k_depth_viewer_all.py")
kdv_mod = importlib.util.module_from_spec(_kdv_spec)
sys.modules["k_depth_viewer_all"] = kdv_mod
_kdv_spec.loader.exec_module(kdv_mod)

OPPS = kdv_mod.OPPS
GROUPINGS = kdv_mod.GROUPINGS
TARGET = kdv_mod.TARGET
MIX_TYPES = ["K_Dismissing", "K_Preoccupied"]
MIN_GROUP = 15
RESERVOIR = 40

CONDITIONS = {
    "A": ("scripts/output/coupling_markov_production", list(range(200, 270))),
    "B": ("scripts/output/exploratory_spatial_network/shuffle_k8", list(range(50))),
    "C": ("scripts/output/exploratory_spatial_network/local_k8", list(range(50))),
    "D_scent": ("scripts/output/exploratory_spatial_network/scent_n1000", list(range(30))),
    "D_scent_low": ("scripts/output/exploratory_spatial_network/scent_low_n1000", list(range(30))),
}


def census_path(data_dir: Path, seed: int, age: int) -> Path:
    return data_dir / f"seed_{seed}_probe_age_{age}_census.csv.gz"


def moves_path(data_dir: Path, seed: int, age: int) -> Path:
    return data_dir / f"seed_{seed}_probe_age_{age}_moves.csv.gz"


def one_seed_file(data_dir_str: str, seed: int, age: int, tko: float, tks: float, reservoir: int):
    """(seed, pool, counts) for one seed: pool[(type, opp)] = up to
    `reservoir` (rank_key, series) pairs (weighted reservoir sample,
    frequency-proportional); counts[type] = individuals (summed over
    this seed's own census). No depth split: every genotype of a given
    type contributes regardless of memory depth."""
    data_dir = Path(data_dir_str)
    c, m = census_path(data_dir, seed, age), moves_path(data_dir, seed, age)
    if not (c.exists() and m.exists()):
        return seed, None, None
    rng = random.Random(f"{seed}_{age}")
    info: Dict[int, Tuple[int, str]] = {}
    with gzip.open(c, "rt", newline="") as f:
        for row in csv.DictReader(f):
            gid = int(row["genotype_id"])
            info[gid] = (int(row["frequency"]), kdv_mod.classify(float(row["k_out"]), float(row["k_self"]), tko, tks))
    counts: Dict[str, int] = defaultdict(int)
    for _gid, (fq, t) in info.items():
        counts[t] += fq
    ser = load_series_first_rounds(m)
    res: Dict[Tuple[str, str], List[Tuple[float, str]]] = defaultdict(list)
    for opp in OPPS:
        for gid, lst in ser.get(opp, {}).items():
            if gid not in info or not lst:
                continue
            fq, t = info[gid]
            w = fq / len(lst)
            for s in lst:
                res[(t, opp)].append((rng.random() ** (1.0 / w), s))
    out = {k: heapq.nlargest(reservoir, v) for k, v in res.items()}
    return seed, out, dict(counts)


def build_edges_and_nodes(series_list: List[str], vocab) -> Tuple[Dict[Tuple[str, str], float], Dict[str, float]]:
    edges = dict(build_edges(series_list, vocab))
    edges.update({(n, n): w for n, w in self_loop_edges(series_list, vocab).items()})
    cnt: Dict[str, float] = defaultdict(int)
    for sr in series_list:
        for wd in set(x.strip().rstrip("。") for x in sr.split(",")):
            if wd in vocab:
                cnt[wd] += 1
    return edges, cnt


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--thresholds-json-a", default="scripts/output/coupling_markov_production/analysis/type_thresholds.json")
    ap.add_argument("--age", type=int, default=5000)
    ap.add_argument("--n-draws", type=int, default=100)
    ap.add_argument("--min-group", type=int, default=MIN_GROUP)
    ap.add_argument("--reservoir", type=int, default=RESERVOIR)
    ap.add_argument("--master-seed", type=str, default="condition_network_viewer_v1")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out-dir", default="docs/exploratory_spatial_network/viewer")
    a = ap.parse_args()

    with open(a.thresholds_json_a) as f:
        th_a = json.load(f)
    tko, tks = th_a["threshold_kout"], th_a["threshold_kself"]

    t0 = time.time()
    pool: Dict[Tuple[str, int, str, str], List[Tuple[float, str]]] = {}
    counts: Dict[Tuple[str, str], int] = defaultdict(int)  # (condition, type) -> individuals

    jobs = [(cond, data_dir, seed) for cond, (data_dir, seeds) in CONDITIONS.items() for seed in seeds]
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futs = {ex.submit(one_seed_file, data_dir, seed, a.age, tko, tks, a.reservoir): (cond, seed)
                for cond, data_dir, seed in jobs}
        done = miss = 0
        for fut in as_completed(futs):
            cond, seed = futs[fut]
            _s, out, cnt = fut.result()
            done += 1
            if out is None:
                miss += 1
            else:
                for (t, opp), lst in out.items():
                    pool[(cond, seed, t, opp)] = lst
                for t, n in cnt.items():
                    counts[(cond, t)] += n
            if done % 50 == 0 or done == len(jobs):
                print(f"{done}/{len(jobs)} seed files loaded (missing {miss}), {time.time()-t0:.0f}s", flush=True)

    rng = random.Random(a.master_seed)
    edges_out: Dict[str, Dict[str, Dict[str, list]]] = defaultdict(lambda: defaultdict(dict))
    nodes_out: Dict[str, Dict[str, Dict[str, dict]]] = defaultdict(lambda: defaultdict(dict))
    gs_rows = []

    for opp, vname in OPPS.items():
        vocab = load_vocab(vname)
        vs = sorted(vocab)
        for grouping in GROUPINGS:
            types = MIX_TYPES if grouping == "Mix" else [grouping]
            for cond, (_data_dir, seeds) in CONDITIONS.items():
                byseed = {}
                for s in seeds:
                    lst = []
                    for t in types:
                        lst += pool.get((cond, s, t, opp), [])
                    if lst:
                        byseed[s] = [x[1] for x in heapq.nlargest(a.reservoir, lst)]
                gs = min(TARGET[grouping], len(byseed))
                individuals = sum(counts.get((cond, t), 0) for t in types)
                if opp == "TFT":
                    gs_rows.append({"condition": cond, "grouping": grouping, "seeds_available": len(byseed),
                                     "group_size": gs, "individuals": individuals})
                if gs < a.min_group:
                    continue
                esum: Dict[Tuple[str, str], float] = defaultdict(float)
                nsum: Dict[str, float] = defaultdict(float)
                keys = list(byseed)
                for _ in range(a.n_draws):
                    series = [rng.choice(byseed[s]) for s in rng.sample(keys, gs)]
                    edges, cnt = build_edges_and_nodes(series, vocab)
                    for k, v in edges.items():
                        esum[k] += v
                    for wd in vs:
                        nsum[wd] += cnt.get(wd, 0) / gs
                edges_out[opp][grouping][cond] = [[x, y, round(v / a.n_draws, 4)] for (x, y), v in sorted(esum.items())]
                nodes_out[opp][grouping][cond] = {wd: round(nsum[wd] / a.n_draws, 4) for wd in vs}
        print("built", opp, flush=True)

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "age": a.age, "n_draws": a.n_draws, "min_group": a.min_group,
        "type_split": "(b) condition A's absolute type_thresholds.json",
        "conditions": {c: {"seeds": len(seeds)} for c, (_d, seeds) in CONDITIONS.items()},
        "note": "no memory-depth split (all depths pooled) -- axis is condition, not depth",
    }
    json.dump({"abm": edges_out, "meta": meta}, open(out_dir / "condition_network_edges.json", "w", encoding="utf-8"),
               ensure_ascii=False, separators=(",", ":"))
    json.dump({"abm_nodes": nodes_out, "meta": meta}, open(out_dir / "condition_network_nodes.json", "w", encoding="utf-8"),
               ensure_ascii=False, separators=(",", ":"))
    with open(out_dir / "condition_network_group_size.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["condition", "grouping", "seeds_available", "group_size", "individuals"])
        w.writeheader()
        w.writerows(gs_rows)
    print("wrote", out_dir, f"total elapsed={time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
