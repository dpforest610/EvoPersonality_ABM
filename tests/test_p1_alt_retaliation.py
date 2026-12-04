import csv
import gzip
import importlib.util
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
mod_path = REPO_ROOT / "scripts" / "exploratory_spatial_network" / "p1_alt_retaliation.py"
spec = importlib.util.spec_from_file_location("p1_alt_retaliation", mod_path)
mod = importlib.util.module_from_spec(spec)
sys.modules["p1_alt_retaliation"] = mod
spec.loader.exec_module(mod)


def test_per_series_alt_count_counts_alternating_sakuan_pairs():
    # 搾→惨→搾→惨→... each adjacent pair counts as an alternation
    st = ["搾", "惨", "搾", "惨"] + ["和"] * 16
    alt_count, _ret = mod.per_series(st)
    assert alt_count == 3


def test_per_series_retaliation_is_fraction_of_punish_after_cd():
    # "惨" followed by "搾" or "底" counts as retaliation; followed by anything else does not
    st = ["惨", "搾", "惨", "底", "惨", "和"] + ["和"] * 14
    _alt, ret = mod.per_series(st)
    assert ret == 2 / 3


def test_per_series_retaliation_is_none_when_no_cd_occurs():
    st = ["和"] * 20
    _alt, ret = mod.per_series(st)
    assert ret is None


def write_fake_census(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", newline="") as f:
        w = csv.writer(f)
        w.writerow(["genotype_id", "memory_depth", "frequency", "table", "prehistory", "k_out", "k_self"])
        for gid, freq in rows:
            w.writerow([gid, 1, freq, "0,1", "0", "0.5", "0.5"])


def write_fake_moves(path: Path, entries):
    """entries: [(opponent, gid, repeat, own_moves, opp_moves), ...] -- own/opp_moves are 20-length C/D lists."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", newline="") as f:
        w = csv.writer(f)
        w.writerow(["genotype_id", "opponent", "repeat", "round", "own_move", "opp_move"])
        for opp, gid, rep, own, oppm in entries:
            for r, (om, pm) in enumerate(zip(own, oppm), start=1):
                w.writerow([gid, opp, rep, r, om, pm])


def test_pooled_metrics_for_seed_weights_by_frequency(tmp_path):
    cpath = tmp_path / "census.csv.gz"
    mpath = tmp_path / "moves.csv.gz"
    # genotype 0 (freq=3): all-D vs TFT -> CD then DD forever: alt_count=0
    g0_own = ["D"] * 20
    g0_opp = ["C"] + ["D"] * 19
    # genotype 1 (freq=1): alternates C/D to create alternations
    g1_own = ["C", "D"] * 10
    g1_opp = ["D", "C"] * 10
    write_fake_census(cpath, [(0, 3), (1, 1)])
    write_fake_moves(mpath, [
        ("TFT", 0, 0, g0_own, g0_opp),
        ("TFT", 1, 0, g1_own, g1_opp),
    ])
    result = mod.pooled_metrics_for_seed(cpath, mpath)
    assert "TFT" in result
    # genotype 0 dominates (freq 3 vs 1), so pooled alt_count should be closer to g0's own value
    g0_alt, _ = mod.per_series([mod.STATE[o + p] for o, p in zip(g0_own, g0_opp)])
    g1_alt, _ = mod.per_series([mod.STATE[o + p] for o, p in zip(g1_own, g1_opp)])
    expected = (3 * g0_alt + 1 * g1_alt) / 4
    assert abs(result["TFT"]["alt_count"] - expected) < 1e-9


def test_judge_metric_hit_miss_unclear():
    assert mod.judge_metric(-1.0, -1.5, -0.5) == "当たり"
    assert mod.judge_metric(1.0, 0.5, 1.5) == "外れ"
    assert mod.judge_metric(-0.1, -0.5, 0.3) == "不明瞭"
    assert mod.judge_metric(0.1, -0.3, 0.5) == "外れ"


def test_bootstrap_ci_is_centered_near_the_sample_mean():
    import random
    rng = random.Random(0)
    values = [1.0, 1.1, 0.9, 1.05, 0.95, 1.0, 1.0]
    lo, hi = mod.bootstrap_ci(values, 2000, rng)
    assert lo <= sum(values) / len(values) <= hi


def test_end_to_end_main_writes_csv_and_judgment(tmp_path, monkeypatch):
    local_dir = tmp_path / "local_k8"
    shuffle_dir = tmp_path / "shuffle_k8"
    for seed in (0, 1, 2):
        # C (local): low alt_count; B (shuffle): high alt_count -- deterministic, no noise
        c_own, c_opp = ["C"] * 20, ["C"] * 20  # 和和和... no alternation
        b_own = ["C", "D"] * 10
        b_opp = ["D", "C"] * 10
        write_fake_census(local_dir / f"seed_{seed}_probe_age_20_census.csv.gz", [(0, 1)])
        write_fake_moves(local_dir / f"seed_{seed}_probe_age_20_moves.csv.gz", [("TFT", 0, 0, c_own, c_opp)])
        write_fake_census(shuffle_dir / f"seed_{seed}_probe_age_20_census.csv.gz", [(0, 1)])
        write_fake_moves(shuffle_dir / f"seed_{seed}_probe_age_20_moves.csv.gz", [("TFT", 0, 0, b_own, b_opp)])

    out_dir = tmp_path / "out"
    sys.argv = [
        "p1_alt_retaliation.py",
        "--local-dir", str(local_dir), "--shuffle-dir", str(shuffle_dir),
        "--seeds", "0-2", "--age", "20", "--n-boot", "200", "--out-dir", str(out_dir),
    ]
    mod.main()

    assert (out_dir / "p1_alt_retaliation.csv").exists()
    assert (out_dir / "p1_judgment.json").exists()
    import json
    judgment = json.loads((out_dir / "p1_judgment.json").read_text())
    assert judgment["per_metric"]["alt_count"]["hit"] is True  # C (0 alt) < B (19 alt), clearly significant
    assert judgment["overall"] in ("当たり", "一部当たり")
