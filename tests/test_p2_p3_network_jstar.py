import csv
import gzip
import importlib.util
import json
import random
import statistics
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"

_pilot_spec = importlib.util.spec_from_file_location("run_coupling_markov_pilot", SCRIPTS_DIR / "run_coupling_markov_pilot.py")
pilot_mod = importlib.util.module_from_spec(_pilot_spec)
sys.modules["run_coupling_markov_pilot"] = pilot_mod
_pilot_spec.loader.exec_module(pilot_mod)

mod_path = SCRIPTS_DIR / "exploratory_spatial_network" / "p2_p3_network_jstar.py"
spec = importlib.util.spec_from_file_location("p2_p3_network_jstar", mod_path)
mod = importlib.util.module_from_spec(spec)
sys.modules["p2_p3_network_jstar"] = mod
spec.loader.exec_module(mod)

from evopersonality_abm.coupling import random_genome  # noqa: E402


def make_condition_data(out_dir: Path, n_seeds: int, pop: int, seed_offset: int = 0):
    """Writes real seed_{s}_probe_age_{age}_{census,moves}.csv.gz files
    (same pipeline as the real probe) for n_seeds tiny populations."""
    age = 20
    out_dir.mkdir(parents=True, exist_ok=True)
    for i in range(n_seeds):
        seed = seed_offset + i
        rng = random.Random(seed)
        genomes = [random_genome(1, rng) for _ in range(pop)]
        pilot_mod.run_probes_for_age(
            genomes, age, seed, out_dir,
            probe_repeats=2, probe_rounds=20, free_rounds=5, probe_noise_std=0.05,
            master_seed=f"test_{out_dir.name}",
        )
    return age


def test_pooled_median_threshold_is_frequency_weighted():
    census_by_seed = {
        0: [(0, 3, 1, "0,1", "0", 0.1, 0.9), (1, 1, 1, "0,1", "0", 0.9, 0.1)],
        1: [(0, 1, 1, "0,1", "0", 0.5, 0.5)],
    }
    tko, tks = mod.pooled_median_threshold(census_by_seed)
    k_outs = [0.1] * 3 + [0.9] + [0.5]
    k_selfs = [0.9] * 3 + [0.1] + [0.5]
    assert tko == statistics.median(k_outs)
    assert tks == statistics.median(k_selfs)


def test_classify_census_and_build_type_pools_and_composition():
    census_by_seed = {
        0: [(0, 2, 1, "0,1", "0", 0.9, 0.9), (1, 1, 1, "0,1", "0", 0.1, 0.1), (2, 1, 1, "0,1", "0", 0.9, 0.1)],
    }
    tko, tks = 0.5, 0.5
    gid_to_type = mod.classify_census(census_by_seed, tko, tks)
    assert gid_to_type[0][0] == "K_Secure"
    assert gid_to_type[0][1] == "K_Fearful"
    assert gid_to_type[0][2] == "K_Preoccupied"  # low k_self, high k_out

    pools = mod.build_type_pools(census_by_seed, gid_to_type, "K_Secure")
    freq, idents = pools[0]
    assert freq == {0: 2}

    mix_pools = mod.build_type_pools(census_by_seed, gid_to_type, "全体")
    freq_mix, _idents = mix_pools[0]
    assert freq_mix == {2: 1}  # K_Fearful (gid1) excluded; only K_Preoccupied (gid2) is in Mix

    comp = mod.composition(census_by_seed, gid_to_type)
    assert abs(comp["K_Secure"] - 0.5) < 1e-9
    assert abs(comp["K_Fearful"] - 0.25) < 1e-9
    assert abs(comp["K_Preoccupied"] - 0.25) < 1e-9
    assert comp["K_Dismissing"] == 0.0


def test_end_to_end_main_runs_and_writes_all_outputs(tmp_path):
    local_dir = tmp_path / "local_k8"
    shuffle_dir = tmp_path / "shuffle_k8"
    production_dir = tmp_path / "coupling_markov_production"
    out_dir = tmp_path / "docs_out"

    n_seeds, pop = 6, 20
    age = make_condition_data(local_dir, n_seeds, pop, seed_offset=0)
    make_condition_data(shuffle_dir, n_seeds, pop, seed_offset=0)
    make_condition_data(production_dir, n_seeds, pop, seed_offset=200)

    # a minimal real type_thresholds.json (median k_out/k_self = 0.5 is a reasonable stand-in)
    thresholds_path = tmp_path / "type_thresholds.json"
    thresholds_path.write_text(json.dumps({"threshold_kout": 0.5, "threshold_kself": 0.5}))

    sys.argv = [
        "p2_p3_network_jstar.py",
        "--local-dir", str(local_dir), "--shuffle-dir", str(shuffle_dir),
        "--production-dir", str(production_dir), "--thresholds-json-a", str(thresholds_path),
        "--bc-seeds", f"0-{n_seeds - 1}", "--a-seed-offset", "200", "--a-seeds", str(n_seeds),
        "--age", str(age), "--n-draws", "3", "--n-bootstrap-seed", "10",
        "--workers", "1", "--out-dir", str(out_dir),
    ]
    mod.main()

    assert (out_dir / "p2_j_star_bc.csv").exists()
    assert (out_dir / "p3_j_star_b_vs_a.csv").exists()
    assert (out_dir / "p2_judgment.json").exists()
    assert (out_dir / "p3_judgment.json").exists()
    assert (out_dir / "type_composition_absolute.csv").exists()

    with open(out_dir / "p2_j_star_bc.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    # 2 groupings x 2 methods x 3 opponents = 12 rows
    assert len(rows) == 12
    for r in rows:
        assert r["grouping"] in ("K_Secure", "全体")
        assert r["method"] in ("a", "b")
        assert r["opponent"] in ("TFT", "GRA", "RAN")

    with open(out_dir / "type_composition_absolute.csv", newline="") as f:
        comp_rows = list(csv.DictReader(f))
    conditions = {r["condition"] for r in comp_rows}
    assert conditions == {"B", "C"}
    types_per_cond = {r["type"] for r in comp_rows if r["condition"] == "B"}
    assert types_per_cond == {"K_Secure", "K_Dismissing", "K_Preoccupied", "K_Fearful"}
