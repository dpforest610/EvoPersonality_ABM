import csv
import gzip
import importlib.util
import json
import random
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts" / "exploratory_spatial_network"

_pilot_spec = importlib.util.spec_from_file_location("run_coupling_markov_pilot", REPO_ROOT / "scripts" / "run_coupling_markov_pilot.py")
pilot_mod = importlib.util.module_from_spec(_pilot_spec)
sys.modules["run_coupling_markov_pilot"] = pilot_mod
_pilot_spec.loader.exec_module(pilot_mod)

_mod_spec = importlib.util.spec_from_file_location("analyze_d", SCRIPTS_DIR / "analyze_d.py")
mod = importlib.util.module_from_spec(_mod_spec)
sys.modules["analyze_d"] = mod
_mod_spec.loader.exec_module(mod)

from evopersonality_abm.coupling import random_genome  # noqa: E402


def make_condition_data(out_dir: Path, n_seeds: int, pop: int, seed_offset: int = 0):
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


def test_parse_seeds():
    assert mod.parse_seeds("0,1") == [0, 1]
    assert mod.parse_seeds("0-3") == [0, 1, 2, 3]


def test_pooled_mean_k_is_frequency_weighted():
    census_by_seed = {
        0: [(0, 3, 1, "0,1", "0", 0.1, 0.9), (1, 1, 1, "0,1", "0", 0.9, 0.1)],
        1: [(0, 1, 1, "0,1", "0", 0.5, 0.5)],
    }
    mko, mks = mod.pooled_mean_k(census_by_seed)
    assert abs(mko - (0.1 * 3 + 0.9 + 0.5) / 5) < 1e-9
    assert abs(mks - (0.9 * 3 + 0.1 + 0.5) / 5) < 1e-9


def test_end_to_end_main_writes_all_outputs(tmp_path):
    scent_dir = tmp_path / "scent_n1000"
    scent_low_dir = tmp_path / "scent_low_n1000"
    n_seeds, pop = 5, 15
    age = make_condition_data(scent_dir, n_seeds, pop, seed_offset=0)
    make_condition_data(scent_low_dir, n_seeds, pop, seed_offset=0)

    thresholds_path = tmp_path / "type_thresholds.json"
    thresholds_path.write_text(json.dumps({"threshold_kout": 0.5, "threshold_kself": 0.5}))

    out_dir = tmp_path / "docs_out"
    sys.argv = [
        "analyze_d.py",
        "--scent-dir", str(scent_dir), "--scent-low-dir", str(scent_low_dir),
        "--thresholds-json-a", str(thresholds_path),
        "--seeds", f"0-{n_seeds - 1}", "--age", str(age),
        "--n-draws", "3", "--n-bootstrap-seed", "10",
        "--workers", "1", "--out-dir", str(out_dir), "--out-suffix", "_v2",
    ]
    mod.main()

    assert (out_dir / "p4_alt_retaliation_d_v2.csv").exists()
    assert (out_dir / "p4_j_star_d_v2.csv").exists()
    assert (out_dir / "p4_type_composition_and_k_means.csv").exists()

    with open(out_dir / "p4_alt_retaliation_d_v2.csv", newline="") as f:
        alt_rows = list(csv.DictReader(f))
    conditions = {r["condition"] for r in alt_rows}
    assert conditions == {"M2", "M2-low"}
    opponents = {r["opponent"] for r in alt_rows}
    assert opponents <= {"TFT", "GRA", "RAN"}

    with open(out_dir / "p4_j_star_d_v2.csv", newline="") as f:
        j_rows = list(csv.DictReader(f))
    # 2 conditions x 2 methods x 2 groupings x 3 opponents = 24 rows
    assert len(j_rows) == 24
    for r in j_rows:
        assert r["condition"] in ("M2", "M2-low")
        assert r["grouping"] in ("K_Secure", "全体")
        assert r["method"] in ("a", "b")

    with open(out_dir / "p4_type_composition_and_k_means.csv", newline="") as f:
        lines = f.read().splitlines()
    assert "condition,type,fraction" in lines[0]
    assert any("mean_k_out" in ln for ln in lines)


def test_skip_type_composition_flag(tmp_path):
    scent_dir = tmp_path / "scent_n1000"
    scent_low_dir = tmp_path / "scent_low_n1000"
    n_seeds, pop = 4, 12
    age = make_condition_data(scent_dir, n_seeds, pop, seed_offset=0)
    make_condition_data(scent_low_dir, n_seeds, pop, seed_offset=0)

    thresholds_path = tmp_path / "type_thresholds.json"
    thresholds_path.write_text(json.dumps({"threshold_kout": 0.5, "threshold_kself": 0.5}))

    out_dir = tmp_path / "docs_out"
    sys.argv = [
        "analyze_d.py",
        "--scent-dir", str(scent_dir), "--scent-low-dir", str(scent_low_dir),
        "--thresholds-json-a", str(thresholds_path),
        "--seeds", f"0-{n_seeds - 1}", "--age", str(age),
        "--n-draws", "2", "--n-bootstrap-seed", "5", "--draws-per-bootstrap", "3",
        "--workers", "1", "--out-dir", str(out_dir), "--out-suffix", "_sensitivity3",
        "--skip-type-composition",
    ]
    mod.main()

    assert (out_dir / "p4_j_star_d_sensitivity3.csv").exists()
    assert not (out_dir / "p4_type_composition_and_k_means.csv").exists()
