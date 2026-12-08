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

_mod_spec = importlib.util.spec_from_file_location("export_viewer_by_condition", SCRIPTS_DIR / "export_viewer_by_condition.py")
mod = importlib.util.module_from_spec(_mod_spec)
sys.modules["export_viewer_by_condition"] = mod
_mod_spec.loader.exec_module(mod)

from evopersonality_abm.coupling import random_genome  # noqa: E402


def make_condition_data(out_dir: Path, n_seeds: int, pop: int, seed_offset: int = 0, age: int = 20):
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


def test_one_seed_file_returns_pool_and_counts(tmp_path):
    data_dir = tmp_path / "cond_a"
    make_condition_data(data_dir, n_seeds=1, pop=20, seed_offset=0, age=20)
    seed, pool, counts = mod.one_seed_file(str(data_dir), 0, 20, tko=0.5, tks=0.5, reservoir=40)
    assert seed == 0
    assert pool is not None
    assert sum(counts.values()) == 20
    # every (type, opponent) key in pool should use a type from the 4 known labels
    for (t, _opp) in pool:
        assert t in ("K_Secure", "K_Dismissing", "K_Preoccupied", "K_Fearful")


def test_one_seed_file_returns_none_when_missing(tmp_path):
    seed, pool, counts = mod.one_seed_file(str(tmp_path / "nonexistent"), 0, 20, 0.5, 0.5, 40)
    assert pool is None and counts is None


def test_end_to_end_main_writes_all_outputs_with_tiny_conditions(tmp_path, monkeypatch):
    age = 20
    cond_dirs = {}
    for cond, n_seeds in (("A", 4), ("B", 3), ("C", 3), ("D_scent", 2), ("D_scent_low", 2)):
        d = tmp_path / cond
        make_condition_data(d, n_seeds=n_seeds, pop=15, seed_offset=0, age=age)
        cond_dirs[cond] = (str(d), list(range(n_seeds)))
    monkeypatch.setattr(mod, "CONDITIONS", cond_dirs)

    thresholds_path = tmp_path / "type_thresholds.json"
    thresholds_path.write_text(json.dumps({"threshold_kout": 0.5, "threshold_kself": 0.5}))

    out_dir = tmp_path / "viewer_out"
    sys.argv = [
        "export_viewer_by_condition.py",
        "--thresholds-json-a", str(thresholds_path),
        "--age", str(age), "--n-draws", "3", "--min-group", "1",
        "--workers", "1", "--out-dir", str(out_dir),
    ]
    mod.main()

    edges_path = out_dir / "condition_network_edges.json"
    nodes_path = out_dir / "condition_network_nodes.json"
    gs_path = out_dir / "condition_network_group_size.csv"
    assert edges_path.exists()
    assert nodes_path.exists()
    assert gs_path.exists()

    edges = json.loads(edges_path.read_text())
    assert "abm" in edges and "meta" in edges
    assert edges["meta"]["type_split"].startswith("(b)")
    assert "TFT" in edges["abm"]
    # at least one grouping/condition combination produced edges (small pop, min_group=1)
    assert any(edges["abm"]["TFT"][g] for g in edges["abm"]["TFT"])

    nodes = json.loads(nodes_path.read_text())
    assert "abm_nodes" in nodes

    gs_text = gs_path.read_text()
    assert "condition,grouping,seeds_available,group_size,individuals" in gs_text
    for cond in cond_dirs:
        assert cond in gs_text
