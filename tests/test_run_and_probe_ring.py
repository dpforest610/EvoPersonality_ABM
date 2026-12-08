import csv
import gzip
import importlib.util
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"

_pilot_spec = importlib.util.spec_from_file_location("run_coupling_markov_pilot", SCRIPTS_DIR / "run_coupling_markov_pilot.py")
pilot_mod = importlib.util.module_from_spec(_pilot_spec)
sys.modules["run_coupling_markov_pilot"] = pilot_mod
_pilot_spec.loader.exec_module(pilot_mod)

_sweep_spec = importlib.util.spec_from_file_location("run_local_placement_sweep", SCRIPTS_DIR / "run_local_placement_sweep.py")
sweep_mod = importlib.util.module_from_spec(_sweep_spec)
sys.modules["run_local_placement_sweep"] = sweep_mod
_sweep_spec.loader.exec_module(sweep_mod)

_mod_spec = importlib.util.spec_from_file_location(
    "run_and_probe_ring", SCRIPTS_DIR / "exploratory_spatial_network" / "run_and_probe_ring.py"
)
mod = importlib.util.module_from_spec(_mod_spec)
sys.modules["run_and_probe_ring"] = mod
_mod_spec.loader.exec_module(mod)

from evopersonality_abm.spatial import run_coupled_evolution_opponent_count  # noqa: E402

TINY_PARAMS = dict(
    population_size=10,
    rounds_per_duel=10,
    point_mutation_rate=0.05,
    duplication_rate=0.02,
    split_rate=0.02,
    max_memory_depth=8,
    min_memory_depth=0,
    k_mutation_std=0.05,
    noise_std=0.05,
)


def write_fake_individual_log(path: Path, generation: int, stats) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["generation", "agent_index", "k_out", "k_self", "memory_depth", "payoff",
                    "opponent_mean_k_self", "opponent_mean_k_out"])
        for i in range(len(stats.k_out)):
            w.writerow([generation, i, f"{stats.k_out[i]:.6f}", f"{stats.k_self[i]:.6f}",
                        stats.memory_depths[i], f"{stats.payoffs[i]:.6f}", 0.0, 0.0])


def test_parse_seeds_handles_commas_and_ranges():
    assert mod.parse_seeds("0,1") == [0, 1]
    assert mod.parse_seeds("0-3") == [0, 1, 2, 3]
    assert mod.parse_seeds("0,2-4,9") == [0, 2, 3, 4, 9]


def test_read_existing_final_state_picks_max_generation(tmp_path):
    path = tmp_path / "log.csv"
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["generation", "agent_index", "k_out", "k_self", "memory_depth", "payoff",
                     "opponent_mean_k_self", "opponent_mean_k_out"])
        w.writerow([100, 0, "0.100000", "0.900000", 2, "1.0", "0.0", "0.0"])
        w.writerow([200, 0, "0.200000", "0.800000", 3, "1.0", "0.0", "0.0"])
    max_gen, by_agent = mod.read_existing_final_state(path)
    assert max_gen == 200
    assert by_agent == {0: (0.2, 0.8, 3)}


def test_verify_seed_passes_against_its_own_matching_replay(tmp_path, monkeypatch):
    k, seed, placement, generations = 4, 0, "local", 20
    chunk_stats, genomes, *_ = run_coupled_evolution_opponent_count(
        seed=seed, k=k, generations=generations, start_generation=0,
        placement=placement, return_state=True, **TINY_PARAMS,
    )
    last = chunk_stats[-1]
    log_path = tmp_path / "out" / f"k{k}" / f"seed_{seed}_individual_log.csv"
    write_fake_individual_log(log_path, last.generation, last)

    fake_out_root = tmp_path / "out"
    monkeypatch.setattr(mod, "out_root_for", lambda p: fake_out_root)

    ok, mismatches = mod.verify_seed(k, seed, placement, chunk_stats)
    assert ok, mismatches
    assert mismatches == []


def test_verify_seed_detects_a_tampered_value(tmp_path, monkeypatch):
    k, seed, placement, generations = 4, 0, "local", 20
    chunk_stats, genomes, *_ = run_coupled_evolution_opponent_count(
        seed=seed, k=k, generations=generations, start_generation=0,
        placement=placement, return_state=True, **TINY_PARAMS,
    )
    last = chunk_stats[-1]
    log_path = tmp_path / "out" / f"k{k}" / f"seed_{seed}_individual_log.csv"
    write_fake_individual_log(log_path, last.generation, last)

    # tamper with the committed CSV after writing it correctly
    with open(log_path, newline="") as f:
        rows = list(csv.reader(f))
    rows[1][2] = "9.999999"  # agent 0's k_out, deliberately wrong
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerows(rows)

    fake_out_root = tmp_path / "out"
    monkeypatch.setattr(mod, "out_root_for", lambda p: fake_out_root)

    ok, mismatches = mod.verify_seed(k, seed, placement, chunk_stats)
    assert not ok
    assert any("agent=0 k_out" in m for m in mismatches)


def test_run_and_probe_one_seed_end_to_end_writes_census_and_moves(tmp_path, monkeypatch):
    k, seed, placement, generations = 4, 0, "local", 20

    # build a genuinely-matching individual_log.csv the same way production does
    chunk_stats, genomes, *_ = run_coupled_evolution_opponent_count(
        seed=seed, k=k, generations=generations, start_generation=0,
        placement=placement, return_state=True, **TINY_PARAMS,
    )
    last = chunk_stats[-1]
    assert last.generation == generations - 1  # convention: last iteration index is generations-1
    log_path = tmp_path / "out" / f"k{k}" / f"seed_{seed}_individual_log.csv"
    write_fake_individual_log(log_path, last.generation, last)

    fake_out_root = tmp_path / "out"
    final_out_dir = tmp_path / "final"
    monkeypatch.setattr(mod, "out_root_for", lambda p: fake_out_root)
    monkeypatch.setattr(mod, "final_out_dir_for", lambda p, kk: final_out_dir)
    monkeypatch.setattr(mod.rlps, "PARAMS", TINY_PARAMS)
    monkeypatch.setattr(mod, "PROBE_REPEATS", 2)
    monkeypatch.setattr(mod, "PROBE_ROUNDS", 5)
    monkeypatch.setattr(mod, "FREE_ROUNDS", 3)

    got_seed, ok, mismatches, elapsed = mod.run_and_probe_one_seed(k, seed, placement, generations)
    assert got_seed == seed
    assert ok, mismatches

    census_file = pilot_mod.census_path(final_out_dir, seed, generations)
    moves_file = pilot_mod.moves_path(final_out_dir, seed, generations)
    assert census_file.exists()
    assert moves_file.exists()
    with gzip.open(census_file, "rt", newline="") as f:
        rows = list(csv.DictReader(f))
    assert sum(int(r["frequency"]) for r in rows) == TINY_PARAMS["population_size"]
    assert all(row["table"] for row in rows)  # Lindgren table preserved


def test_run_and_probe_one_seed_skips_probing_on_mismatch(tmp_path, monkeypatch):
    k, seed, placement, generations = 4, 0, "local", 20
    chunk_stats, genomes, *_ = run_coupled_evolution_opponent_count(
        seed=seed, k=k, generations=generations, start_generation=0,
        placement=placement, return_state=True, **TINY_PARAMS,
    )
    last = chunk_stats[-1]
    log_path = tmp_path / "out" / f"k{k}" / f"seed_{seed}_individual_log.csv"
    write_fake_individual_log(log_path, last.generation, last)
    with open(log_path, newline="") as f:
        rows = list(csv.reader(f))
    rows[1][3] = "9.999999"  # k_self, deliberately wrong
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerows(rows)

    fake_out_root = tmp_path / "out"
    final_out_dir = tmp_path / "final"
    monkeypatch.setattr(mod, "out_root_for", lambda p: fake_out_root)
    monkeypatch.setattr(mod, "final_out_dir_for", lambda p, kk: final_out_dir)
    monkeypatch.setattr(mod.rlps, "PARAMS", TINY_PARAMS)

    got_seed, ok, mismatches, elapsed = mod.run_and_probe_one_seed(k, seed, placement, generations)
    assert not ok
    assert mismatches
    assert not final_out_dir.exists()
