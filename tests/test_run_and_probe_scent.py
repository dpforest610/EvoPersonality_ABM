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

_sweep_spec = importlib.util.spec_from_file_location("run_scent_spatial_sweep_n1000", SCRIPTS_DIR / "run_scent_spatial_sweep_n1000.py")
sweep_mod = importlib.util.module_from_spec(_sweep_spec)
sys.modules["run_scent_spatial_sweep_n1000"] = sweep_mod
_sweep_spec.loader.exec_module(sweep_mod)

_mod_spec = importlib.util.spec_from_file_location(
    "run_and_probe_scent", SCRIPTS_DIR / "exploratory_spatial_network" / "run_and_probe_scent.py"
)
mod = importlib.util.module_from_spec(_mod_spec)
sys.modules["run_and_probe_scent"] = mod
_mod_spec.loader.exec_module(mod)

from evopersonality_abm.scent_spatial import run_coupled_evolution_scent  # noqa: E402

TINY_PARAMS = dict(
    population_size=12, rounds_per_duel=10, point_mutation_rate=0.05,
    duplication_rate=0.02, split_rate=0.02, max_memory_depth=8,
    min_memory_depth=0, k_mutation_std=0.05, noise_std=0.05,
    grid_width=5, grid_height=5, n_phases=2, tau=1.0, radius=1,
)


def write_fake_individual_log_gz(path: Path, generation: int, stats) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", newline="") as f:
        w = csv.writer(f)
        w.writerow(["generation", "agent_index", "k_out", "k_self", "memory_depth", "payoff",
                    "opponent_mean_k_self", "opponent_mean_k_out", "pos_x", "pos_y"])
        for i in range(len(stats.k_out)):
            px, py = stats.positions[i]
            w.writerow([generation, i, f"{stats.k_out[i]:.6f}", f"{stats.k_self[i]:.6f}",
                        stats.memory_depths[i], f"{stats.payoffs[i]:.6f}", 0.0, 0.0, px, py])


def test_parse_seeds_handles_commas_and_ranges():
    assert mod.parse_seeds("0,1") == [0, 1]
    assert mod.parse_seeds("0-3") == [0, 1, 2, 3]


def test_existing_log_root_for_splits_low_suffix(monkeypatch):
    calls = []
    monkeypatch.setattr(mod.rsss, "out_root_for", lambda movement, suffix="": calls.append((movement, suffix)) or Path("x"))
    mod.existing_log_root_for("scent")
    mod.existing_log_root_for("scent_low")
    assert calls == [("scent", ""), ("scent", "_low")]


def test_read_existing_final_state_picks_max_generation(tmp_path):
    path = tmp_path / "log.csv.gz"
    with gzip.open(path, "wt", newline="") as f:
        w = csv.writer(f)
        w.writerow(["generation", "agent_index", "k_out", "k_self", "memory_depth", "payoff",
                     "opponent_mean_k_self", "opponent_mean_k_out", "pos_x", "pos_y"])
        w.writerow([100, 0, "0.100000", "0.900000", 2, "1.0", "0.0", "0.0", 1, 1])
        w.writerow([200, 0, "0.200000", "0.800000", 3, "1.0", "0.0", "0.0", 2, 2])
    max_gen, by_agent = mod.read_existing_final_state(path)
    assert max_gen == 200
    assert by_agent == {0: (0.2, 0.8, 3)}


def test_run_and_probe_one_seed_end_to_end_writes_census_and_moves(tmp_path, monkeypatch):
    seed, generations, label = 0, 15, "scent_low"
    chunk_stats, genomes, *_ = run_coupled_evolution_scent(
        seed=seed, generations=generations, start_generation=0,
        movement="scent", p_move=None, consider_move_prob=0.1,
        return_state=True, **TINY_PARAMS,
    )
    last = chunk_stats[-1]
    assert last.generation == generations - 1
    fake_log_root = tmp_path / "existing"
    log_path = fake_log_root / f"seed_{seed}_individual_log.csv.gz"
    write_fake_individual_log_gz(log_path, last.generation, last)

    final_out_dir = tmp_path / "final"
    monkeypatch.setattr(mod, "existing_log_root_for", lambda label: fake_log_root)
    monkeypatch.setattr(mod, "final_out_dir_for", lambda label: final_out_dir)
    monkeypatch.setattr(mod.rsss, "PARAMS", TINY_PARAMS)
    monkeypatch.setattr(mod, "PROBE_REPEATS", 2)
    monkeypatch.setattr(mod, "PROBE_ROUNDS", 5)
    monkeypatch.setattr(mod, "FREE_ROUNDS", 3)

    got_seed, ok, mismatches, elapsed = mod.run_and_probe_one_seed(label, seed, 0.1, generations, TINY_PARAMS["tau"])
    assert got_seed == seed
    assert ok, mismatches

    census_file = pilot_mod.census_path(final_out_dir, seed, generations)
    moves_file = pilot_mod.moves_path(final_out_dir, seed, generations)
    assert census_file.exists()
    assert moves_file.exists()
    with gzip.open(census_file, "rt", newline="") as f:
        rows = list(csv.DictReader(f))
    assert sum(int(r["frequency"]) for r in rows) == TINY_PARAMS["population_size"]
    assert all(row["table"] for row in rows)


def test_run_and_probe_one_seed_skips_probing_on_mismatch(tmp_path, monkeypatch):
    seed, generations, label = 0, 15, "scent"
    chunk_stats, genomes, *_ = run_coupled_evolution_scent(
        seed=seed, generations=generations, start_generation=0,
        movement="scent", p_move=None, consider_move_prob=None,
        return_state=True, **TINY_PARAMS,
    )
    last = chunk_stats[-1]
    fake_log_root = tmp_path / "existing"
    log_path = fake_log_root / f"seed_{seed}_individual_log.csv.gz"
    write_fake_individual_log_gz(log_path, last.generation, last)

    with gzip.open(log_path, "rt", newline="") as f:
        rows = list(csv.reader(f))
    rows[1][2] = "9.999999"  # agent 0's k_out, deliberately wrong
    with gzip.open(log_path, "wt", newline="") as f:
        csv.writer(f).writerows(rows)

    final_out_dir = tmp_path / "final"
    monkeypatch.setattr(mod, "existing_log_root_for", lambda label: fake_log_root)
    monkeypatch.setattr(mod, "final_out_dir_for", lambda label: final_out_dir)
    monkeypatch.setattr(mod.rsss, "PARAMS", TINY_PARAMS)

    got_seed, ok, mismatches, elapsed = mod.run_and_probe_one_seed(label, seed, None, generations, TINY_PARAMS["tau"])
    assert not ok
    assert any("agent=0 k_out" in m for m in mismatches)
    assert not final_out_dir.exists()


def test_run_and_probe_one_seed_detects_mismatch_from_wrong_tau(tmp_path, monkeypatch):
    """Regression test for the actual condition-D bug (2026-12-04): the
    replay must use the SAME tau as the original run, not
    run_scent_spatial_sweep_n1000.PARAMS["tau"]'s own CLI default (1.0,
    which every real M2/M2-low run overrides via --tau 0.033333).
    Replaying with the wrong tau must be caught as a MISMATCH, not
    silently accepted."""
    seed, generations, label = 0, 15, "scent"
    reference_params = dict(TINY_PARAMS, tau=0.2)
    chunk_stats, genomes, *_ = run_coupled_evolution_scent(
        seed=seed, generations=generations, start_generation=0,
        movement="scent", p_move=None, consider_move_prob=None,
        return_state=True, **reference_params,
    )
    last = chunk_stats[-1]
    fake_log_root = tmp_path / "existing"
    log_path = fake_log_root / f"seed_{seed}_individual_log.csv.gz"
    write_fake_individual_log_gz(log_path, last.generation, last)

    final_out_dir = tmp_path / "final"
    monkeypatch.setattr(mod, "existing_log_root_for", lambda label: fake_log_root)
    monkeypatch.setattr(mod, "final_out_dir_for", lambda label: final_out_dir)
    monkeypatch.setattr(mod.rsss, "PARAMS", TINY_PARAMS)  # tau=1.0 (the wrong default)

    got_seed, ok, mismatches, elapsed = mod.run_and_probe_one_seed(label, seed, None, generations, tau=1.0)
    assert not ok
    assert mismatches
    assert not final_out_dir.exists()

    # using the correct tau (0.2, matching the reference run) must verify cleanly
    got_seed, ok, mismatches, elapsed = mod.run_and_probe_one_seed(label, seed, None, generations, tau=0.2)
    assert ok, mismatches
