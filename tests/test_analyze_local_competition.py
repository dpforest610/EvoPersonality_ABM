import importlib.util
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
sys.path.insert(0, str(REPO_ROOT))

_sweep_spec = importlib.util.spec_from_file_location("run_local_placement_sweep", SCRIPTS_DIR / "run_local_placement_sweep.py")
sweep_mod = importlib.util.module_from_spec(_sweep_spec)
sys.modules["run_local_placement_sweep"] = sweep_mod
_sweep_spec.loader.exec_module(sweep_mod)

_mod_spec = importlib.util.spec_from_file_location("analyze_local_competition", SCRIPTS_DIR / "analyze_local_competition.py")
mod = importlib.util.module_from_spec(_mod_spec)
sys.modules["analyze_local_competition"] = mod
_mod_spec.loader.exec_module(mod)

from evopersonality_abm.spatial import local_competition_candidate_pools  # noqa: E402

TINY_K = 4
TINY_SEEDS = [0, 1, 2]
TINY_MIN_GEN = 2


def test_ring_candidate_pools_matches_simulation_helper():
    """analyze_local_competition.ring_candidate_pools (analysis-side,
    reads agent_index from a CSV) must agree exactly with
    evopersonality_abm.spatial.local_competition_candidate_pools
    (simulation-side) -- same geometry, independently re-derived."""
    population_size, k = 20, 6
    assert mod.ring_candidate_pools(population_size, k) == local_competition_candidate_pools(population_size, k)


def test_expected_offspring_counts_sum_to_population_size():
    """Each seat contributes exactly 1 unit of expected offspring,
    distributed among its m+1 candidates proportional to payoff -- so
    summed over all rows, the total must equal population_size exactly
    (every seat's weight is fully allocated across its own candidates)."""
    population_size, k = 12, 4
    agent_index = list(range(population_size))
    payoff = [1.0 + 0.1 * i for i in range(population_size)]
    e = mod.expected_offspring_counts(agent_index, payoff, k)
    assert len(e) == population_size
    assert abs(sum(e) - population_size) < 1e-9


def make_tiny_condition(out_dir: Path, competition: str, placement: str, n_seeds: int, pop: int, generations: int):
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"k{TINY_K}").mkdir(parents=True, exist_ok=True)
    tiny_params = dict(sweep_mod.PARAMS)
    tiny_params["population_size"] = pop
    tiny_params["rounds_per_duel"] = 10
    original_params = sweep_mod.PARAMS
    sweep_mod.PARAMS = tiny_params
    try:
        for seed in range(n_seeds):
            k, s, agg_rows, individual_rows, _elapsed, _n_chunks = sweep_mod.run_one_seed_chunked(
                TINY_K, seed, generations, generations, str(out_dir), placement, False, competition,
            )
            sweep_mod.write_agg_csv(sweep_mod.agg_path_for(out_dir, TINY_K, seed), agg_rows)
            sweep_mod.write_individual_csv(sweep_mod.individual_path_for(out_dir, TINY_K, seed), individual_rows)
    finally:
        sweep_mod.PARAMS = original_params


def test_end_to_end_main_runs_and_reports_without_crashing(tmp_path, monkeypatch, capsys):
    local_competition_dir = tmp_path / "local_competition"
    existing_local_dir = tmp_path / "existing_local"
    existing_shuffle_dir = tmp_path / "existing_shuffle"

    generations, pop = 5, 10
    make_tiny_condition(local_competition_dir, "local", "local", len(TINY_SEEDS), pop, generations)
    make_tiny_condition(existing_local_dir, "global", "local", len(TINY_SEEDS), pop, generations)
    make_tiny_condition(existing_shuffle_dir, "global", "shuffle", len(TINY_SEEDS), pop, generations)

    monkeypatch.setattr(mod, "LOCAL_COMPETITION_ROOT", local_competition_dir)
    monkeypatch.setattr(mod, "EXISTING_LOCAL_ROOT", existing_local_dir)
    monkeypatch.setattr(mod, "EXISTING_SHUFFLE_ROOT", existing_shuffle_dir)
    monkeypatch.setattr(mod, "K", TINY_K)
    monkeypatch.setattr(mod, "SEEDS", TINY_SEEDS)
    monkeypatch.setattr(mod, "STEADY_STATE_MIN_GEN", TINY_MIN_GEN)

    mod.main()

    out = capsys.readouterr().out
    assert "Not yet complete" not in out
    assert "PRIMARY judgment" in out
    assert "mean_k_out" in out
    assert "beta_ctx_kout" in out
    assert "差があると言える" in out or "差があるとは言えない" in out


def test_main_reports_missing_when_incomplete(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(mod, "LOCAL_COMPETITION_ROOT", tmp_path / "nonexistent")
    monkeypatch.setattr(mod, "EXISTING_LOCAL_ROOT", tmp_path / "nonexistent2")
    monkeypatch.setattr(mod, "EXISTING_SHUFFLE_ROOT", tmp_path / "nonexistent3")
    monkeypatch.setattr(mod, "K", TINY_K)
    monkeypatch.setattr(mod, "SEEDS", TINY_SEEDS)

    mod.main()
    out = capsys.readouterr().out
    assert "Not yet complete" in out
