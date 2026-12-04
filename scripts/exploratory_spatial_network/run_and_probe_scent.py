"""Reproducibility check + full 5000-gen replay + final-population probe
for condition D (2D N=1000 scent model, M2/M2-low) of
docs/SPATIAL_NETWORK_PREDICTIONS.md -- same shape as
scripts/exploratory_spatial_network/run_and_probe_ring.py, adapted for
scripts/run_scent_spatial_sweep_n1000.py's model (population=1000, grid
41x41, movement="scent").

For each requested seed, this script:

  1. Re-runs the EXACT same deterministic simulation (same seed/movement/
     consider_move_prob/model params as run_scent_spatial_sweep_n1000.py)
     from generation 0 to 5000, entirely in-memory (no chunking, no
     checkpoints -- one run_coupled_evolution_scent(..., return_state=True)
     call).
  2. At the last generation that exists in the ALREADY-COMMITTED
     individual_log.csv.gz for this (movement, consider_move_prob, seed)
     -- normally 4900 -- compares k_out/k_self/memory_depth per
     agent_index against this fresh replay's own stats at that same
     generation. Any mismatch is reported and that seed is SKIPPED (not
     probed).
  3. If verification passes, probes the replay's final population (the
     genomes returned after exactly 5000 reproductions) against the 6
     fixed opponents + SELF/POP, reusing
     run_coupling_markov_pilot.run_probes_for_age (same probe parameters
     as condition A's production run and the B/C driver: probe_repeats=30,
     probe_rounds=100, free_rounds=20, probe_noise_std=0.05).

This script only READS the existing production individual_log.csv.gz
files under scripts/output/scent_spatial_sweep_n1000/ -- it never writes
there. All of its own output goes to a separate, gitignored
scripts/output/exploratory_spatial_network/ directory.

Usage (M2 then M2-low, one seed range each -- see
docs/exploratory_spatial_network/MAC_RUNBOOK_D.md for the full
copy-pasteable Mac commands):

    venv/bin/python scripts/exploratory_spatial_network/run_and_probe_scent.py \\
        --label scent --seeds 0,1 --workers 2
    venv/bin/python scripts/exploratory_spatial_network/run_and_probe_scent.py \\
        --label scent_low --consider-move-prob 0.1 --seeds 0,1 --workers 2
"""

import argparse
import csv
import gzip
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from evopersonality_abm.scent_spatial import run_coupled_evolution_scent  # noqa: E402
import run_scent_spatial_sweep_n1000 as rsss  # noqa: E402
import run_coupling_markov_pilot as rcmp  # noqa: E402

OUT_DIR = Path("scripts/output/exploratory_spatial_network")
TOLERANCE = 5e-7

PROBE_REPEATS = 30
PROBE_ROUNDS = 100
FREE_ROUNDS = 20
PROBE_NOISE_STD = 0.05


def existing_log_root_for(label: str) -> Path:
    """label is e.g. "scent" (M2) or "scent_low" (M2-low) -- matches
    run_scent_spatial_sweep_n1000.py's own out_root_for("scent", "" or "_low"),
    which splits on the trailing "_low" suffix."""
    movement = "scent"
    suffix = "_low" if label.endswith("_low") else ""
    return rsss.out_root_for(movement, suffix)


def final_out_dir_for(label: str) -> Path:
    return OUT_DIR / f"{label}_n1000"


def parse_seeds(spec: str) -> List[int]:
    seeds: List[int] = []
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            lo, hi = part.split("-")
            seeds.extend(range(int(lo), int(hi) + 1))
        else:
            seeds.append(int(part))
    return seeds


def read_existing_final_state(log_gz_path: Path) -> Tuple[int, Dict[int, Tuple[float, float, int]]]:
    with gzip.open(log_gz_path, "rt", newline="") as f:
        rows = list(csv.DictReader(f))
    max_gen = max(int(r["generation"]) for r in rows)
    by_agent = {}
    for r in rows:
        if int(r["generation"]) == max_gen:
            by_agent[int(r["agent_index"])] = (
                float(r["k_out"]), float(r["k_self"]), int(r["memory_depth"]),
            )
    return max_gen, by_agent


def verify_seed(label: str, seed: int, chunk_stats) -> Tuple[bool, List[str]]:
    log_path = rsss.individual_gz_path_for(existing_log_root_for(label), seed)
    if not log_path.exists():
        return False, [f"no existing individual_log.csv.gz at {log_path} -- cannot verify"]

    max_gen, existing = read_existing_final_state(log_path)
    fresh = next((s for s in chunk_stats if s.generation == max_gen), None)
    if fresh is None:
        return False, [f"replay has no stats for generation={max_gen} (existing log's last row)"]

    mismatches = []
    for i in sorted(existing):
        exp_k_out, exp_k_self, exp_depth = existing[i]
        got_k_out, got_k_self, got_depth = fresh.k_out[i], fresh.k_self[i], fresh.memory_depths[i]
        if abs(exp_k_out - got_k_out) > TOLERANCE:
            mismatches.append(f"agent={i} k_out: existing={exp_k_out!r} fresh={got_k_out!r}")
        if abs(exp_k_self - got_k_self) > TOLERANCE:
            mismatches.append(f"agent={i} k_self: existing={exp_k_self!r} fresh={got_k_self!r}")
        if exp_depth != got_depth:
            mismatches.append(f"agent={i} memory_depth: existing={exp_depth!r} fresh={got_depth!r}")
        if len(mismatches) >= 20:
            mismatches.append("... (further mismatches suppressed)")
            break
    return len(mismatches) == 0, mismatches


def run_and_probe_one_seed(label: str, seed: int, consider_move_prob, generations: int, tau: float) -> Tuple[int, bool, List[str], float]:
    t0 = time.time()
    model_params = dict(rsss.PARAMS)
    model_params["tau"] = tau  # PARAMS["tau"] is only a CLI default (1.0); every real M2/M2-low
    # run overrides it via --tau 0.033333 (see run_scent_spatial_sweep_n1000.py's own usage
    # docstring and this condition's committed run_metadata.json) -- must be passed explicitly
    # here too, or the replay silently uses the wrong scent-field decay and never reproduces.
    chunk_stats, genomes, _cells, _rng_state, _rng_spatial_state, _parent_of = run_coupled_evolution_scent(
        seed=seed, generations=generations, start_generation=0,
        movement="scent", p_move=None, consider_move_prob=consider_move_prob,
        return_state=True, track_parent_state=True,
        **model_params,
    )

    ok, mismatches = verify_seed(label, seed, chunk_stats)
    if not ok:
        return seed, False, mismatches, time.time() - t0

    out_dir = final_out_dir_for(label)
    out_dir.mkdir(parents=True, exist_ok=True)
    rcmp.run_probes_for_age(
        genomes, generations, seed, out_dir,
        probe_repeats=PROBE_REPEATS, probe_rounds=PROBE_ROUNDS,
        free_rounds=FREE_ROUNDS, probe_noise_std=PROBE_NOISE_STD,
        master_seed=f"spatial_network_{label}_n1000",
    )
    return seed, True, [], time.time() - t0


def already_done(label: str, seed: int, generations: int) -> bool:
    out_dir = final_out_dir_for(label)
    return rcmp.census_path(out_dir, seed, generations).exists()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", choices=["scent", "scent_low"], required=True, help="scent=M2, scent_low=M2-low")
    ap.add_argument("--consider-move-prob", type=float, default=None,
                     help="M2-low's q (0.1 in the committed production run); omit for M2")
    ap.add_argument("--tau", type=float, default=0.033333,
                     help="scent-field decay; the committed M2/M2-low production run used "
                          "0.033333 via an explicit --tau override (run_scent_spatial_sweep_n1000.py's "
                          "own PARAMS default is 1.0, which does NOT match and will fail verification)")
    ap.add_argument("--seeds", type=str, required=True, help='e.g. "0,1" or "0-29"')
    ap.add_argument("--generations", type=int, default=5000)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()

    if a.label == "scent_low" and a.consider_move_prob is None:
        print("warning: --label scent_low but --consider-move-prob not set; this will NOT match "
              "the committed M2-low data (consider_move_prob=0.1) and verification will fail.", flush=True)

    seeds = parse_seeds(a.seeds)
    pending = [s for s in seeds if not already_done(a.label, s, a.generations)]
    skipped = [s for s in seeds if s not in pending]
    if skipped:
        print(f"skipping {len(skipped)} already-probed seed(s): {skipped}", flush=True)
    if not pending:
        print("nothing to do.", flush=True)
        return

    t0 = time.time()
    failures = []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        futures = {
            ex.submit(run_and_probe_one_seed, a.label, seed, a.consider_move_prob, a.generations, a.tau): seed
            for seed in pending
        }
        for fut in as_completed(futures):
            seed, ok, mismatches, elapsed = fut.result()
            if ok:
                print(f"seed={seed} OK (verified + probed), elapsed={elapsed:.0f}s, "
                      f"total={time.time() - t0:.0f}s", flush=True)
            else:
                failures.append((seed, mismatches))
                print(f"seed={seed} MISMATCH -- NOT probed:", flush=True)
                for m in mismatches:
                    print(f"    {m}", flush=True)

    print(f"all requested seeds processed, total elapsed={time.time() - t0:.0f}s", flush=True)
    if failures:
        print(f"\n{len(failures)} seed(s) FAILED reproducibility verification: "
              f"{[s for s, _ in failures]}", flush=True)
        print("STOPPING -- do not proceed to the full run until this is resolved.", flush=True)
        sys.exit(1)
    print("all seeds verified and probed successfully.", flush=True)


if __name__ == "__main__":
    main()
