"""Reproducibility check + full 5000-gen replay + final-population probe
for the ring (local-placement / shuffle) spatial model, conditions B and C
of docs/SPATIAL_NETWORK_PREDICTIONS.md.

For each requested seed, this script:

  1. Re-runs the EXACT same deterministic simulation (same seed/k/placement/
     PARAMS as scripts/run_local_placement_sweep.py) from generation 0 to
     5000, entirely in-memory (no chunking, no checkpoints -- a single
     run_coupled_evolution_opponent_count(..., return_state=True) call).
  2. At the last generation that exists in the ALREADY-COMMITTED
     individual_log.csv for this (placement, k, seed) -- normally 4900 --
     compares k_out/k_self/memory_depth per agent_index against this
     fresh replay's own stats at that same generation. Any mismatch is
     reported and that seed is SKIPPED (not probed) -- this is the
     reproducibility gate the user asked to check before committing to
     the full re-run.
  3. If verification passes, probes the replay's final population (the
     genomes returned after exactly 5000 reproductions -- methodologically
     identical to condition A's own "age=5000") against the 6 fixed
     opponents + SELF/POP, reusing run_coupling_markov_pilot.run_probes_for_age
     verbatim (same probe parameters as condition A's production run:
     probe_repeats=30, probe_rounds=100, free_rounds=20,
     probe_noise_std=0.05). This call's own internal write_genotype_census
     already writes the full-genome (Lindgren table included) census as a
     side effect -- no separate "final census" step is needed here.

This script only READS the existing production individual_log.csv files
under scripts/output/local_placement_sweep{,_shuffle_replay}/ -- it never
writes there. All of its own output (census/moves/recovery .csv.gz) goes
to a separate, gitignored scripts/output/exploratory_spatial_network/
directory, so there is no risk of overwriting the production timeseries
data.

Usage (see docs/exploratory_spatial_network/MAC_RUNBOOK.md for the full
copy-pasteable Mac commands):

    venv/bin/python scripts/exploratory_spatial_network/run_and_probe_ring.py \\
        --placement local --k 8 --seeds 0,1

    venv/bin/python scripts/exploratory_spatial_network/run_and_probe_ring.py \\
        --placement shuffle --k 8 --seeds 0-49 --workers 7
"""

import argparse
import csv
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from evopersonality_abm.spatial import run_coupled_evolution_opponent_count  # noqa: E402
import run_local_placement_sweep as rlps  # noqa: E402
import run_coupling_markov_pilot as rcmp  # noqa: E402

OUT_DIR = Path("scripts/output/exploratory_spatial_network")
TOLERANCE = 5e-7  # half the ULP of the committed CSV's 6-decimal rounding

PROBE_REPEATS = 30
PROBE_ROUNDS = 100
FREE_ROUNDS = 20
PROBE_NOISE_STD = 0.05


def out_root_for(placement: str) -> Path:
    return rlps.OUT_ROOT if placement == "local" else rlps.SHUFFLE_OUT_ROOT


def final_out_dir_for(placement: str, k: int) -> Path:
    return OUT_DIR / f"{placement}_k{k}"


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


def read_existing_final_state(log_path: Path) -> Tuple[int, Dict[int, Tuple[float, float, int]]]:
    """Returns (max_logged_generation, {agent_index: (k_out, k_self, memory_depth)})
    for the rows at that generation."""
    with open(log_path, newline="") as f:
        rows = list(csv.DictReader(f))
    max_gen = max(int(r["generation"]) for r in rows)
    by_agent = {}
    for r in rows:
        if int(r["generation"]) == max_gen:
            by_agent[int(r["agent_index"])] = (
                float(r["k_out"]), float(r["k_self"]), int(r["memory_depth"]),
            )
    return max_gen, by_agent


def verify_seed(k: int, seed: int, placement: str, chunk_stats) -> Tuple[bool, List[str]]:
    """Compares chunk_stats (full per-generation stats from a fresh from-
    scratch replay) against the already-committed individual_log.csv at
    its own last logged generation. Returns (ok, mismatch_descriptions)."""
    log_path = rlps.individual_path_for(out_root_for(placement), k, seed)
    if not log_path.exists():
        return False, [f"no existing individual_log.csv at {log_path} -- cannot verify"]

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


def run_and_probe_one_seed(k: int, seed: int, placement: str, generations: int) -> Tuple[int, bool, List[str], float]:
    t0 = time.time()
    chunk_stats, genomes, _rng_state, _rng_ring_state, _parent_of = run_coupled_evolution_opponent_count(
        seed=seed, k=k, generations=generations, start_generation=0,
        placement=placement, return_state=True, track_parent_state=True,
        **rlps.PARAMS,
    )

    ok, mismatches = verify_seed(k, seed, placement, chunk_stats)
    if not ok:
        return seed, False, mismatches, time.time() - t0

    out_dir = final_out_dir_for(placement, k)
    out_dir.mkdir(parents=True, exist_ok=True)
    rcmp.run_probes_for_age(
        genomes, generations, seed, out_dir,
        probe_repeats=PROBE_REPEATS, probe_rounds=PROBE_ROUNDS,
        free_rounds=FREE_ROUNDS, probe_noise_std=PROBE_NOISE_STD,
        master_seed=f"spatial_network_{placement}_k{k}",
    )
    return seed, True, [], time.time() - t0


def already_done(placement: str, k: int, seed: int, generations: int) -> bool:
    out_dir = final_out_dir_for(placement, k)
    return rcmp.census_path(out_dir, seed, generations).exists()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--placement", choices=["local", "shuffle"], required=True)
    p.add_argument("--k", type=int, default=8)
    p.add_argument("--seeds", type=str, required=True, help='e.g. "0,1" or "0-49"')
    p.add_argument("--generations", type=int, default=5000)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()

    seeds = parse_seeds(args.seeds)
    pending = [s for s in seeds if not already_done(args.placement, args.k, s, args.generations)]
    skipped = [s for s in seeds if s not in pending]
    if skipped:
        print(f"skipping {len(skipped)} already-probed seed(s): {skipped}", flush=True)
    if not pending:
        print("nothing to do.", flush=True)
        return

    t0 = time.time()
    failures = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futures = {
            ex.submit(run_and_probe_one_seed, args.k, seed, args.placement, args.generations): seed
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
