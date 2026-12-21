"""Read individual iteration timings, excluding startup and final checkpoint writes."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median, quantiles


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", type=Path, nargs="+")
    p.add_argument("--skip", type=int, default=10)
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    out = {}
    for run in args.runs:
        with (run / "phase_profile.csv").open() as input_file:
            rows = [{key: float(value) for key, value in row.items()} for row in csv.DictReader(input_file)]
        sample = rows[args.skip:-1 if args.limit is None else args.skip + args.limit]
        phase = {name: mean(r[name] for r in sample) for name in (
            "collect_ms", "physics_ms", "wm_ms", "actor_ms", "critic_ms", "mlp_forward_ms", "mlp_backward_ms",
        )}
        millis = [row["iteration_ms"] for row in sample]
        out[run.name] = {
            "iterations": len(sample),
            "median_ms": median(millis),
            "p90_ms": quantiles(millis, n=10, method="inclusive")[-1],
            "mean_ms": mean(millis),
            "transitions_per_second": 1000 * sum(row["sim_transitions"] for row in sample) / sum(millis),
            "mean_phases_ms": phase,
        }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
