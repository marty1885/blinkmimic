"""Summarize paired Torch and Blackhole training runs."""

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, median


def load_run(path):
    with (path / "train_log.csv").open() as f:
        rows = [{key: float(value) for key, value in row.items()} for row in csv.DictReader(f)]
    if not rows or any(not math.isfinite(v) for row in rows for v in row.values()):
        raise ValueError(f"Missing or nonfinite training values for {path}")
    eval_log = (path / "eval.log").read_text()
    payload = eval_log[eval_log.index('{\n "norm_return"'):]
    metrics = json.JSONDecoder().raw_decode(payload)[0]
    return rows, metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("torch", type=Path)
    parser.add_argument("blackhole", type=Path)
    args = parser.parse_args()
    torch_rows, torch_eval = load_run(args.torch)
    bh_rows, bh_eval = load_run(args.blackhole)
    if [r["sim_steps"] for r in torch_rows] != [r["sim_steps"] for r in bh_rows]:
        raise ValueError("Runs have different simulation budgets")
    n = len(torch_rows) // 4
    print(f"Iterations {len(torch_rows)}, transitions {int(torch_rows[-1]['sim_steps'])}")
    print("| Metric | Torch BF16 | Blackhole BF16 |")
    print("| --- | ---: | ---: |")
    for k in ("wm_loss", "pi_loss", "v_loss", "imag_rew", "sim_rew"):
        for start, label in ((True, "first"), (False, "last")):
            a = torch_rows[:n] if start else torch_rows[-n:]
            b = bh_rows[:n] if start else bh_rows[-n:]
            print(f"| {k}, {label} {n} | {mean(r[k] for r in a):.5f} | {mean(r[k] for r in b):.5f} |")
    print(f"| Median updates/s, last {n} | "
          f"{median(r['it_per_s'] for r in torch_rows[-n:]):.3f} | "
          f"{median(r['it_per_s'] for r in bh_rows[-n:]):.3f} |")
    print(f"| Evaluation normalized return | {torch_eval['norm_return']:.6f} | {bh_eval['norm_return']:.6f} |")
    print(f"| Evaluation failures | {torch_eval['n_failed']} | {bh_eval['n_failed']} |")


if __name__ == "__main__":
    main()
