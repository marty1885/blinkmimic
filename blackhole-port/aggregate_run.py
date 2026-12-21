"""Collect the BlinkMimic run measurements into a small, portable JSON artifact."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median, quantiles


def csv_data(path):
    with path.open() as f:
        return [{key: float(v) for key, v in row.items()} for row in csv.DictReader(f)]


def performance(root):
    result = {}
    for path in sorted(root.glob("bench-*/phase_profile.csv")):
        data = csv_data(path)
        sample = data[10:-1]
        if len(sample) < 8:
            continue
        phase_names = ("collect_ms", "physics_ms", "wm_ms", "actor_ms", "critic_ms", "optimizer_ms",
                       "mlp_forward_ms", "mlp_backward_ms", "mlp_forward_calls", "mlp_backward_calls")
        times = [r["iteration_ms"] for r in sample]
        result[path.parent.name] = {
            "iteration_count": len(data),
            "measured_iterations": [int(sample[0]["iteration"]), int(sample[-1]["iteration"])],
            "median_iteration_ms": median(times),
            "mean_iteration_ms": mean(times),
            "p90_iteration_ms": quantiles(times, n=10, method="inclusive")[-1],
            "transitions_per_second": 1000.0 * sum(r["sim_transitions"] for r in sample) / sum(times),
            "phase_means_ms": {k: mean(r[k] for r in sample) for k in phase_names if k in sample[0]},
            "args": json.loads((path.parent / "args.json").read_text()),
        }
    return result


def evaluations(root, by_update):
    data = []
    for path in [root / "eval-reference.json", *sorted(root.glob("eval-[0-9]*.json"))]:
        if not path.is_file():
            continue
        [(checkpoint, metrics)] = json.loads(path.read_text()).items()
        step = int(path.stem.split("-")[-1]) if path.stem != "eval-reference" else 0
        data.append({"checkpoint": checkpoint, "iteration": step,
                     "train_minutes": by_update[step]["wall_h"] * 60.0 if step else 0.0, **metrics})
    return data


def json_lines(path):
    return [json.loads(line) for line in path.read_text(errors="replace").splitlines() if line.startswith("{")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root = args.directory
    rows = csv_data(root / "full-40/train_log.csv")
    rows_by_step = {int(r["iteration"]): r for r in rows}
    evo = evaluations(root, rows_by_step)
    phases = csv_data(root / "full-40/phase_profile.csv")
    steady = phases[50:-1]
    extras = {}
    for name in ("mlp-winner.txt", "chosen-flags.txt"):
        if (root / name).is_file():
            extras[name.partition(".")[0]] = (root / name).read_text().strip().splitlines()
    tested = {
        path.stem: json_lines(path) for pattern in ("mlp-*.log", "accum-*.log", "muon-check.log", "reuse-*.log")
        for path in sorted(root.glob(pattern))
    }
    data = {
        "full_run": {
            "final": rows[-1],
            "steady_median_update_ms": median(r["iteration_ms"] for r in steady),
            "steady_transitions_per_second": 1000.0 * sum(r["sim_transitions"] for r in steady)
            / sum(r["iteration_ms"] for r in steady),
            "logged_nonfinite_updates": int(max(r.get("nonfinite", 0) for r in rows)),
            "args": json.loads((root / "full-40/args.json").read_text()),
        },
        "evaluations": evo,
        "performance": performance(root),
        "correctness_tests": tested,
        "selection": extras,
        "statuses": {p.stem: p.read_text().strip() for p in sorted(root.glob("*.exit"))},
    }
    final_device = root / "eval-best-on-blackhole.json"
    if final_device.is_file():
        data["device_evaluation"] = json.loads(final_device.read_text())
    for name in ("video", "video-eager"):
        selection = root / name / "selection.json"
        if selection.is_file():
            data["video_selection"] = json.loads(selection.read_text())
            break
    args.output.write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
