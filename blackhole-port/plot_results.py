"""Plot accuracy and completion from the full-clip checkpoint evaluations."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics", type=Path)
    parser.add_argument("output", type=Path)
    ns = parser.parse_args()
    data = sorted(json.loads(ns.metrics.read_text()), key=lambda r: r["iteration"])
    steps = [r["iteration"] for r in data]
    colors = ("#1464ad", "#02866e", "#b04a30")

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#858e99", "axes.titleweight": "bold"})
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.9), layout="constrained")
    fig.suptitle("BlinkMimic on Blackhole • deterministic G1 evaluation on 40 LAFAN1 clips", fontsize=13)
    for ax, key, label, color in zip(
        axes, ("norm_return", "completed", "body_pos_cm"),
        ("Normalized return", "Clips completed", "RMS body-position error (cm)"), colors, strict=True,
    ):
        values = [r[key] if key != "completed" else 40 - r["n_failed"] for r in data]
        ax.plot(steps, values, color=color, marker="o", linewidth=2.2, markersize=4)
        ax.set(title=label, xlabel="Training updates")
        ax.grid(axis="y", color="#e0e5e9", linewidth=0.8)
        ax.set_xlim(left=-20)
        if key == "norm_return":
            ax.axhline(0.82, color="#616b73", ls="--", lw=1, label="Published return target")
            ax.legend(frameon=False, loc="lower right", fontsize=8)
            ax.set_ylim(0.0, max(0.91, max(values) + 0.05))
        elif key == "completed":
            ax.set_ylim(0, 42)
        else:
            ax.set_ylim(bottom=0)
    fig.savefig(ns.output, dpi=180)


if __name__ == "__main__":
    main()
