"""Render the best evaluated checkpoint's locomotion, non-locomotion and median clip."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess

ROOT = Path("logs/bh-real")
RUNNER = "blackhole-port/run.sh"


def run(argv, env=None):
    subprocess.run(argv, check=True, env=env)


def select(evaluations):
    records = [
        (Path(ckpt), metrics)
        for p in evaluations
        for ckpt, metrics in json.loads(p.read_text()).items()
    ]
    checkpoint, metrics = max(records, key=lambda rec: rec[1]["norm_return"])
    return checkpoint, metrics


def choose_clips(metrics):
    ret = metrics["return_by_clip"]
    walk = [name for name in ret if name.startswith(("walk", "run", "sprint"))]
    expressive = [name for name in ret if name not in walk]
    clips = [max(walk, key=ret.get), max(expressive, key=ret.get)]
    remaining = sorted(set(ret) - set(clips), key=ret.get)
    clips.append(remaining[len(remaining) // 2])
    return clips


def main():
    if (ROOT / ".hold-render").exists():
        raise SystemExit(75)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", default=ROOT / "video", type=Path)
    p.add_argument("--backend", choices=["torch", "blackhole"], default="blackhole")
    p.add_argument("--seconds", default=12, type=float)
    p.add_argument("--evaluations", nargs="*", type=Path)
    args = p.parse_args()
    ev = args.evaluations or sorted(ROOT.glob("eval-[0-9]*.json"))
    ckpt, metrics = select(ev)
    selected = choose_clips(metrics)
    args.output.mkdir(parents=True, exist_ok=True)
    clips = args.output / "motions"
    clips.mkdir(exist_ok=True)
    for clip in selected:
        src = Path("data/lafan1_full") / f"{clip}.csv"
        target = clips / src.name
        if not target.exists():
            shutil.copyfile(src, target)
    traj = args.output / "rollouts.npz"
    env = dict(os.environ, OMP_NUM_THREADS="2", BLINKMIMIC_SIM_THREADS="2")
    run([RUNNER, "-m", "blinkmimic.evaluate", "--mlp_backend", args.backend, "--run_dir", str(ckpt.parent),
         "--ckpt", str(ckpt), "--motion_dir", str(clips), "--record", str(traj), "--record_seconds", str(args.seconds)], env)
    text = {"checkpoint": str(ckpt), "full_evaluation": metrics, "video_clips": selected,
            "seconds_per_clip": args.seconds, "inference_backend": args.backend, "reference_ghost": "world coordinates"}
    (args.output / "selection.json").write_text(json.dumps(text, indent=2) + "\n")
    env.update(MUJOCO_GL="egl", LIBGL_ALWAYS_SOFTWARE="1")
    rendered = args.output / "blinkmimic-policy.mp4"
    run([RUNNER, "tools/render.py", str(traj), str(rendered), "--clips", *selected,
         "--seconds", str(args.seconds), "--fps", "25", "--width", "768", "--height", "432",
         "--title", f"Blackhole BF16 | {ckpt.stem}", "--simulator-label", "native MuJoCo", "--distance", "2.8", "--global_ghost"], env)
    run(["ffprobe", "-v", "error", "-show_entries", "stream=width,height,nb_frames,duration",
         "-of", "json", str(rendered)])


if __name__ == "__main__":
    main()
