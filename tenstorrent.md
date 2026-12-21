# BlinkMimic on Tenstorrent Blackhole

This guide runs the fastest validated 64-update configuration for one Blackhole chip. The traced resident trainer keeps the world model, policy, critic, gradients, and optimizer state on the device. It uses BF16 matmuls, block-float-8 paths in parts of the recurrent decoder, and FP32 for geometry and other sensitive operations. Native MuJoCo runs the G1 simulation on the CPU in parallel with learner work.

The earlier BF16 hybrid backend runs MLP forward and backward on Blackhole while PyTorch drives training and native MuJoCo runs on the host. The guide uses that backend to create a starting checkpoint, then uses the resident trainer for the benchmark.

## Build TT-Metal

Use an x86-64 Linux host with a working Blackhole driver and firmware, Python 3.12 with development headers, Clang 20, Ninja, and uv. The measured host ran Ubuntu 24.04, an AMD Ryzen 7 9700X, and one visible chip of a P300 with TT-KMD 2.11.0 and firmware bundle 19.12.0. Follow the system setup and build prerequisites at the pinned SDK revision. [TT-Metal installation guide](https://github.com/tenstorrent/tt-metal/blob/56bd0b13df03ad6f3d7b837ef31b016c5b4c21fb/INSTALLING.md)

Set these variables before cloning. Choose new checkout directories on your machine.

| Variable | Value |
| --- | --- |
| `BLINKMIMIC_FORK_URL` | Clone URL of the BlinkMimic fork that hosts the `tentorrent` branch |
| `BLINKMIMIC_SOURCE_DIR` | Absolute path where you want to clone BlinkMimic |
| `BLINKMIMIC_METAL_ROOT` | Absolute path where you want to clone TT-Metal |

```bash
: "${BLINKMIMIC_FORK_URL:?Set the URL of the fork hosting tentorrent}"
: "${BLINKMIMIC_SOURCE_DIR:?Set the destination path for BlinkMimic}"
: "${BLINKMIMIC_METAL_ROOT:?Set the destination path for TT-Metal}"
export BLINKMIMIC_METAL_ROOT
git clone --branch tentorrent --single-branch "$BLINKMIMIC_FORK_URL" "$BLINKMIMIC_SOURCE_DIR"
cd "$BLINKMIMIC_SOURCE_DIR"
blinkmimic_root="$PWD"
git clone https://github.com/tenstorrent/tt-metal.git "$BLINKMIMIC_METAL_ROOT"
(
    cd "$BLINKMIMIC_METAL_ROOT"
    git checkout --detach 56bd0b13df03ad6f3d7b837ef31b016c5b4c21fb
    git submodule update --init --recursive
    git apply --check "$blinkmimic_root"/blackhole-port/tt*.patch
    git apply "$blinkmimic_root"/blackhole-port/tt*.patch
    clang_c=$(command -v clang-20)
    clang_cxx=$(command -v clang++-20)
    python312=$(command -v python3.12)
    ./build_metal.sh --release --build-tt-train \
        --c-compiler-path "$clang_c" --cxx-compiler-path "$clang_cxx"
    uv venv --python "$python312" .venv
    . .venv/bin/activate
    uv pip install --index https://download.pytorch.org/whl/cpu 'torch==2.11.0+cpu'
    uv pip install 'numpy==1.26.4' 'mujoco==3.5.0' 'PyOpenGL==4.0.0' \
        'loguru==0.8.0' packaging pyyaml
)
```

| SDK patch | Purpose |
| --- | --- |
| [ttml-gradient-batches.patch](blackhole-port/ttml-gradient-batches.patch) | Adds the TTML autograd entry point for batched gradient accumulation. |
| [tt-metal-segmented-actor-reader.patch](blackhole-port/tt-metal-segmented-actor-reader.patch) | Adds segmented input handling to the TTNN matmul readers so the actor can project directly from separate history fields. |
| [ttml-layernorm.patch](blackhole-port/ttml-layernorm.patch) | Exposes the LayerNorm epsilon used by the resident trainer and carries over the LayerNorm kernels from the measured SDK worktree. |

The two benchmark-specific optimizations are enabled in [benchmark.sh](blackhole-port/benchmark.sh). The recorded runs used the existing RWKV SDK worktree, which also contained other experimental TTML changes. The three patches apply cleanly to the pinned source. The commands above for building a fresh SDK from that patch set have not been run end to end. Rebuild TTML and the BlinkMimic binding after changing SDK revisions or patches.

## Build the BlinkMimic extensions and fetch the 40 motions

Run the rest of these commands from your BlinkMimic checkout. The launcher uses
the SDK at `BLINKMIMIC_METAL_ROOT` and its `.venv/bin/python` by default. To use
an existing environment instead, set `BLINKMIMIC_PYTHON` to its Python executable
and use that executable for the extension build too. Paths such as
`data/lafan1_full` and `logs/tenstorrent` are relative to the BlinkMimic checkout.

```bash
export TT_VISIBLE_DEVICES=0
export TT_MESH_GRAPH_DESC_PATH="$PWD/blackhole-port/blackhole-1x1.textproto"
blackhole-port/prepare-full.sh
"${BLINKMIMIC_PYTHON:-$BLINKMIMIC_METAL_ROOT/.venv/bin/python}" blackhole-port/build_fused_norm.py
blackhole-port/build-native-batch.sh
blackhole-port/run.sh blackhole-port/check-actor-history-projection.py
blackhole-port/run.sh blackhole-port/check-decoder-tail-adjoint.py
```

The asset script downloads the pinned G1 robot and verifies the 40 retargeted LAFAN1 clips. Set `BLINKMIMIC_HF_ENDPOINT` and `BLINKMIMIC_HF_FALLBACK` if a Hugging Face mirror is needed. The included 1×1 descriptor lets the benchmark use one visible chip on a P300. Set `TT_VISIBLE_DEVICES` to the physical chip you want to expose.

## Create a checkpoint and run

The benchmark starts from a complete G1 training checkpoint containing the world model, live policy, critic, normalizers, and training arguments. It starts with fresh optimizer state. The historical run used the step-3500 `logs/bh-real/full-40/last.pt` with SHA-256 `96de1ba7f9cde99f3ca28f9c5df9546820a6444197521ab4c9e8d5e8805fafeb`. To train your own checkpoint with the same settings, run the first command below. This is a separate training run, and regenerated weights and losses can differ. The historical checkpoint is not distributed with this branch.

```bash
BLINKMIMIC_SIM_THREADS=6 blackhole-port/train-real.sh blackhole full-40 data/lafan1_full 3500 \
    --num_envs 512 --log_every 20 --batch_goal_encoding

mkdir -p logs/tenstorrent
set -o pipefail
blackhole-port/benchmark.sh logs/bh-real/full-40/last.pt \
    2>&1 | tee logs/tenstorrent/benchmark.log
```

For a bring-up run, use `bootstrap-smoke` as the training run name and `1` in place of `3500`. Pass the resulting `logs/bh-real/bootstrap-smoke/last.pt` to the benchmark with `--updates 5`. This one-iteration bootstrap and five-update resident run completed on the test box.

## Expected performance

| Measurement | Result |
| --- | ---: |
| Fastest logged 64-update run, median over updates 3–64 | 382.86 ms/update |
| Re-run using the checked-in launcher and the same starting checkpoint | 385.02 ms/update |
| Steady-state collection, 4,096 environments × 2.5 steps per update | About 26,600–26,700 real transitions/s |
| Total real transitions after 64 updates, including 24 warmup steps | 753,664 |

The benchmark uses 2,048 replay windows per world-model batch, three such batches per update, 1,280 imagination starts, a horizon of 32, and five critic epochs with four minibatches each. Updates 1 and 2 warm and capture traces. The reported wall time includes steady-state simulator and learner work and reflects host CPU throughput as well as accelerator time. This is a continuation throughput benchmark. The original CUDA README reports training time to a policy-quality target.

```bash
python3 - logs/tenstorrent/benchmark.log <<'PY'
import json
import statistics
import sys

with open(sys.argv[1]) as log:
    updates = [json.loads(line) for line in log if line.startswith('{"sim_steps"')]
assert len(updates) == 64, f"Expected 64 updates, got {len(updates)}"
steady = updates[2:]
seconds = statistics.median(update["update_wall_seconds"] for update in steady)
print(f"{1000 * seconds:.2f} ms/update, {4096 * 2.5 / seconds:,.0f} real transitions/s")
print(f'{updates[-1]["real_transitions"]:,} total real transitions')
PY
```
