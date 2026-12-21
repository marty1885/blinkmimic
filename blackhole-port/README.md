# BlinkMimic on Blackhole

See the [Tenstorrent setup and benchmark guide](../tenstorrent.md) for the fastest validated configuration and SDK build instructions.

The port adds BF16 MLP training on one Blackhole chip to BlinkMimic commit `d264658d6c9ce61fb52f9f0f8985a369f3ccc409`. Native MuJoCo runs the G1 simulator on the CPU. The port preserves the PyTorch checkpoint layout and runs the original actor objective, replay sampling, critic targets, and policy EMA.

## Setup

Use the existing QuietBox TT-Metal build at `~/tt-metal-rwkv`, or set `BLINKMIMIC_METAL_ROOT` to an equivalent build with its environment script. Use a separate package directory for MuJoCo and rendering dependencies.

```sh
~/.local/bin/uv pip install --target .bh-native --no-deps 'mujoco==3.5.0' PyOpenGL
blackhole-port/prepare-full.sh
python3 blackhole-port/build_fused_norm.py
```

The asset script pins the motion and robot revisions and verifies each clip against the dataset's Git blob ID. Set `BLINKMIMIC_HF_ENDPOINT` and `BLINKMIMIC_HF_FALLBACK` for different download mirrors.

## TTML-resident training

Run the correctness check, then a short traced run on one Blackhole:

```sh
blackhole-port/run.sh blackhole-port/check-resident.py
BLINKMIMIC_SIM_THREADS=6 blackhole-port/run.sh -m blinkmimic.resident_train \
  --checkpoint logs/bh-real/full-40/last.pt --motion-dir data/lafan1_full \
  --batch 256 --window 8 --horizon 32 --warmup-steps 8 --updates 5 --profile-phases
```

MuJoCo supplies real observations and transitions and consumes a batch of actions each control step. The policy,
world model, critic, their gradients and optimizer state live on device. Reference lookups use a NoC row reader.
The collector and the learning phases share preallocated replay and staging buffers. Policy inference, transition
ingress and normalizer updates, world-model training, and the actor and critic update each have a TTNN trace.
Observation and transition tilization and action untilization run on Blackhole. MLP matmuls use BF16 and analytic
geometry uses FP32. The rotation kernels reuse operand tiles in local circular buffers, and the recurring decoder
keeps compact history rows and projection scratch in L1. The long-lived backward tape stays in DRAM. The recurrent
linears batch their weight-gradient products across time while computing input gradients in recurrence order.

The first update warms programs and the second captures the traces. Compare updates three onward for steady state.
Use `--static-eager` to dispatch those same static graphs eagerly. Use `--no-trace` for the initial eager
resident implementation. The traced and static eager paths use batches aligned to 32 environments.

This entry point supports stateless G1 sensing. It imports weights and normalizers, starts with fresh optimizer
state, and samples batches of environments at a shared replay time.

On one Blackhole at 256 environments, the median steady update is 0.314 s with one world-model batch and two
critic epochs, or about 1,630 real transitions per second. With five world-model batches and five critic epochs,
the median is 0.527 s. Both runs use the 8-step world-model window and 32-step imagined horizon. Each critic
epoch uses one batch.

Pass `--profile-actor-stages` to measure contiguous segments of the actor–critic trace. This adds synchronization
at segment boundaries, so use ordinary replay for throughput measurements. The packed FK and reward layout
uses both tile axes for environment lanes, keeping 32 times as many useful FP32 elements per tile in the bulk
geometry path at this horizon. Set `BLINKMIMIC_PACKED_GEOMETRY=0` to reproduce the narrow-layout comparison.

At batch 256, rewards and bootstrap fell from about 69 ms to 18 ms in the segmented comparison. Policy backward
fell from about 187 ms to 108 ms with packed geometry and the analytic rotation gradient. Normal replay brings
the complete actor–critic phase from 355 ms to 215 ms. The online timings are in
`logs/bh-resident/profile-final-full.log` and `logs/bh-resident/profile-final-heavy.log`.


## Legacy hybrid training and benchmarks

The baseline full run used the original eager BF16 layout path with batched goal encoding and six simulator threads.

```sh
BLINKMIMIC_SIM_THREADS=6 blackhole-port/train-real.sh blackhole full-40 data/lafan1_full 3500 \
  --num_envs 512 --log_every 20 --batch_goal_encoding
```

The tuned entry point selects device-side layout conversion, fused LayerNorm, device gradient accumulation, device Muon orthogonalization, and the combined critic MSE and backward path.

```sh
blackhole-port/train-fast.sh tuned data/lafan1_full 3500
```

Run the matched timing tests in succession on an idle box. The defaults match the full run's MLP batches and imagined horizon.

```sh
OMP_NUM_THREADS=8 BLINKMIMIC_SIM_THREADS=6 \
  blackhole-port/train-real.sh torch cpu-compare data/lafan1_full 45 --num_envs 512 --batch_goal_encoding
blackhole-port/train-fast.sh bh-compare data/lafan1_full 45
python3 blackhole-port/perf_report.py logs/bh-real/cpu-compare logs/bh-real/bh-compare
```

Use `--wm_batch 2048 --pi_batch 2048` for a matched benchmark at the released MLP batch sizes. Run directories contain phase timings, training CSVs, arguments, and checkpoints. Periodic light checkpoints retain the deployed policy. Normal completion saves the world model, live and EMA policies, critic, and optimizer state in `last.pt`.

## Evaluate and render

```sh
BLINKMIMIC_MLP_EXECUTION=device-layout BLINKMIMIC_FUSED_NORM=1 BLINKMIMIC_SIM_THREADS=6 \
  blackhole-port/run.sh blackhole-port/eval-accuracy.py --mlp-backend blackhole \
  --motion-dir data/lafan1_full --survival-json --out logs/bh-real/eval-tuned \
  logs/bh-real/tuned/last.pt

BLINKMIMIC_MLP_EXECUTION=device-layout BLINKMIMIC_FUSED_NORM=1 \
  blackhole-port/run.sh blackhole-port/render-policy.py \
  --evaluations logs/bh-real/eval-tuned.json --output logs/bh-real/tuned-video
```

The evaluator returns full-clip completion, normalized return, survival, body and joint tracking errors, and contact metrics. The video runs the policy on Blackhole and renders the native MuJoCo states with the reference ghost in world coordinates.
