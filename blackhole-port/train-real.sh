#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
backend=${1:?backend}
run=${2:?run name}
dataset=${3:?motion directory}
iterations=${4:?iteration count}
shift 4
exec blackhole-port/run.sh -m blinkmimic.train \
    --mlp_backend "$backend" --phase_profile --seed 0 --log_dir "logs/bh-real/$run" \
    --motion_dir "$dataset" --iterations "$iterations" \
    --num_envs 128 --buffer_steps 512 --warmup_steps 64 \
    --wm_batch 256 --pi_batch 256 --wm_batches 5 --wm_window 8 --horizon 32 \
    --wm_hidden 1024,1024,1024 --wm_structured --wm_mirror 0.5 --wm_only_iters 0 \
    --lr 4e-4 --pi_lr_mult 4 --lr_decay_ret 0.75 --lr_decay_len 300 --lr_decay_by 1400 \
    --pi_opt muon --wm_opt muon --pi_ema 0.995 --pi_ref_skip \
    --contact_reward 0.25 --ref_contact_fix --fail_reset 0.3 --bin_fix --fused_rot \
    --ckpt_every 100 --ckpt_minutes 0 --ckpt_light --log_every 10 "$@"
