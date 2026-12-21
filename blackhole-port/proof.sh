#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
backend=${1:?Supply torch or blackhole}
case "$backend" in
    torch|blackhole) ;;
    *) echo "Expected torch or blackhole" >&2; exit 2 ;;
esac
steps=${2:-40}
run_dir="logs/bh-proof/$backend-${steps}"
if [ -e "$run_dir" ]; then
    echo "Run directory already exists: $run_dir" >&2
    exit 2
fi
mkdir -p "$run_dir"
blackhole-port/run.sh -m blinkmimic.train \
    --mlp_backend "$backend" --seed 0 --iterations "$steps" \
    --num_envs 8 --buffer_steps 128 --warmup_steps 24 --wm_only_iters 0 \
    --wm_batch 32 --pi_batch 32 --wm_batches 1 --wm_window 4 --horizon 6 \
    --critic_epochs 1 --critic_minibatches 2 \
    --wm_hidden 1024,1024,1024 --wm_structured --wm_mirror 0.5 \
    --lr "${BLINKMIMIC_PROOF_LR:-4e-4}" --pi_lr_mult "${BLINKMIMIC_PROOF_PI_LR_MULT:-4}" --wm_opt muon --pi_opt muon --pi_ema 0.995 \
    --pi_ref_skip --contact_reward 0.25 --ref_contact_fix --fail_reset 0.3 --bin_fix \
    --ckpt_every "$((steps / 2))" --ckpt_minutes 0 --log_every 1 --log_dir "$run_dir" \
    2>&1 | tee "$run_dir/console.log"
blackhole-port/run.sh -m blinkmimic.evaluate \
    --mlp_backend torch --run_dir "$run_dir" --ckpt "$run_dir/last.pt" \
    2>&1 | tee "$run_dir/eval.log"
