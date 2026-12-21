#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
run_name=${1:?Supply a run name}
motion_dir=${2:?Supply the motion directory}
updates=${3:?Supply the number of updates}
shift 3
if [[ ! -s src/blinkmimic/_blinkmimic_norm.abi3.so ]]; then
    python3 blackhole-port/build_fused_norm.py
fi
export BLINKMIMIC_MLP_EXECUTION=device-layout
export BLINKMIMIC_FUSED_NORM=1
export BLINKMIMIC_SIM_THREADS=${BLINKMIMIC_SIM_THREADS:-6}
exec blackhole-port/train-real.sh blackhole "$run_name" "$motion_dir" "$updates" \
    --num_envs 512 --batch_goal_encoding --device_grad_accum --device_muon --device_critic_mse "$@"
