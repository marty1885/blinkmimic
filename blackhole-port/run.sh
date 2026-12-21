#!/usr/bin/env bash
set -euo pipefail
metal_root=${BLINKMIMIC_METAL_ROOT:?Set BLINKMIMIC_METAL_ROOT to your tt-metal checkout}
metal_root=$(cd -- "$metal_root" && pwd -P)
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
source blackhole-port/sdk-env.sh
export PYTHONPATH="$PWD/src:$PWD/.bh-native:$PWD/.bh-deps:$PYTHONPATH"
export MUJOCO_GL=${MUJOCO_GL:-disable}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-4}
if [[ ${BLINKMIMIC_MLP_EXECUTION:-host-layout} == trace ||
      ( ${1:-} == -m && ${2:-} == blinkmimic.resident_train ) ]]; then
    export TT_METAL_TRACE_ALLOC_TRACKING=${TT_METAL_TRACE_ALLOC_TRACKING:-1}
fi
exec "$sdk_python" -u "$@"
