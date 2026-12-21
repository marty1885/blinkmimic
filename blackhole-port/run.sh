#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
metal_root=${BLINKMIMIC_METAL_ROOT:-"$HOME/tt-metal-rwkv"}
metal_root=$(cd -- "$metal_root" && pwd -P)
if [[ -z ${BLINKMIMIC_PYTHON:-} && -f "$metal_root/rwkv-env.sh" ]]; then
    source "$metal_root/rwkv-env.sh"
    sdk_python=python
else
    source blackhole-port/sdk-env.sh
fi
export PYTHONPATH="$PWD/src:$PWD/.bh-native:$PWD/.bh-deps:$PYTHONPATH"
export MUJOCO_GL=${MUJOCO_GL:-disable}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-4}
if [[ ${BLINKMIMIC_MLP_EXECUTION:-host-layout} == trace ||
      ( ${1:-} == -m && ${2:-} == blinkmimic.resident_train ) ]]; then
    export TT_METAL_TRACE_ALLOC_TRACKING=${TT_METAL_TRACE_ALLOC_TRACKING:-1}
fi
exec "$sdk_python" -u "$@"
