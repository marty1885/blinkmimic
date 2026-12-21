#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
mujoco_root="$(blackhole-port/run.sh -c 'from pathlib import Path; import mujoco; print(Path(mujoco.__file__).parent)')"
mapfile -t libs < <(find "$mujoco_root" -maxdepth 1 -name 'libmujoco.so.*')
if (( ${#libs[@]} != 1 )); then
    printf 'Expected one MuJoCo shared library in %s\n' "$mujoco_root" >&2
    exit 1
fi
artifact="$PWD/src/blinkmimic/_native_batch.so"
temporary="$(mktemp "${artifact}.XXXXXX")"
trap 'rm -f -- "$temporary"' EXIT
"${CXX:-c++}" -std=c++17 -O3 -shared -fPIC -I"$mujoco_root/include" \
    -Wl,-rpath,"$mujoco_root" blackhole-port/native_batch.cpp blackhole-port/native_model_pool.cpp "${libs[0]}" \
    -o "$temporary"
chmod 755 "$temporary"
mv -f -- "$temporary" "$artifact"
