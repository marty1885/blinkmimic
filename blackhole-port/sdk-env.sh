# Sourced by run.sh for a standalone tt-metal build.
sdk_python=${BLINKMIMIC_PYTHON:-"$metal_root/.venv/bin/python"}
if [[ ! -x "$sdk_python" || ! -f "$metal_root/build/lib/libtt_metal.so" ]]; then
    printf 'TT-Metal build or Python environment missing under %s\n' "$metal_root" >&2
    exit 1
fi
export TT_METAL_HOME="$metal_root" TT_METAL_RUNTIME_ROOT="$metal_root"
export TT_METAL_ARCH_NAME=blackhole ARCH_NAME=blackhole PYTHONNOUSERSITE=1
export LD_LIBRARY_PATH="$metal_root/build/lib"
export PYTHONPATH="$metal_root/ttnn:$metal_root/tt-train/sources/ttml:$metal_root/build/tt-train/sources/ttml"
