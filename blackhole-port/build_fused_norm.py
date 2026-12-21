"""Build the small LayerNorm binding against the currently selected TT-Metal SDK."""

import argparse
import os
from pathlib import Path
import shlex
import subprocess
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    metal_root = os.environ.get("BLINKMIMIC_METAL_ROOT")
    parser.add_argument("--metal-root", default=metal_root, required=not metal_root,
                        help="tt-metal checkout (defaults to BLINKMIMIC_METAL_ROOT)")
    args = parser.parse_args()
    build = (Path(args.metal_root).expanduser() / "build").resolve()
    target = "tt-train/sources/ttml/CMakeFiles/_ttml.dir/nanobind/nb_ops.cpp.o"
    result = subprocess.check_output(["ninja", "-C", str(build), "-t", "commands", target], text=True)
    flags = shlex.split(result.splitlines()[-1])
    assert flags[-2] == "-c" and flags[-1].endswith("/nb_ops.cpp")
    source = Path(__file__).with_name("fused_norm.cpp").resolve()
    output = Path("src/blinkmimic/_blinkmimic_norm.abi3.so").resolve()
    ttml = build / "tt-train/sources/ttml"
    libttml = ttml / "_ttml.abi3.so"
    symbols = subprocess.check_output(["nm", "--dynamic", "--defined-only", str(libttml)], text=True)
    optional_flags = ["-DBLINKMIMIC_TTML_GRADIENT_BATCH"] if "backward_with_gradient_batches" in symbols else []
    reader = (build.parent / "ttnn/cpp/ttnn/operations/matmul/device/kernels/dataflow"
              / "reader_bmm_tile_layout_in0_sender_padding_metal2.cpp")
    if reader.exists() and "BLINKMIMIC_SEGMENTED_HISTORY" in reader.read_text():
        optional_flags.append("-DBLINKMIMIC_SEGMENTED_HISTORY")
    with tempfile.TemporaryDirectory(prefix=".blinkmimic-norm-", dir=output.parent) as temp:
        obj = Path(temp) / "fused_norm.o"
        library = Path(temp) / output.name
        compiler = flags[0]
        skip = {"-MT", "-MF", "-o", "-c"}
        common = []
        it = iter(flags[1:])
        for item in it:
            if item in skip:
                next(it)
            elif item != "-MD":
                common.append(item)
        subprocess.run([compiler, *common, *optional_flags, "-o", str(obj), "-c", str(source)], cwd=build, check=True)
        subprocess.run([
            compiler, "-shared", str(obj), str(build / "ttnn/libnanobind-static-abi3.a"), str(libttml),
            "-Wl,-rpath," + str(ttml), "-Wl,-rpath," + str(build / "lib"),
            "-o", str(library),
        ], cwd=build, check=True)
        library.replace(output)
    print(output)


if __name__ == "__main__":
    main()
