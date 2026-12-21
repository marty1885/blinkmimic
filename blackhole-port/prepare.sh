#!/usr/bin/env bash
# Fetch the pinned G1 assets for the one-clip training proof.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
dataset=lvhaidong/LAFAN1_Retargeting_Dataset
revision=ce1572906efe6157840e8474d5a0d7aa87481e74
unitree_revision=42af0795621533717003885bdcbe1c88266a1ce4
hf=${BLINKMIMIC_HF_ENDPOINT:-https://huggingface.co}
clip=walk1_subject1.csv
urdf=g1_29dof_rev_1_0.urdf
asset_dir=data/g1_description
mkdir -p data/lafan1_g1 "$asset_dir/meshes"
download() {
    local url=$1 destination=$2
    if [[ ! -s "$destination" ]]; then
        curl --fail --location --silent --show-error --retry 3 --retry-all-errors --max-time 90 \
            "$url" -o "$destination.part"
        mv "$destination.part" "$destination"
    fi
}
download "$hf/datasets/$dataset/resolve/$revision/g1/$clip" "data/lafan1_g1/$clip"
download "$hf/datasets/$dataset/resolve/$revision/robot_description/g1/$urdf" "$asset_dir/$urdf"
printf '%s  %s\n' 68c7887438e94f1f3d9ebacd3a8ce59251a22c7b05129a0f5d7cacaedc48c28d "data/lafan1_g1/$clip" |
    sha256sum --check
mapfile -t meshes < <(python3 - "$asset_dir/$urdf" <<'PY'
import sys
import xml.etree.ElementTree as ET
from pathlib import PurePosixPath

print(*sorted({PurePosixPath(m.attrib["filename"]).name for m in ET.parse(sys.argv[1]).iter("mesh")}), sep="\n")
PY
)
for mesh in "${meshes[@]}"; do
    download "https://raw.githubusercontent.com/unitreerobotics/unitree_ros/$unitree_revision/robots/g1_description/meshes/$mesh" \
        "$asset_dir/meshes/$mesh"
done
blackhole-port/run.sh tools/urdf_to_mjcf.py
