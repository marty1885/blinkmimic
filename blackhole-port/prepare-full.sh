#!/usr/bin/env bash
# Fetch all 40 G1-retargeted LAFAN1 clips with size and git blob verification.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
blackhole-port/prepare.sh
primary=${BLINKMIMIC_HF_ENDPOINT:-https://huggingface.co}
fallback=${BLINKMIMIC_HF_FALLBACK:-https://hf-mirror.com}
dataset=lvhaidong/LAFAN1_Retargeting_Dataset
revision=ce1572906efe6157840e8474d5a0d7aa87481e74
export primary fallback dataset revision
mkdir -p data/lafan1_full
listing=$(mktemp)
trap 'rm -f "$listing"' EXIT
if ! curl -fsSL --retry 2 --retry-all-errors --max-time 30 \
    "$primary/api/datasets/$dataset/tree/$revision/g1" -o "$listing"; then
    curl -fsSL --retry 2 --retry-all-errors --max-time 30 \
        "$fallback/api/datasets/$dataset/tree/$revision/g1" -o "$listing"
fi
python3 - "$listing" <<'PY' |
import json
import sys
with open(sys.argv[1]) as f:
    files = [entry for entry in json.load(f) if entry["type"] == "file" and entry["path"].endswith(".csv")]
if len(files) != 40:
    raise RuntimeError(f"Expected 40 G1 motion clips, found {len(files)}")
for file in files:
    print(file["path"], file["size"], file["oid"])
PY
xargs -P 4 -n 3 bash -c '
    path=$1 bytes=$2 oid=$3
    name=${path##*/}
    dest="data/lafan1_full/$name"
    if [[ -f "$dest" && $(git hash-object "$dest") == "$oid" ]]; then exit 0; fi
    if [[ -f "data/lafan1_g1/$name" && $(git hash-object "data/lafan1_g1/$name") == "$oid" ]]; then
        cp "data/lafan1_g1/$name" "$dest"
        exit 0
    fi
    for attempt in {1..6}; do
        mirror="$primary"
        if (( attempt % 2 == 0 )); then mirror="$fallback"; fi
        if curl -fsSL --connect-timeout 8 --max-time 95 \
            "$mirror/datasets/$dataset/resolve/$revision/$path" -o "$dest.part" &&
           [[ $(wc -c <"$dest.part") == "$bytes" && $(git hash-object "$dest.part") == "$oid" ]]; then
            mv "$dest.part" "$dest"
            printf "Verified %s\n" "$dest"
            exit 0
        fi
        sleep 2
    done
    printf "Could not verify %s\n" "$path" >&2
    exit 1
' fetch
