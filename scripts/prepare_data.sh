#!/usr/bin/env bash
# Build the workspace, generate the vanilla biome maps (seed 1, Minecraft 1.21, sea
# level) and extract the 64x48 grayscale Bad Apple!! frames into data/.
#
# Usage:
#   ./scripts/prepare_data.sh [path/to/badapple.mp4]
#
# cubiomes is compiled by the cubiomes-sys crate (vendor/cubiomes-sys), so this needs
# only cargo, a C compiler, libclang (for bindgen) and, for the frames, ffmpeg.

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VIDEO_PATH="${1:-}"
cd "$ROOT"

echo "[1/3] Building badapple-mc..."
nice -n 19 cargo build --release
BIN="$ROOT/target/release/badapple-mc"

echo "[2/3] Generating biome maps (seed=1)..."
# scale (blocks per cell) and size (cells per side); each map is centered on block (0, 0)
for spec in "4 2048" "16 2048" "64 2048" "4 4096" "16 4096" "4 8192"; do
    set -- $spec
    out="data/maps/ids_NEWEST_seed1_s$1_n$2.npy"
    if [ -f "$out" ]; then
        echo "  cached: $out"
    else
        nice -n 19 "$BIN" genmap --scale "$1" --size "$2" --out "$out"
    fi
done

OUT_FRAMES="data/frames/badapple_64x48.npy"
if [ -f "$OUT_FRAMES" ]; then
    echo "[3/3] Using existing $OUT_FRAMES"
elif [ -n "$VIDEO_PATH" ]; then
    echo "[3/3] Extracting 64x48 grayscale frames from $VIDEO_PATH..."
    "$BIN" extract-frames --video "$VIDEO_PATH" --out "$OUT_FRAMES"
else
    echo "[3/3] Skipped frame extraction (pass path/to/badapple.mp4 to generate $OUT_FRAMES)"
fi

echo "Done."
