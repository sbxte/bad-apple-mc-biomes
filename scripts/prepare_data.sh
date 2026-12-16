#!/usr/bin/env bash
# Prepare third-party cubiomes, compiled helpers, vanilla biome maps (seed 1, y=15),
# and preprocessed 64x48 grayscale Bad Apple!! frames into data/.
#
# Usage:
#   ./scripts/prepare_data.sh [path/to/badapple.mp4]

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CUBIOMES_DIR="$ROOT/vendor/cubiomes"
DATA_DIR="$ROOT/data"
VIDEO_PATH="${1:-}"

mkdir -p "$ROOT/vendor" "$DATA_DIR/maps" "$DATA_DIR/frames"

# 1. Clone cubiomes if missing
if [ ! -d "$CUBIOMES_DIR" ]; then
    echo "[1/4] Cloning Cubitect/cubiomes..."
    git clone --depth 1 https://github.com/Cubitect/cubiomes "$CUBIOMES_DIR"
else
    echo "[1/4] Using existing $CUBIOMES_DIR"
fi

# 2. Build genmap and cubiomes_render
echo "[2/4] Compiling genmap and cubiomes_render..."
CUBIOMES_SRCS=$(ls "$CUBIOMES_DIR"/*.c | grep -v 'tests\.c$')

gcc -O3 -march=native -I "$CUBIOMES_DIR" \
    "$ROOT/scripts/genmap.c" $CUBIOMES_SRCS \
    -o "$ROOT/scripts/genmap" -lm

gcc -O3 -march=native -fopenmp -I "$CUBIOMES_DIR" \
    "$ROOT/rust_core/cubiomes_render.c" $CUBIOMES_SRCS \
    -o "$ROOT/rust_core/cubiomes_render" -lm

"$ROOT/scripts/genmap" colors "$DATA_DIR/colors.bin"
"$ROOT/scripts/genmap" tables "$DATA_DIR/tables.bin"

# 3. Generate vanilla biome maps (seed 1, MC_NEWEST, y = 15 at all scales >= 4)
echo "[3/4] Generating biome maps (seed=1, y=15)..."
python3 - "$ROOT" << 'EOF'
import os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

root = Path(sys.argv[1])
genmap = root / "scripts" / "genmap"
maps_dir = root / "data" / "maps"
tmp_dir = maps_dir / "_tmp"
tmp_dir.mkdir(parents=True, exist_ok=True)

specs = [(4, 2048), (16, 2048), (64, 2048), (4, 4096), (16, 4096)]

for scale, n in specs:
    out_npy = maps_dir / f"ids_NEWEST_seed1_s{scale}_n{n}.npy"
    if out_npy.exists():
        print(f"  cached: {out_npy.name}")
        continue

    x0 = z0 = -n // 2
    y = 15  # 1:4 vertical units (sea level Y=60) for all scales >= 4
    strip = 128
    jobs = [(z0 + i, min(strip, n - i)) for i in range(0, n, strip)]

    def run_strip(job):
        zz, sz = job
        bin_path = tmp_dir / f"s{scale}_{n}_{zz}.bin"
        subprocess.check_call([
            str(genmap), "NEWEST", "1", str(x0), str(zz),
            str(n), str(sz), str(scale), str(y), str(bin_path),
        ])
        arr = np.fromfile(bin_path, dtype=np.uint8).reshape(sz, n)
        bin_path.unlink()
        return arr

    with ThreadPoolExecutor(os.cpu_count()) as pool:
        grid = np.concatenate(list(pool.map(run_strip, jobs)), axis=0)

    np.save(out_npy, grid)
    print(f"  generated: {out_npy.name}")

tmp_dir.rmdir()
EOF

# 4. Extract 64x48 grayscale frames from Bad Apple!! video (if provided)
OUT_FRAMES="$DATA_DIR/frames/badapple_64x48.npy"
if [ -f "$OUT_FRAMES" ]; then
    echo "[4/4] Using existing $OUT_FRAMES"
elif [ -n "$VIDEO_PATH" ]; then
    echo "[4/4] Extracting 64x48 grayscale frames from $VIDEO_PATH..."
    python3 - "$VIDEO_PATH" "$OUT_FRAMES" << 'EOF'
import subprocess, sys
import numpy as np

video, out_npy = sys.argv[1], sys.argv[2]
raw = subprocess.check_output([
    "ffmpeg", "-loglevel", "error", "-i", video,
    "-vf", "scale=64:48:flags=area,format=gray",
    "-f", "rawvideo", "-pix_fmt", "gray", "-",
])
frames = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 48, 64)
np.save(out_npy, frames)
print(f"  wrote {out_npy} with shape {frames.shape}")
EOF
else
    echo "[4/4] Skipped frame extraction (pass path/to/badapple.mp4 to generate $OUT_FRAMES)"
fi

echo "Done."
