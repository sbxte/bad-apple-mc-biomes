#!/usr/bin/env bash
# Time a few frames of the masked rotation sweep under cgroup resource limits and
# extrapolate to the full 6,572-frame video. Safe for old hardware: low priority,
# capped CPU share, capped memory, and temperature readout before/after.
#
# Usage: scripts/homelab_bench.sh [-t THREADS] [-q CPU_PERCENT] [-m MEM] [-n FRAMES] [-s STEP_DEG]
#   -t  worker threads            (default: all logical CPUs)
#   -q  total CPU quota, percent of ONE core, like systemd CPUQuota
#       (default: 50% of all CPUs, e.g. 200 on a 4-thread machine)
#   -m  memory cap                (default: 3G)
#   -n  frames to time            (default: 4)
#   -s  rotation step in degrees  (default: 15; 5 is ~3x slower)
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
NCPU=$(nproc)
THREADS=$NCPU
QUOTA=$((NCPU * 50))
MEM=3G
FRAMES=4
STEP=15
while getopts "t:q:m:n:s:h" o; do
  case $o in
    t) THREADS=$OPTARG ;; q) QUOTA=$OPTARG ;; m) MEM=$OPTARG ;;
    n) FRAMES=$OPTARG ;; s) STEP=$OPTARG ;;
    *) sed -n '2,12p' "$0"; exit 0 ;;
  esac
done

for f in data/maps/ids_NEWEST_seed1_s4_n2048.npy data/frames/badapple_64x48.npy data/eval_frames.json; do
  [ -f "$ROOT/$f" ] || { echo "missing $f (copy the data bundle into the repo root first)" >&2; exit 1; }
done

BIN="$ROOT/rust_core/target/release/badapple-mc"
if [ ! -x "$BIN" ]; then
  echo "[build] cargo build --release (native CPU target)"
  (cd "$ROOT/rust_core" && nice -n 19 cargo build --release)
fi

max_temp() {  # highest thermal zone reading in degrees C, or "n/a"
  local m=0 t
  for z in /sys/class/thermal/thermal_zone*/temp; do
    [ -r "$z" ] || continue
    t=$(( $(cat "$z") / 1000 )); [ "$t" -gt "$m" ] && m=$t
  done
  [ "$m" -gt 0 ] && echo "${m}C" || echo "n/a"
}

echo "CPU:     $(lscpu | sed -n 's/^Model name:[[:space:]]*//p')  ($NCPU logical CPUs)"
echo "Limits:  threads=$THREADS  CPUQuota=${QUOTA}%  MemoryMax=$MEM  nice=19"
echo "Test:    sweep step=${STEP} deg, $FRAMES frames"
echo "Temp before: $(max_temp)"

LIMIT=()
if command -v systemd-run >/dev/null && systemd-run --user --scope -q true 2>/dev/null; then
  LIMIT=(systemd-run --user --scope -q -p "CPUQuota=${QUOTA}%" -p "MemoryMax=$MEM" -p CPUWeight=20)
else
  echo "warning: systemd user scopes unavailable; running with nice only (no cgroup caps)" >&2
fi

cd "$ROOT/rust_core"
OUT=$("${LIMIT[@]}" nice -n 19 "$BIN" sweep --step-deg "$STEP" --n-frames "$FRAMES" --threads "$THREADS" 2>&1)
echo "$OUT"
echo "Temp after:  $(max_temp)"

MS=$(printf '%s\n' "$OUT" | sed -n 's/.* \([0-9.]*\) ms\/frame.*/\1/p' | tail -1)
[ -n "$MS" ] || { echo "could not parse ms/frame" >&2; exit 1; }
awk -v ms="$MS" -v step="$STEP" 'BEGIN{
  n=6572; s=ms*n/1000;
  printf "\nExtrapolation (linear, frames are independent): %.0f ms/frame x %d frames = %.1f min (%.2f h)\n", ms, n, s/60, s/3600;
  printf "Caveat: run >= 5 min (-n larger) to see thermal throttling; temps above ~85C: stop.\n"
}'
