#!/usr/bin/env bash
# Stack 1x1 exact, 2x2 mosaic, and 4x4 mosaic Bad Apple!! videos vertically
# with labeled headers and optional audio track.
#
# Usage:
#   scripts/make_comparison_video.sh <v1x1.mp4> <v2x2.mp4> <v4x4.mp4> <out.mp4> \
#       [--seconds N] [--audio <src.mp4>]
set -euo pipefail

if [ "$#" -lt 4 ]; then
  echo "Usage: $0 <v1x1.mp4> <v2x2.mp4> <v4x4.mp4> <out.mp4> [--seconds N] [--audio <src.mp4>]" >&2
  exit 1
fi

V1="$1"
V2="$2"
V4="$3"
OUT="$4"
shift 4

SECONDS_CAP=""
AUDIO_SRC=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    --seconds)
      SECONDS_CAP="${2:?--seconds requires a value}"
      shift 2
      ;;
    --audio)
      AUDIO_SRC="${2:?--audio requires a path}"
      shift 2
      ;;
    -h|--help)
      sed -n '2,7p' "$0"
      exit 0
      ;;
    *)
      echo "error: unknown option '$1'" >&2
      exit 1
      ;;
  esac
done

for f in "$V1" "$V2" "$V4"; do
  [ -f "$f" ] || { echo "error: input not found: $f" >&2; exit 1; }
done
if [ -n "$AUDIO_SRC" ] && [ ! -f "$AUDIO_SRC" ]; then
  echo "error: audio source not found: $AUDIO_SRC" >&2
  exit 1
fi

FONT=""
if command -v fc-match >/dev/null 2>&1; then
  FONT="$(fc-match -f '%{file}' 'DejaVu Sans:bold' 2>/dev/null || true)"
fi
if [ -z "$FONT" ] || [ ! -f "$FONT" ]; then
  for cand in \
    /usr/share/fonts/TTF/DejaVuSans-Bold.ttf \
    /usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf \
    /usr/share/fonts/dejavu-sans-fonts/DejaVuSans-Bold.ttf; do
    if [ -f "$cand" ]; then
      FONT="$cand"
      break
    fi
  done
fi
[ -n "$FONT" ] && [ -f "$FONT" ] || { echo "error: could not find a bold TrueType font" >&2; exit 1; }

FILTER="[0:v]pad=iw:ih+24:0:24:color=#141418,drawtext=fontfile=${FONT}:text='1x1\: exact frame':fontcolor=white:fontsize=14:x=(w-text_w)/2:y=(24-text_h)/2[a];"
FILTER+="[1:v]pad=iw:ih+24:0:24:color=#141418,drawtext=fontfile=${FONT}:text='2x2\: mosaic of 4 exact sub-frames':fontcolor=white:fontsize=14:x=(w-text_w)/2:y=(24-text_h)/2[b];"
FILTER+="[2:v]pad=iw:ih+24:0:24:color=#141418,drawtext=fontfile=${FONT}:text='4x4\: mosaic of 16 exact sub-frames':fontcolor=white:fontsize=14:x=(w-text_w)/2:y=(24-text_h)/2[c];"
FILTER+="[a][b][c]vstack=inputs=3,scale=1280:-2:flags=lanczos[v]"

ARGS=(-y -loglevel warning -threads 2)
[ -n "$SECONDS_CAP" ] && ARGS+=(-t "$SECONDS_CAP")
ARGS+=(-i "$V1")
[ -n "$SECONDS_CAP" ] && ARGS+=(-t "$SECONDS_CAP")
ARGS+=(-i "$V2")
[ -n "$SECONDS_CAP" ] && ARGS+=(-t "$SECONDS_CAP")
ARGS+=(-i "$V4")

if [ -n "$AUDIO_SRC" ]; then
  [ -n "$SECONDS_CAP" ] && ARGS+=(-t "$SECONDS_CAP")
  ARGS+=(-i "$AUDIO_SRC")
fi

ARGS+=(-filter_complex "$FILTER" -map "[v]")
if [ -n "$AUDIO_SRC" ]; then
  ARGS+=(-map "3:a:0?" -c:a copy -shortest)
else
  ARGS+=(-an)
fi

[ -n "$SECONDS_CAP" ] && ARGS+=(-t "$SECONDS_CAP")
ARGS+=(-c:v libx264 -preset fast -crf 20 -pix_fmt yuv420p -movflags +faststart "$OUT")

mkdir -p "$(dirname "$OUT")"
nice -n 19 ffmpeg "${ARGS[@]}"
