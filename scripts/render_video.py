#!/usr/bin/env python3
"""Render a full-length side-by-side Bad Apple!! video from Rust match JSON via cubiomes_render."""

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RENDER_BIN = ROOT / "rust_core" / "cubiomes_render"
FRAMES_NPY = ROOT / "data" / "frames" / "badapple_64x48.npy"

OCEAN_IDS = np.array([0, 10, 24, 44, 45, 46, 47, 48, 49, 50], dtype=np.uint8)
BIOME_LUT = np.full((256, 3), 120, dtype=np.uint8)
_COLORS = {
    0: (0, 0, 112),
    1: (141, 179, 96),
    2: (250, 148, 24),
    3: (96, 96, 96),
    4: (5, 102, 33),
    5: (11, 102, 89),
    6: (7, 249, 178),
    7: (0, 0, 255),
    10: (112, 112, 214),
    11: (160, 160, 255),
    12: (255, 255, 255),
    14: (255, 0, 255),
    16: (250, 222, 85),
    21: (83, 123, 9),
    23: (98, 139, 23),
    24: (0, 0, 48),
    25: (162, 162, 132),
    26: (250, 240, 192),
    27: (48, 116, 68),
    29: (64, 81, 26),
    30: (49, 85, 74),
    32: (89, 102, 81),
    35: (189, 178, 95),
    36: (167, 157, 100),
    37: (217, 69, 21),
    38: (176, 151, 101),
    44: (0, 0, 172),
    45: (0, 0, 144),
    46: (32, 32, 112),
    48: (0, 0, 64),
    49: (32, 32, 56),
    50: (64, 64, 144),
    129: (181, 219, 136),
    132: (45, 142, 73),
    140: (180, 220, 220),
    149: (123, 163, 49),
    155: (88, 156, 108),
    160: (129, 142, 121),
    177: (140, 164, 96),
    178: (223, 236, 229),
    179: (218, 237, 235),
    180: (192, 216, 224),
    181: (234, 245, 245),
    182: (160, 160, 160),
    185: (247, 185, 204),
}
for _bid, _col in _COLORS.items():
    BIOME_LUT[_bid] = _col

IS_OCEAN_LUT = np.zeros(256, dtype=np.bool_)
IS_OCEAN_LUT[OCEAN_IDS] = True

# Sym8 -> (base_angle_deg for cubiomes_render at theta=0, mirror, swapped_hw)
# Checked against rotate::apply_sym: rot90_ccw(k) moves (r, c) -> (w-1-c, r),
# so sampling the inverse in world coords uses -90*k.
SYM_MAP = {
    "R0": (0.0, 0, False),
    "R90": (270.0, 0, True),
    "R180": (180.0, 0, False),
    "R270": (90.0, 0, True),
    "M0": (0.0, 1, False),
    "M90": (270.0, 1, True),
    "M180": (180.0, 1, False),
    "M270": (90.0, 1, True),
}


def match_to_render_query(choice: dict, half_map: float):
    """Convert a match choice (with optional theta_deg) to (cx, cz, angle_deg, mirror).

    Matches rotate::rotate_frame_masked + rotate::apply_sym and cubiomes_render.c:
      - rotate_frame_masked maps output (dx, dy) -> input R(+theta)(dx, dy),
        so world coords are R(-theta)(du, dv).
      - apply_sym applies optional horizontal mirror M, then rot90_ccw(k) = R(-90k).
      - Without mirror: R(-90k) R(-theta) = R(-90k - theta).
      - With mirror:    R(-90k) M R(-theta) = R(-90k + theta) M.
    """
    theta = float(choice.get("theta_deg", 0.0))
    base_ang, mir, swapped = SYM_MAP[choice["sym"]]

    if abs(theta % 360.0) < 1e-9:
        hr0, wr0 = 48, 64
    else:
        rad = math.radians(theta)
        hr0 = math.ceil(48 * abs(math.cos(rad)) + 64 * abs(math.sin(rad))) + 2
        wr0 = math.ceil(48 * abs(math.sin(rad)) + 64 * abs(math.cos(rad))) + 2

    hr, wr = (wr0, hr0) if swapped else (hr0, wr0)
    cx = (choice["x"] + (wr - 1) / 2.0 - half_map) * 4.0
    cz = (choice["y"] + (hr - 1) / 2.0 - half_map) * 4.0

    ang = (base_ang + theta) % 360.0 if mir else (base_ang - theta) % 360.0
    return cx, cz, ang, mir


def viterbi_polarity(matches, switch_penalty: float):
    """2-state Viterbi smoothing over polarity (+1 vs -1) to suppress flicker."""
    n = len(matches)
    dp = np.zeros((n, 2), dtype=np.float64)
    back = np.zeros((n, 2), dtype=np.int32)

    dp[0, 0] = matches[0]["pos"]["mism_pct"]
    dp[0, 1] = matches[0]["neg"]["mism_pct"]

    for i in range(1, n):
        costs = (matches[i]["pos"]["mism_pct"], matches[i]["neg"]["mism_pct"])
        for s in (0, 1):
            stay = dp[i - 1, s]
            swap = dp[i - 1, 1 - s] + switch_penalty
            if stay <= swap:
                dp[i, s] = stay + costs[s]
                back[i, s] = s
            else:
                dp[i, s] = swap + costs[s]
                back[i, s] = 1 - s

    path = np.zeros(n, dtype=np.int32)
    path[n - 1] = int(np.argmin(dp[n - 1]))
    for i in range(n - 2, -1, -1):
        path[i] = back[i + 1, path[i + 1]]

    raw_pol = [0 if m["pos"]["mism_pct"] <= m["neg"]["mism_pct"] else 1 for m in matches]
    raw_flips = sum(raw_pol[i] != raw_pol[i - 1] for i in range(1, n))
    vit_flips = sum(int(path[i]) != int(path[i - 1]) for i in range(1, n))
    raw_med = float(np.median([min(m["pos"]["mism_pct"], m["neg"]["mism_pct"]) for m in matches]))
    vit_med = float(
        np.median(
            [
                matches[i]["pos"]["mism_pct"] if path[i] == 0 else matches[i]["neg"]["mism_pct"]
                for i in range(n)
            ]
        )
    )
    print(
        f"Polarity Viterbi (lambda={switch_penalty:.1f} pp): "
        f"flips {raw_flips} -> {vit_flips} | median {raw_med:.2f}% -> {vit_med:.2f}%"
    )
    return path


def render_split_mosaic(args):
    from PIL import Image, ImageDraw, ImageFont

    with open(args.split_matches) as f:
        matches = json.load(f)
    if args.max_frames is not None:
        matches = matches[: args.max_frames]

    frames_u8 = np.load(FRAMES_NPY)
    n = len(matches)
    split_r, split_c = int(matches[0]["split"][0]), int(matches[0]["split"][1])
    n_tiles = split_r * split_c
    th, tw = 48 // split_r, 64 // split_c

    # Frame-level 2-state polarity Viterbi over mean tile mismatch
    frame_pol_entries = []
    for m in matches:
        pos_mean = sum(float(t["pos"]["mism_pct"]) for t in m["tiles"]) / n_tiles
        neg_mean = sum(float(t["neg"]["mism_pct"]) for t in m["tiles"]) / n_tiles
        frame_pol_entries.append({"pos": {"mism_pct": pos_mean}, "neg": {"mism_pct": neg_mean}})
    pol_path = viterbi_polarity(frame_pol_entries, args.pol_penalty)

    pw = 64 * args.panel_scale
    ph = 48 * args.panel_scale
    assert ph % split_r == 0 and pw % split_c == 0, f"panel {pw}x{ph} not divisible by {split_r}x{split_c}"
    tile_ph = ph // split_r
    tile_pw = pw // split_c
    bar_h = 24
    vid_w = pw * 3
    vid_h = ph + bar_h
    half_map = args.map_size / 2.0
    sample_scale = 4.0 / args.panel_scale

    render_proc = subprocess.Popen(
        [str(RENDER_BIN), "batch", "NEWEST", "1", str(tile_pw), str(tile_ph)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    )
    ffmpeg_proc = subprocess.Popen(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "warning",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{vid_w}x{vid_h}",
            "-r",
            str(args.fps),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "20",
            "-pix_fmt",
            "yuv420p",
            args.out,
        ],
        stdin=subprocess.PIPE,
    )

    try:
        font = ImageFont.truetype("/usr/share/fonts/TTF/DejaVuSansMono.ttf", 12)
    except Exception:
        font = ImageFont.load_default()

    tile_bytes = tile_pw * tile_ph
    canvas = np.zeros((vid_h, vid_w, 3), dtype=np.uint8)
    t0 = time.time()

    for i in range(n):
        m = matches[i]
        fr_idx = int(m.get("frame", i))
        pol = 1 if pol_path[i] == 0 else -1
        key = "pos" if pol == 1 else "neg"
        mism_mean = sum(float(t[key]["mism_pct"]) for t in m["tiles"]) / n_tiles

        # Panel 1: Original 64x48 upscaled nearest
        orig_bin = np.where(frames_u8[fr_idx] >= 128, 255, 0).astype(np.uint8)
        orig_up = np.repeat(np.repeat(orig_bin, args.panel_scale, axis=0), args.panel_scale, axis=1)
        canvas[:ph, :pw, :] = orig_up[:, :, None]

        # Panels 2 & 3: Compose mosaic tile-by-tile
        for t in m["tiles"]:
            r, c = int(t["r"]), int(t["c"])
            choice = t[key]
            ang, mir, swapped = SYM_MAP[choice["sym"]]
            hr, wr = (tw, th) if swapped else (th, tw)
            cx = (choice["x"] + (wr - 1) / 2.0 - half_map) * 4.0
            cz = (choice["y"] + (hr - 1) / 2.0 - half_map) * 4.0
            q = f"{cx:.2f} {cz:.2f} {ang:.1f} {sample_scale:.6f} {mir}\n"
            render_proc.stdin.write(q.encode("ascii"))
            render_proc.stdin.flush()

            raw = render_proc.stdout.read(tile_bytes)
            if len(raw) != tile_bytes:
                raise RuntimeError(f"Short read from cubiomes_render at frame {i} tile ({r},{c})")
            ids = np.frombuffer(raw, dtype=np.uint8).reshape((tile_ph, tile_pw))

            y0, x0 = r * tile_ph, c * tile_pw
            land = ~IS_OCEAN_LUT[ids]
            if pol < 0:
                land = ~land
            bin_u8 = np.where(land, 255, 0).astype(np.uint8)
            canvas[y0 : y0 + tile_ph, pw + x0 : pw + x0 + tile_pw, :] = bin_u8[:, :, None]
            canvas[y0 : y0 + tile_ph, 2 * pw + x0 : 2 * pw + x0 + tile_pw, :] = BIOME_LUT[ids]

        if args.grid:
            for r in range(1, split_r):
                y_line = r * tile_ph
                canvas[y_line, pw : 3 * pw, :] = (160, 160, 160)
            for c in range(1, split_c):
                x_line = c * tile_pw
                canvas[:ph, pw + x_line, :] = (160, 160, 160)
                canvas[:ph, 2 * pw + x_line, :] = (160, 160, 160)

        bar = Image.new("RGB", (vid_w, bar_h), (20, 20, 24))
        draw = ImageDraw.Draw(bar)
        pol_s = "+1" if pol > 0 else "-1"
        label = (
            f"mosaic {split_r}x{split_c} | frame {fr_idx:04d} | "
            f"mismatch {mism_mean:4.1f}% | pol={pol_s} | Seed 1 (1.21 WD)"
        )
        draw.text((8, 5), label, fill=(230, 230, 235), font=font)
        canvas[ph:, :, :] = np.asarray(bar)

        ffmpeg_proc.stdin.write(canvas.tobytes())

        if (i + 1) % 1000 == 0 or i + 1 == n:
            dt = time.time() - t0
            fps_cur = (i + 1) / max(dt, 1e-6)
            print(f"  Rendered {i + 1:4d}/{n} mosaic frames ({dt:.1f} s, {fps_cur:.1f} fps)", flush=True)

    render_proc.stdin.close()
    render_proc.wait()
    ffmpeg_proc.stdin.close()
    ffmpeg_proc.wait()

    if render_proc.returncode != 0 or ffmpeg_proc.returncode != 0:
        sys.exit(1)

    print(f"Done! Saved {args.out} in {time.time() - t0:.1f} s")


def main():
    from PIL import Image, ImageDraw, ImageFont

    ap = argparse.ArgumentParser()
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--matches", help="Input JSON from badapple-mc match-video or sweep-video")
    group.add_argument("--path", help="Pre-smoothed path JSON from scripts/smooth_matches.py")
    group.add_argument("--split-matches", help="Input mosaic JSON from badapple-mc match-video --split R C")
    ap.add_argument("--out", required=True, help="Output MP4 path")
    ap.add_argument("--grid", action="store_true", help="Draw 1px grid lines between mosaic tiles")
    ap.add_argument("--max-frames", type=int, default=None, help="Optional cap on rendered frames")
    ap.add_argument("--map-size", type=int, default=2048, help="Map width/height in 1:4 cells")
    ap.add_argument("--panel-scale", type=int, default=3, help="Integer upscale of 64x48 (3 -> 192x144)")
    ap.add_argument("--pol-penalty", type=float, default=2.0, help="Viterbi polarity switch penalty (pp, --matches/--split-matches)")
    ap.add_argument("--fps", type=int, default=30)
    args = ap.parse_args()

    if args.split_matches:
        render_split_mosaic(args)
        return

    frames_u8 = np.load(FRAMES_NPY)
    pw = 64 * args.panel_scale
    ph = 48 * args.panel_scale
    bar_h = 24
    vid_w = pw * 3
    vid_h = ph + bar_h
    half_map = args.map_size / 2.0
    sample_scale = 4.0 / args.panel_scale  # blocks per output pixel

    # Prepare batch queries for cubiomes_render
    queries = []
    chosen_meta = []
    if args.path:
        with open(args.path) as f:
            path_rows = json.load(f)
        n = len(path_rows)
        assert len(frames_u8) >= n
        for i, row in enumerate(path_rows):
            choice = row["choice"]
            pol = int(choice["pol"])
            cx, cz, ang, mir = match_to_render_query(choice, half_map)
            fr_idx = int(row.get("frame", i))
            theta = float(choice.get("theta_deg", 0.0))
            queries.append(f"{cx:.2f} {cz:.2f} {ang:.4f} {sample_scale:.6f} {mir}\n")
            chosen_meta.append((fr_idx, cx, cz, choice["sym"], theta, pol, float(choice["mism_pct"])))
    else:
        with open(args.matches) as f:
            matches = json.load(f)
        n = len(matches)
        assert len(frames_u8) >= n
        pol_path = viterbi_polarity(matches, args.pol_penalty)
        for i in range(n):
            pol = 1 if pol_path[i] == 0 else -1
            choice = matches[i]["pos"] if pol == 1 else matches[i]["neg"]
            cx, cz, ang, mir = match_to_render_query(choice, half_map)
            fr_idx = int(matches[i].get("frame", i))
            theta = float(choice.get("theta_deg", 0.0))
            queries.append(f"{cx:.2f} {cz:.2f} {ang:.4f} {sample_scale:.6f} {mir}\n")
            chosen_meta.append((fr_idx, cx, cz, choice["sym"], theta, pol, float(choice["mism_pct"])))

    # Start cubiomes_render batch and ffmpeg in parallel
    render_proc = subprocess.Popen(
        [str(RENDER_BIN), "batch", "NEWEST", "1", str(pw), str(ph)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    )
    ffmpeg_proc = subprocess.Popen(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "warning",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{vid_w}x{vid_h}",
            "-r",
            str(args.fps),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "20",
            "-pix_fmt",
            "yuv420p",
            args.out,
        ],
        stdin=subprocess.PIPE,
    )

    try:
        font = ImageFont.truetype("/usr/share/fonts/TTF/DejaVuSansMono.ttf", 12)
    except Exception:
        font = ImageFont.load_default()

    frame_bytes = pw * ph
    canvas = np.zeros((vid_h, vid_w, 3), dtype=np.uint8)
    t0 = time.time()

    for i in range(n):
        render_proc.stdin.write(queries[i].encode("ascii"))
        render_proc.stdin.flush()

        raw = render_proc.stdout.read(frame_bytes)
        if len(raw) != frame_bytes:
            raise RuntimeError(f"Short read from cubiomes_render at frame {i}")
        ids = np.frombuffer(raw, dtype=np.uint8).reshape((ph, pw))

        # Panel 1: Original 64x48 upscaled nearest
        fr_idx, cx, cz, sym, theta, pol, mism = chosen_meta[i]
        orig_bin = np.where(frames_u8[fr_idx] >= 128, 255, 0).astype(np.uint8)
        orig_up = np.repeat(np.repeat(orig_bin, args.panel_scale, axis=0), args.panel_scale, axis=1)
        canvas[:ph, :pw, :] = orig_up[:, :, None]

        # Panel 2: True-sampled binary ocean vs land (polarity-aligned)
        land = ~IS_OCEAN_LUT[ids]
        if pol < 0:
            land = ~land
        bin_u8 = np.where(land, 255, 0).astype(np.uint8)
        canvas[:ph, pw : 2 * pw, :] = bin_u8[:, :, None]

        # Panel 3: True-sampled vanilla biome colors
        canvas[:ph, 2 * pw : 3 * pw, :] = BIOME_LUT[ids]

        # Bottom label bar
        bar = Image.new("RGB", (vid_w, bar_h), (20, 20, 24))
        draw = ImageDraw.Draw(bar)
        pol_s = "+1" if pol > 0 else "-1"
        rot_s = f"{sym}+{theta:.0f}d" if abs(theta) > 1e-9 else sym
        label = (
            f"Fr {fr_idx:04d}/{n} | Seed 1 (1.21 WD) | "
            f"({int(cx):+5d},{int(cz):+5d}) | {rot_s:>8s} pol={pol_s} | {mism:4.1f}%"
        )
        draw.text((8, 5), label, fill=(230, 230, 235), font=font)
        canvas[ph:, :, :] = np.asarray(bar)

        ffmpeg_proc.stdin.write(canvas.tobytes())

        if (i + 1) % 1000 == 0 or i + 1 == n:
            dt = time.time() - t0
            fps_cur = (i + 1) / max(dt, 1e-6)
            print(f"  Rendered {i + 1:4d}/{n} frames ({dt:.1f} s, {fps_cur:.1f} fps)", flush=True)

    render_proc.stdin.close()
    render_proc.wait()
    ffmpeg_proc.stdin.close()
    ffmpeg_proc.wait()

    if render_proc.returncode != 0 or ffmpeg_proc.returncode != 0:
        sys.exit(1)

    print(f"Done! Saved {args.out} in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
