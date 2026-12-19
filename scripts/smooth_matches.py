#!/usr/bin/env python3
"""Temporal Viterbi smoothing over per-frame candidate matches (position, rotation, mirror, polarity)."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

# Reuse the exact coordinate/angle convention from render_video.py (stdlib + numpy only).
sys.path.insert(0, str(Path(__file__).resolve().parent))
from render_video import match_to_render_query


def cand_features(choice: dict):
    """Return (cx_cell, cy_cell, eff_angle_deg, mirror_int, pol_int, mism_pct)."""
    # match_to_render_query uses half_map=0 and multiplies by 4.0 -> divide by 4.0 for cell coords.
    cx_blk, cz_blk, eff_ang, mir = match_to_render_query(choice, half_map=0.0)
    return (
        cx_blk / 4.0,
        cz_blk / 4.0,
        eff_ang,
        int(mir),
        int(choice["pol"]),
        float(choice["mism_pct"]),
    )


def extract_cands(entry: dict) -> list[dict]:
    cands = entry.get("cands")
    if cands:
        return cands
    # Fallback for matches without cands
    out = []
    for key, pol in (("pos", 1), ("neg", -1)):
        c = dict(entry[key])
        c["pol"] = pol
        out.append(c)
    return out


def independent_best(entry: dict) -> dict:
    p = entry["pos"]
    n = entry["neg"]
    if p["mism_pct"] <= n["mism_pct"]:
        c = dict(p)
        c["pol"] = 1
    else:
        c = dict(n)
        c["pol"] = -1
    return c


def compute_metrics(choices: list[dict]) -> dict:
    feats = [cand_features(c) for c in choices]
    misms = np.array([f[5] for f in feats], dtype=np.float64)
    pol_flips = 0
    pos_jumps = 0
    rot_jumps = 0
    mir_flips = 0

    for i in range(1, len(feats)):
        cx0, cy0, ang0, mir0, pol0, _ = feats[i - 1]
        cx1, cy1, ang1, mir1, pol1, _ = feats[i]
        if pol1 != pol0:
            pol_flips += 1
        d = float(np.hypot(cx1 - cx0, cy1 - cy0))
        if d > 24.0:
            pos_jumps += 1
        da = abs(ang1 - ang0) % 360.0
        da = min(da, 360.0 - da)
        if da > 15.0:
            rot_jumps += 1
        if mir1 != mir0:
            mir_flips += 1

    return {
        "median_pct": float(np.median(misms)),
        "p90_pct": float(np.percentile(misms, 90)),
        "pol_flips": pol_flips,
        "pos_jumps_gt24": pos_jumps,
        "rot_jumps_gt15": rot_jumps,
        "mir_flips": mir_flips,
    }


def viterbi_smooth(
    matches: list[dict],
    lam_pol: float,
    lam_pos: float,
    pos_cap: float,
    lam_rot: float,
    lam_mir: float,
) -> list[dict]:
    n = len(matches)
    cand_lists = [extract_cands(m) for m in matches]
    feat_arrays = []
    for cl in cand_lists:
        arr = np.array([cand_features(c) for c in cl], dtype=np.float64)
        feat_arrays.append(arr)  # (K_i, 6): cx, cy, ang, mir, pol, mism

    dp = feat_arrays[0][:, 5].copy()
    backptrs: list[np.ndarray] = []

    for i in range(1, n):
        prev = feat_arrays[i - 1]  # (K0, 6)
        curr = feat_arrays[i]      # (K1, 6)

        # Pairwise (K0, K1) transition cost matrix
        dcx = prev[:, 0:1] - curr[None, :, 0]
        dcy = prev[:, 1:2] - curr[None, :, 1]
        dist = np.hypot(dcx, dcy)
        c_pos = lam_pos * np.minimum(dist, pos_cap) / pos_cap

        dang = np.abs(prev[:, 2:3] - curr[None, :, 2]) % 360.0
        dang = np.minimum(dang, 360.0 - dang)
        c_rot = lam_rot * (dang / 90.0)

        c_mir = lam_mir * (prev[:, 3:4] != curr[None, :, 3])
        c_pol = lam_pol * (prev[:, 4:5] != curr[None, :, 4])

        total = dp[:, None] + c_pos + c_rot + c_mir + c_pol  # (K0, K1)
        best_prev = np.argmin(total, axis=0)
        dp = total[best_prev, np.arange(curr.shape[0])] + curr[:, 5]
        backptrs.append(best_prev)

    idx = int(np.argmin(dp))
    chosen_idx = [0] * n
    chosen_idx[n - 1] = idx
    for i in range(n - 2, -1, -1):
        idx = int(backptrs[i][idx])
        chosen_idx[i] = idx

    path = []
    for i in range(n):
        c = cand_lists[i][chosen_idx[i]]
        path.append({
            "frame": int(matches[i]["frame"]),
            "choice": {
                "mism_pct": float(c["mism_pct"]),
                "theta_deg": float(c.get("theta_deg", 0.0)),
                "sym": str(c["sym"]),
                "pol": int(c["pol"]),
                "y": int(c["y"]),
                "x": int(c["x"]),
            },
        })
    return path


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Viterbi temporal smoothing over per-frame candidate matches."
    )
    ap.add_argument("--matches", required=True, help="Input JSON from badapple-mc sweep-video")
    ap.add_argument("--out", required=True, help="Output smoothed path JSON")
    ap.add_argument("--lam-pol", type=float, default=6.0, help="Polarity flip penalty (pp)")
    ap.add_argument("--lam-pos", type=float, default=4.0, help="Position jump penalty at pos-cap (pp)")
    ap.add_argument("--pos-cap", type=float, default=48.0, help="Position distance cap (map cells)")
    ap.add_argument("--lam-rot", type=float, default=3.0, help="Rotation penalty per 90 deg (pp)")
    ap.add_argument("--lam-mir", type=float, default=4.0, help="Mirror flip penalty (pp)")
    args = ap.parse_args()

    with open(args.matches, "r", encoding="utf-8") as f:
        matches = json.load(f)

    ind_choices = [independent_best(m) for m in matches]
    ind_m = compute_metrics(ind_choices)

    path = viterbi_smooth(
        matches,
        lam_pol=args.lam_pol,
        lam_pos=args.lam_pos,
        pos_cap=args.pos_cap,
        lam_rot=args.lam_rot,
        lam_mir=args.lam_mir,
    )
    sm_choices = [row["choice"] for row in path]
    sm_m = compute_metrics(sm_choices)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    tmp_path.write_text(json.dumps(path, indent=2), encoding="utf-8")
    tmp_path.replace(out_path)

    print(
        f"Params: lam_pol={args.lam_pol}, lam_pos={args.lam_pos} (cap={args.pos_cap}), "
        f"lam_rot={args.lam_rot}, lam_mir={args.lam_mir} | N={len(matches)}"
    )
    print(
        f"  Independent best: med={ind_m['median_pct']:.2f}%, p90={ind_m['p90_pct']:.2f}%, "
        f"pol_flips={ind_m['pol_flips']}, pos>24={ind_m['pos_jumps_gt24']}, "
        f"rot>15={ind_m['rot_jumps_gt15']}, mir_flips={ind_m['mir_flips']}"
    )
    print(
        f"  Smoothed path:    med={sm_m['median_pct']:.2f}%, p90={sm_m['p90_pct']:.2f}%, "
        f"pol_flips={sm_m['pol_flips']}, pos>24={sm_m['pos_jumps_gt24']}, "
        f"rot>15={sm_m['rot_jumps_gt15']}, mir_flips={sm_m['mir_flips']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
