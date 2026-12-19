#!/usr/bin/env python3
"""Generate publication-quality figures for paper/main.tex from Rust benchmark outputs."""

import json
import math
import os
import subprocess
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

SCRATCH = Path(
    "/home/sbyte/.gemini/antigravity-cli/brain/2dc606a5-8764-4f3a-8048-30fccde079cb/scratch"
)
FRAMES_NPY = ROOT / "data" / "frames" / "badapple_64x48.npy"
RENDER_BIN = ROOT / "rust_core" / "cubiomes_render"

# Standard Minecraft / cubiomes-inspired biome palette (RGB)
OCEAN_IDS = {0, 10, 24, 44, 45, 46, 47, 48, 49, 50}
BIOME_COLORS = {
    0: (0, 0, 112),       # ocean
    1: (141, 179, 96),    # plains
    2: (250, 148, 24),    # desert
    3: (96, 96, 96),      # windswept_hills
    4: (5, 102, 33),      # forest
    5: (11, 102, 89),     # taiga
    6: (7, 249, 178),     # swamp
    7: (0, 0, 255),       # river
    10: (112, 112, 214),  # frozen_ocean
    11: (160, 160, 255),  # frozen_river
    12: (255, 255, 255),  # snowy_plains
    14: (255, 0, 255),    # mushroom_fields
    16: (250, 222, 85),   # beach
    21: (83, 123, 9),     # jungle
    23: (98, 139, 23),    # sparse_jungle
    24: (0, 0, 48),       # deep_ocean
    25: (162, 162, 132),  # stony_shore
    26: (250, 240, 192),  # snowy_beach
    27: (48, 116, 68),    # birch_forest
    29: (64, 81, 26),     # dark_forest
    30: (49, 85, 74),     # snowy_taiga
    32: (89, 102, 81),    # old_growth_pine_taiga
    35: (189, 178, 95),   # savanna
    36: (167, 157, 100),  # savanna_plateau
    37: (217, 69, 21),    # badlands
    38: (176, 151, 101),  # wooded_badlands
    44: (0, 0, 172),      # warm_ocean
    45: (0, 0, 144),      # lukewarm_ocean
    46: (32, 32, 112),    # cold_ocean
    48: (0, 0, 64),       # deep_lukewarm_ocean
    49: (32, 32, 56),     # deep_cold_ocean
    50: (64, 64, 144),    # deep_frozen_ocean
    129: (181, 219, 136), # sunflower_plains
    132: (45, 142, 73),   # flower_forest
    140: (180, 220, 220), # ice_spikes
    149: (123, 163, 49),  # bamboo_jungle
    155: (88, 156, 108),  # old_growth_birch_forest
    160: (129, 142, 121), # old_growth_spruce_taiga
    177: (140, 164, 96),  # meadow
    178: (223, 236, 229), # grove
    179: (218, 237, 235), # snowy_slopes
    180: (192, 216, 224), # jagged_peaks
    181: (234, 245, 245), # frozen_peaks
    182: (160, 160, 160), # stony_peaks
    185: (247, 185, 204), # cherry_grove
}

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8.5,
    "axes.titlesize": 9,
    "axes.labelsize": 8.5,
    "legend.fontsize": 7.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def make_breakeven_plot():
    with open(SCRATCH / "breakeven_12t.json") as f:
        rows = json.load(f)

    sizes = [512, 1024, 2048, 4096]
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.4), sharex=True)

    for ax, sz in zip(axes.flat, sizes):
        sub = [r for r in rows if r["map_l"] == sz]
        ks = [r["k"] for r in sub]
        fft_ms = sub[0]["fft_tiled_ms"]
        svd_tot = [r["svd_total_ms"] for r in sub]
        svd_comb = [r["svd_combine_ms"] for r in sub]
        k_star = 1.25 * math.log2(sz * sz)

        ax.axhline(fft_ms, color="#c0392b", linestyle="--", lw=1.4, label=f"Tiled FFT ({fft_ms:.2f} ms)")
        ax.plot(ks, svd_tot, "o-", color="#1f618d", lw=1.5, ms=4, label="SVD total (GEMM+NMS+rescore)")
        ax.plot(ks, svd_comb, "s:", color="#2e86c1", lw=1.2, ms=3.5, label="SVD combine GEMM only")
        ax.axvline(k_star, color="#7f8c8d", linestyle="-.", lw=1.1, label=f"$k^*_{{\\mathrm{{flop}}}} = {k_star:.1f}$")

        ax.set_title(f"Map {sz}$\\times${sz} ($P \\approx {sz*sz/1e6:.2f}$M)")
        ax.set_ylim(0, fft_ms * 1.18)
        ax.grid(True, alpha=0.25, lw=0.6)
        ax.legend(loc="center right", frameon=True, framealpha=0.9)

    axes[1, 0].set_xlabel("SVD rank $k$")
    axes[1, 1].set_xlabel("SVD rank $k$")
    axes[0, 0].set_ylabel("Time per frame (ms, 12T)")
    axes[1, 0].set_ylabel("Time per frame (ms, 12T)")

    fig.tight_layout(pad=0.8)
    out = FIG_DIR / "breakeven_rust.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def make_scale_plot():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.55), sharey=True)
    x = np.arange(3)
    w = 0.34

    # Same cell count (2048^2)
    labels1 = ["1:4\n($2048^2$)", "1:16\n($2048^2$)", "1:64\n($2048^2$)"]
    r0_1 = [9.77, 9.15, 12.08]
    s8_1 = [8.68, 8.15, 10.71]

    b1 = ax1.bar(x - w / 2, r0_1, w, color="#85929e", label="r0 + flip")
    b2 = ax1.bar(x + w / 2, s8_1, w, color="#1f618d", label="sym8 + flip")
    ax1.set_title("(a) Same Cell Count ($2048^2$ cells)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels1)
    ax1.set_ylabel("Median Mismatch (%)")
    ax1.set_ylim(0, 21.5)
    ax1.grid(True, axis="y", alpha=0.25, lw=0.6)
    ax1.legend(loc="upper left", frameon=True)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.3, f"{h:.2f}", ha="center", va="bottom", fontsize=7)

    # Same physical area (16k^2 blocks)
    labels2 = ["1:4\n($4096^2$)", "1:16\n($1024^2$)", "1:64\n($256^2$)"]
    r0_2 = [8.46, 11.64, 18.41]
    s8_2 = [7.47, 9.42, 14.70]

    b3 = ax2.bar(x - w / 2, r0_2, w, color="#85929e", label="r0 + flip")
    b4 = ax2.bar(x + w / 2, s8_2, w, color="#1f618d", label="sym8 + flip")
    ax2.set_title("(b) Same Physical Area ($16{,}384^2$ blocks)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels2)
    ax2.grid(True, axis="y", alpha=0.25, lw=0.6)
    for bars in (b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.3, f"{h:.2f}", ha="center", va="bottom", fontsize=7)

    fig.tight_layout(pad=0.8)
    out = FIG_DIR / "scale_study.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def sym_to_rot_mirror(sym: str):
    """Map Sym8 name to (extra_ccw_deg, mirror_h_before_rot)."""
    mapping = {
        "R0": (0.0, False),
        "R90": (90.0, False),
        "R180": (180.0, False),
        "R270": (270.0, False),
        "M0": (0.0, True),
        "M90": (90.0, True),
        "M180": (180.0, True),
        "M270": (270.0, True),
    }
    return mapping[sym]


def sample_biome_patch(cx: float, cz: float, angle_deg: float, scale: float, mirror: int, out_w: int, out_h: int):
    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tf:
        tmp_path = tf.name
    try:
        subprocess.run(
            [
                str(RENDER_BIN),
                "sample",
                "NEWEST",
                "1",
                f"{cx:.3f}",
                f"{cz:.3f}",
                f"{angle_deg:.4f}",
                f"{scale:.4f}",
                str(mirror),
                str(out_w),
                str(out_h),
                tmp_path,
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        raw = np.fromfile(tmp_path, dtype=np.uint8).reshape((out_h, out_w))
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
    return raw


def ids_to_rgb(ids: np.ndarray) -> np.ndarray:
    h, w = ids.shape
    rgb = np.full((h, w, 3), 120, dtype=np.uint8)
    for bid, col in BIOME_COLORS.items():
        mask = ids == bid
        if np.any(mask):
            rgb[mask] = col
    return rgb


def ids_to_bin(ids: np.ndarray, pol: int) -> np.ndarray:
    is_ocean = np.isin(ids, list(OCEAN_IDS))
    pm1 = np.where(is_ocean, -1.0, 1.0)
    if pol < 0:
        pm1 = -pm1
    return pm1


def best_aligned_sample(frame_pm1, entry):
    """Compute world center and verify exact angle/mirror orientation against frame_pm1."""
    theta = entry["theta_deg"]
    sym = entry["sym"]
    pol = entry["pol"]
    y, x = entry["y"], entry["x"]

    rad = math.radians(theta)
    if abs(theta % 360.0) < 1e-9:
        hr0, wr0 = 48, 64
    else:
        hr0 = math.ceil(48 * abs(math.cos(rad)) + 64 * abs(math.sin(rad))) + 2
        wr0 = math.ceil(48 * abs(math.sin(rad)) + 64 * abs(math.cos(rad))) + 2

    extra_ccw, mirrored = sym_to_rot_mirror(sym)
    if int(extra_ccw) in (90, 270):
        hr, wr = wr0, hr0
    else:
        hr, wr = hr0, wr0

    # Map 1:4 2048^2 starts at (-1024, -1024) in 1:4 cells
    cx = (x + (wr - 1) / 2.0 - 1024.0) * 4.0
    cz = (y + (hr - 1) / 2.0 - 1024.0) * 4.0

    # Verify exact sign convention among the 4 possible sign/mirror combinations
    cand_angles = [
        (theta + extra_ccw, int(mirrored)),
        (-(theta + extra_ccw), int(mirrored)),
        (theta - extra_ccw, int(mirrored)),
        (extra_ccw - theta, int(mirrored)),
    ]
    best = None
    for ang, mir in cand_angles:
        ids64 = sample_biome_patch(cx, cz, ang, 4.0, mir, 64, 48)
        pm1 = ids_to_bin(ids64, pol)
        mism = 100.0 * float(np.mean(pm1 != frame_pm1))
        if best is None or mism < best[0]:
            best = (mism, ang, mir, pm1)

    mism, best_ang, best_mir, bin64 = best
    ids256 = sample_biome_patch(cx, cz, best_ang, 1.0, best_mir, 256, 192)
    rgb256 = ids_to_rgb(ids256)
    return cx, cz, best_ang, best_mir, mism, bin64, rgb256


def make_visual_examples():
    frames_u8 = np.load(FRAMES_NPY)
    with open(SCRATCH / "sweep_5deg.json") as f:
        matches = json.load(f)

    # Pick 6 frames by mismatch percentile across the 40-frame 5-degree sweep:
    # p10, p30, p50, p70, p90, and worst (no cherry-picking).
    matches_sorted = sorted(matches, key=lambda m: m["mism_pct"])
    n_m = len(matches_sorted)
    pct_specs = [
        ("p10", 10),
        ("p30", 30),
        ("p50", 50),
        ("p70", 70),
        ("p90", 90),
        ("Worst", 100),
    ]
    chosen = [
        (label, matches_sorted[min(n_m - 1, round((pct / 100.0) * (n_m - 1)))])
        for label, pct in pct_specs
    ]

    fig, axes = plt.subplots(3, 6, figsize=(7.0, 3.35))
    row_titles = ["Original\n(64×48)", "Binary Match\n(scale 1)", "Vanilla Biomes\n(true-sampled)"]

    for col, (pct_label, entry) in enumerate(chosen):
        fr_u8 = frames_u8[entry["frame"]]
        fr_pm1 = np.where(fr_u8 >= 128, 1.0, -1.0)
        cx, cz, ang, mir, true_mism, bin64, rgb256 = best_aligned_sample(fr_pm1, entry)

        axes[0, col].imshow(fr_pm1, cmap="gray", vmin=-1, vmax=1, interpolation="nearest")
        axes[0, col].set_title(f"{pct_label} (Fr. {entry['frame']})", fontsize=7.0)

        axes[1, col].imshow(bin64, cmap="gray", vmin=-1, vmax=1, interpolation="nearest")
        axes[1, col].set_title(f"{true_mism:.1f}% mism", fontsize=7.0)

        axes[2, col].imshow(rgb256, interpolation="nearest")
        axes[2, col].set_xlabel(f"({int(cx)}, {int(cz)})\n{ang % 360:.0f}°", fontsize=6.2, labelpad=2)

        for r in range(3):
            axes[r, col].set_xticks([])
            axes[r, col].set_yticks([])
            for sp in axes[r, col].spines.values():
                sp.set_visible(True)
                sp.set_color("#888888")
                sp.set_linewidth(0.6)

        print(
            f"{pct_label:5s} Frame {entry['frame']:4d}: sweep={entry['mism_pct']:.2f}% | "
            f"true_sample={true_mism:.2f}% | ({int(cx)}, {int(cz)}) ang={ang%360:.0f} mir={mir}"
        )

    for r, rt in enumerate(row_titles):
        axes[r, 0].set_ylabel(rt, fontsize=7.5)

    fig.tight_layout(pad=0.35, w_pad=0.3, h_pad=0.35)
    out = FIG_DIR / "visual_matches.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    make_breakeven_plot()
    make_scale_plot()
    make_visual_examples()
