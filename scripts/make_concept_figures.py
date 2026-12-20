#!/usr/bin/env python3
"""Generate conceptual & data-driven vector PDF figures for paper/main.tex (Tasks 15-16)."""

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

FRAMES_NPY = ROOT / "data" / "frames" / "badapple_64x48.npy"
CROSSOVER_JSON = Path(
    "/home/sbyte/.gemini/antigravity-cli/brain/2dc606a5-8764-4f3a-8048-30fccde079cb/scratch/crossover_2048_12t.json"
)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8.0,
    "axes.titlesize": 8.0,
    "axes.labelsize": 8.0,
    "legend.fontsize": 6.8,
    "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def load_frame_matrix() -> np.ndarray:
    """Load all 6,572 frames binarized at threshold 128 as +/-1, shape (3072, N)."""
    raw = np.load(FRAMES_NPY)  # (N, 48, 64) uint8
    pm1 = np.where(raw >= 128, 1.0, -1.0).astype(np.float32)
    n, h, w = pm1.shape
    return pm1.reshape(n, h * w).T  # (3072, 6572)


def randomized_svd(A: np.ndarray, k: int = 100, q: int = 4, oversample: int = 20, seed: int = 42):
    """Halko-Martinsson-Tropp randomized thin SVD for top-k singular triplets."""
    rng = np.random.default_rng(seed)
    m, n = A.shape
    r = min(m, n, k + oversample)
    Omega = rng.standard_normal((n, r), dtype=np.float32)
    Y = A @ Omega
    Q, _ = np.linalg.qr(Y, mode="reduced")
    for _ in range(q):
        Z = A.T @ Q
        Q_z, _ = np.linalg.qr(Z, mode="reduced")
        Y = A @ Q_z
        Q, _ = np.linalg.qr(Y, mode="reduced")
    B = Q.T @ A  # (r, n)
    Ub, S, Vt = np.linalg.svd(B, full_matrices=False)
    U = Q @ Ub[:, :k]
    S = S[:k]
    Vt = Vt[:k, :]
    # Orient u_1 so its mean is positive (matches positive/white convention)
    if np.mean(U[:, 0]) < 0:
        U[:, 0] = -U[:, 0]
        Vt[0, :] = -Vt[0, :]
    return U, S, Vt


def make_fig_basis(U: np.ndarray, S: np.ndarray):
    """(a) Top 8 SVD basis images u_1..u_8 (2x4 grid, 3.4 in wide, diverging cmap centered at 0)."""
    fig, axes = plt.subplots(2, 4, figsize=(3.4, 1.85))
    for i, ax in enumerate(axes.flat):
        img = U[:, i].reshape(48, 64)
        vmax = float(np.max(np.abs(img)))
        ax.imshow(img, cmap="RdBu_r", vmin=-vmax, vmax=vmax, interpolation="nearest")
        ax.set_title(f"$u_{{{i+1}}}$ ($\\sigma={S[i]:.0f}$)", fontsize=6.6, pad=2.0)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color("#666666")
            sp.set_linewidth(0.5)

    fig.tight_layout(pad=0.25, w_pad=0.25, h_pad=0.35)
    out = FIG_DIR / "fig_basis.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def make_fig_recon(A: np.ndarray, U: np.ndarray, frame_idx: int = 1007):
    """(b) Original frame 1007 and rank-k reconstructions (k=1,2,5,10,20,40), 7.0 in wide."""
    f = A[:, frame_idx]
    f_norm = float(np.linalg.norm(f))
    ks = [1, 2, 5, 10, 20, 40]
    coeffs = U[:, : max(ks)].T @ f

    fig, axes = plt.subplots(1, 7, figsize=(7.0, 1.25))
    labels = ["(a)", "(b)", "(c)", "(d)", "(e)", "(f)", "(g)"]

    axes[0].imshow(f.reshape(48, 64), cmap="gray", vmin=-1.0, vmax=1.0, interpolation="nearest")
    axes[0].set_title(f"{labels[0]} Original", fontsize=7.2, pad=2.5)
    axes[0].set_xlabel(f"Frame {frame_idx}", fontsize=6.5, labelpad=2.0)

    for idx, k in enumerate(ks, start=1):
        fk = U[:, :k] @ coeffs[:k]
        rel_err = 100.0 * float(np.linalg.norm(f - fk)) / f_norm
        axes[idx].imshow(
            np.clip(fk.reshape(48, 64), -1.0, 1.0),
            cmap="gray",
            vmin=-1.0,
            vmax=1.0,
            interpolation="nearest",
        )
        axes[idx].set_title(f"{labels[idx]} $k={k}$", fontsize=7.2, pad=2.5)
        axes[idx].set_xlabel(f"err {rel_err:.1f}%", fontsize=6.5, labelpad=2.0)

    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color("#666666")
            sp.set_linewidth(0.5)

    fig.tight_layout(pad=0.25, w_pad=0.25)
    out = FIG_DIR / "fig_recon.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def make_fig_spectrum(A: np.ndarray, S: np.ndarray):
    """(c) Singular value decay (log y, first 100) + cumulative energy on twin axis (3.4 x 2.2 in)."""
    # Exact Frobenius norm squared for +/-1 matrix: every entry squared is 1
    total_energy = float(A.shape[0] * A.shape[1])
    cum_energy = 100.0 * np.cumsum(S.astype(np.float64) ** 2) / total_energy
    xs = np.arange(1, len(S) + 1)

    e20 = cum_energy[19]
    e40 = cum_energy[39]
    e100 = cum_energy[99]
    print(f"Spectrum energy: k=20 -> {e20:.1f}%, k=40 -> {e40:.1f}%, k=100 -> {e100:.1f}% | s1={S[0]:.1f}, s20={S[19]:.1f}, s40={S[39]:.1f}")

    fig, ax1 = plt.subplots(figsize=(3.4, 2.2))
    ax2 = ax1.twinx()
    ax2.spines["top"].set_visible(False)

    l1, = ax1.semilogy(xs, S, color="#1f4e79", lw=1.5, label="Singular value $\\sigma_i$")
    l2, = ax2.plot(xs, cum_energy, color="#b84a14", linestyle="--", lw=1.4, label="Cumulative energy (%)")

    for k, ek, xoff in [(20, e20, 3), (40, e40, 3)]:
        ax1.axvline(k, color="#666666", linestyle=":", lw=0.9)
        ax2.plot(k, ek, "o", color="#b84a14", ms=3.5, zorder=5)
        ax2.annotate(
            f"$k={k}$\n({ek:.1f}%)",
            xy=(k, ek),
            xytext=(k + xoff, ek - 15 if k == 20 else ek - 13),
            fontsize=6.5,
            color="#333333",
            arrowprops=dict(arrowstyle="-", color="#777777", lw=0.6),
        )

    ax1.set_xlim(1, 100)
    ax1.set_xlabel("Rank $i$")
    ax1.set_ylabel("Singular value $\\sigma_i$", color="#1f4e79")
    ax1.tick_params(axis="y", labelcolor="#1f4e79")
    ax1.grid(True, alpha=0.25, lw=0.5)

    ax2.set_ylim(0, 103)
    ax2.set_ylabel("Cumulative energy (%)", color="#b84a14")
    ax2.tick_params(axis="y", labelcolor="#b84a14")

    lines = [l1, l2]
    ax1.legend(lines, [l.get_label() for l in lines], loc="center right", frameon=True, framealpha=0.92)

    fig.tight_layout(pad=0.35)
    out = FIG_DIR / "fig_spectrum.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def make_fig_crossover():
    """(d) Crossover sweep at 2048^2, 12T, N=100 (3.4 x 2.4 in)."""
    with open(CROSSOVER_JSON) as f:
        rows = json.load(f)

    ks = np.array([r["k"] for r in rows], dtype=float)
    tot = np.array([r["tot_ms"] for r in rows], dtype=float)
    comb = np.array([r["comb_ms"] for r in rows], dtype=float)
    fft_ms = float(rows[0]["fft_ms"])
    k_flop = 1.25 * math.log2(2048 * 2048)  # 27.5

    # Interpolate crossing where SVD total meets tiled FFT
    k_cross = None
    for i in range(len(ks) - 1):
        if tot[i] <= fft_ms <= tot[i + 1]:
            t = (fft_ms - tot[i]) / (tot[i + 1] - tot[i])
            k_cross = ks[i] + t * (ks[i + 1] - ks[i])
            break

    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    ax.axhline(fft_ms, color="#a93226", linestyle="--", lw=1.35, label=f"Tiled FFT ({fft_ms:.2f} ms)")
    ax.plot(ks, tot, "o-", color="#1f4e79", lw=1.5, ms=3.5, label="SVD total")
    ax.plot(ks, comb, "s-.", color="#4a90b8", lw=1.15, ms=3.0, label="SVD combine only")
    ax.axvline(k_flop, color="#666666", linestyle=":", lw=1.0, label=f"Flop model $k^*\\approx {k_flop:.0f}$")

    if k_cross is not None:
        ax.plot(k_cross, fft_ms, "*", color="#111111", ms=8.5, zorder=6)
        ax.annotate(
            f"Measured\n$k\\approx {k_cross:.0f}$",
            xy=(k_cross, fft_ms),
            xytext=(k_cross - 58, fft_ms + 1.35),
            fontsize=6.8,
            fontweight="bold",
            arrowprops=dict(arrowstyle="->", color="#111111", lw=0.8),
        )
        print(f"Crossover: FFT={fft_ms:.2f} ms/f, measured k_cross={k_cross:.1f}, flop k*={k_flop:.1f}")

    ax.set_xlim(0, 250)
    ax.set_ylim(0, max(float(np.max(tot)), fft_ms) * 1.15)
    ax.set_xlabel("SVD rank $k$")
    ax.set_ylabel("Time per frame (ms, 12T)")
    ax.grid(True, alpha=0.25, lw=0.5)
    ax.legend(loc="lower right", frameon=True, framealpha=0.94, fontsize=6.4)

    fig.tight_layout(pad=0.35)
    out = FIG_DIR / "fig_crossover.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def make_fig_split():
    """(e) Frame-splitting mosaic curve: log(tiles) vs median & p90 mismatch (3.4 x 2.3 in)."""
    import csv

    csv_path = ROOT / "out" / "split_curve.csv"
    splits, tiles, meds, p90s = [], [], [], []
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            splits.append(row["split"])
            tiles.append(int(row["tiles"]))
            meds.append(float(row["median"]))
            p90s.append(float(row["p90"]))

    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    ax.semilogx(tiles, meds, "o-", color="#1f4e79", lw=1.5, ms=4.0, label="Median mismatch (%)")
    ax.semilogx(tiles, p90s, "s--", color="#b84a14", lw=1.35, ms=3.5, label="p90 mismatch (%)")

    ax.annotate(
        f"1×1 exact frame\n({meds[0]:.2f}%)",
        xy=(tiles[0], meds[0]),
        xytext=(tiles[0] * 1.12, 1.6),
        fontsize=6.6,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#111111", lw=0.8),
    )

    ax.set_xticks(tiles)
    ax.set_xticklabels([f"{t}\n({s})" if t in (1, 4, 16, 48) else str(t) for t, s in zip(tiles, splits)], fontsize=6.6)
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.set_xlim(0.85, max(tiles) * 1.25)
    ax.set_ylim(0, max(p90s) * 1.12)
    ax.set_xlabel("Sub-frames per frame (tiles, log scale)")
    ax.set_ylabel("Frame mismatch (%)")
    ax.grid(True, alpha=0.25, lw=0.5)
    ax.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=6.6)

    fig.tight_layout(pad=0.35)
    out = FIG_DIR / "fig_split.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


# Biome id -> RGB used by the video renderer (same table as core/src/biomes.rs).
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

# Sym8 -> (base_angle_deg for `badapple-mc sample` at theta=0, mirror, swapped_hw)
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


def make_fig_split_examples():
    """(f) 3x4 comparison for frames 4839 (p30), 1007 (p50), 5032 (p70): Orig | 1x1 | 2x2 | 4x4."""
    import subprocess

    RENDER_BIN = ROOT / "target" / "release" / "badapple-mc"

    scr = Path("/tmp/claude-1000/s/978890165353/scratchpad")
    m1 = {int(r["frame"]): r for r in json.load(open(scr / "eval_split_1x1.json"))}
    m2 = {int(r["frame"]): r for r in json.load(open(scr / "eval_split_2x2.json"))}
    m4 = {int(r["frame"]): r for r in json.load(open(scr / "eval_split_4x4.json"))}

    frames_u8 = np.load(FRAMES_NPY)
    target_frames = [(4839, "p30"), (1007, "p50"), (5032, "p70")]
    panel_scale = 3
    pw, ph = 64 * panel_scale, 48 * panel_scale
    sample_scale = 4.0 / panel_scale
    half_map = 1024.0

    def sample_tile_rgb(cx, cz, ang, mir, out_w, out_h):
        proc = subprocess.Popen(
            [str(RENDER_BIN), "sample", "--width", str(out_w), "--height", str(out_h)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )
        q = f"{cx:.2f} {cz:.2f} {ang:.1f} {sample_scale:.6f} {mir}\n"
        proc.stdin.write(q.encode("ascii"))
        proc.stdin.flush()
        raw = proc.stdout.read(out_w * out_h)
        proc.stdin.close()
        proc.wait()
        ids = np.frombuffer(raw, dtype=np.uint8).reshape((out_h, out_w))
        return BIOME_LUT[ids]

    def render_entry_rgb(entry, split_r, split_c):
        if split_r == 1 and split_c == 1:
            key = "pos" if entry["pos"]["mism_pct"] <= entry["neg"]["mism_pct"] else "neg"
            ch = entry[key]
            ang, mir, swapped = SYM_MAP[ch["sym"]]
            hr, wr = (64, 48) if swapped else (48, 64)
            cx = (ch["x"] + (wr - 1) / 2.0 - half_map) * 4.0
            cz = (ch["y"] + (hr - 1) / 2.0 - half_map) * 4.0
            rgb = sample_tile_rgb(cx, cz, ang, mir, pw, ph)
            return rgb, float(ch["mism_pct"])

        n_t = split_r * split_c
        th, tw = 48 // split_r, 64 // split_c
        tph, tpw = ph // split_r, pw // split_c
        pos_m = sum(t["pos"]["mism_pct"] for t in entry["tiles"]) / n_t
        neg_m = sum(t["neg"]["mism_pct"] for t in entry["tiles"]) / n_t
        key = "pos" if pos_m <= neg_m else "neg"
        mism = min(pos_m, neg_m)

        proc = subprocess.Popen(
            [str(RENDER_BIN), "sample", "--width", str(tpw), "--height", str(tph)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )
        canvas = np.zeros((ph, pw, 3), dtype=np.uint8)
        for t in entry["tiles"]:
            r, c = int(t["r"]), int(t["c"])
            ch = t[key]
            ang, mir, swapped = SYM_MAP[ch["sym"]]
            hr, wr = (tw, th) if swapped else (th, tw)
            cx = (ch["x"] + (wr - 1) / 2.0 - half_map) * 4.0
            cz = (ch["y"] + (hr - 1) / 2.0 - half_map) * 4.0
            q = f"{cx:.2f} {cz:.2f} {ang:.1f} {sample_scale:.6f} {mir}\n"
            proc.stdin.write(q.encode("ascii"))
            proc.stdin.flush()
            raw = proc.stdout.read(tpw * tph)
            ids = np.frombuffer(raw, dtype=np.uint8).reshape((tph, tpw))
            canvas[r * tph : (r + 1) * tph, c * tpw : (c + 1) * tpw, :] = BIOME_LUT[ids]
        proc.stdin.close()
        proc.wait()

        # Subtle 1px grid lines so mosaic seams are honest and clear
        for r in range(1, split_r):
            canvas[r * tph, :, :] = (210, 210, 210)
        for c in range(1, split_c):
            canvas[:, c * tpw, :] = (210, 210, 210)
        return canvas, float(mism)

    fig, axes = plt.subplots(3, 4, figsize=(7.0, 4.1))
    col_headers = ["Original (64×48)", "1×1 exact", "2×2 mosaic", "4×4 mosaic"]

    for row_i, (fr_idx, pct_lbl) in enumerate(target_frames):
        orig = np.where(frames_u8[fr_idx] >= 128, 255, 0).astype(np.uint8)
        axes[row_i, 0].imshow(orig, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        axes[row_i, 0].set_ylabel(f"{pct_lbl}\n(Fr. {fr_idx})", fontsize=7.5)

        rgb1, m1_pct = render_entry_rgb(m1[fr_idx], 1, 1)
        rgb2, m2_pct = render_entry_rgb(m2[fr_idx], 2, 2)
        rgb4, m4_pct = render_entry_rgb(m4[fr_idx], 4, 4)

        for col_i, (rgb, mp) in enumerate([(rgb1, m1_pct), (rgb2, m2_pct), (rgb4, m4_pct)], start=1):
            axes[row_i, col_i].imshow(rgb, interpolation="nearest")
            axes[row_i, col_i].set_xlabel(f"{mp:.2f}% mism", fontsize=7.0, labelpad=2.0)

        for col_i in range(4):
            axes[row_i, col_i].set_xticks([])
            axes[row_i, col_i].set_yticks([])
            for sp in axes[row_i, col_i].spines.values():
                sp.set_visible(True)
                sp.set_color("#666666")
                sp.set_linewidth(0.6)

    for col_i, hdr in enumerate(col_headers):
        axes[0, col_i].set_title(hdr, fontsize=8.0, pad=4.0)

    fig.tight_layout(pad=0.35, w_pad=0.3, h_pad=0.45)
    out = FIG_DIR / "fig_split_examples.png"
    fig.savefig(out, dpi=250, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


MAP_NPY = ROOT / "data" / "maps" / "ids_NEWEST_seed1_s4_n2048.npy"
OCEAN_IDS = [0, 10, 24, 44, 45, 46, 47, 48, 49, 50]


def make_fig_svdmix(A: np.ndarray, U: np.ndarray, frame_idx: int = 1007, k: int = 20):
    """Fig. 'svdflow': the SVD matcher as images. Top row: a frame as a weighted sum of basis
    images ('eigenframes'). Bottom row: the same weights applied to the FFT correlation map of
    each basis image. Same crop and frame as the FFT pipeline figure."""
    import matplotlib.patches as mpatches
    from matplotlib.colors import ListedColormap

    ids = np.load(MAP_NPY)
    y0, x0 = 1332, 1050
    S = np.where(np.isin(ids[y0 : y0 + 128, x0 : x0 + 128], OCEAN_IDS), -1.0, 1.0)
    H, W = S.shape
    h, w = 48, 64
    hv, wv = H - h + 1, W - w + 1
    FS = np.fft.fft2(S)

    def corr(B):
        P = np.zeros((H, W))
        P[:h, :w] = np.asarray(B, dtype=np.float64).reshape(h, w)
        return np.fft.ifft2(FS * np.conj(np.fft.fft2(P))).real

    f = A[:, frame_idx].astype(np.float64)
    c = U[:, :k].T @ f                      # coordinates c_i = U_k^T f_i
    f_tilde = U[:, :k] @ c                  # frame rebuilt from k patterns
    Ms = [corr(U[:, j]) for j in range(k)]  # M_j = corr(S, B_j) via FFT
    C_tilde = sum(c[j] * Ms[j] for j in range(k))
    C_exact = corr(f)
    # Linearity (Step 1): mixing the k maps equals correlating with the rebuilt frame.
    assert np.allclose(C_tilde[:hv, :wv], corr(f_tilde)[:hv, :wv], atol=1e-3)

    inv = np.ones((H, W), dtype=bool)
    inv[:hv, :wv] = False
    cmap_div = plt.get_cmap("RdBu_r").copy()
    cmap_div.set_bad("#d9d9d9")
    cmap_heat = plt.get_cmap("YlOrRd").copy()
    cmap_heat.set_bad("#d9d9d9")
    green = "#00a040"

    Wd, Hd = 7.0, 2.7
    fig = plt.figure(figsize=(Wd, Hd))
    pw = 0.66           # panel width (in)
    gap = 0.235         # gap between panels (in)
    left = 0.12
    xs = [left + i * (pw + gap) for i in range(8)]
    yc_top, yc_bot = 1.95, 0.66
    fh = pw * h / w     # frame panel height
    shown = [0, 1, 2, k - 1]   # B_1, B_2, B_3, B_k
    cols = {"f": 0, 0: 1, 1: 2, 2: 3, "dots": 4, k - 1: 5, "sum": 6, "exact": 7}

    def ax_at(col, yc, height, width=pw):
        a = fig.add_axes([xs[col] / Wd, (yc - height / 2) / Hd, width / Wd, height / Hd])
        a.set_xticks([]); a.set_yticks([])
        for sp in a.spines.values():
            sp.set_visible(True); sp.set_color("#666666"); sp.set_linewidth(0.5)
        return a

    def vsym(x):
        m_ = np.abs(x).max()
        return -m_, m_

    def frame_img(a, vec):
        a.imshow(vec.reshape(h, w), cmap="gray", vmin=-1, vmax=1, interpolation="nearest")

    def heat(a, Cmap_, cmap, vmin, vmax):
        a.imshow(np.ma.masked_array(Cmap_, mask=inv), cmap=cmap, vmin=vmin, vmax=vmax,
                 interpolation="nearest")

    tfs = 6.8
    # ---- top row: frame as a recipe of basis images
    a = ax_at(cols["f"], yc_top, fh); frame_img(a, f)
    a.set_title(r"frame $f_i$", fontsize=tfs, pad=2.5)
    for j in shown:
        a = ax_at(cols[j], yc_top, fh)
        Bj = U[:, j].reshape(h, w)
        lo, hi = vsym(Bj)
        a.imshow(Bj, cmap="RdBu_r", vmin=lo, vmax=hi, interpolation="nearest")
        a.set_title(rf"$c_{{i{j + 1}}}={c[j]:+.1f}$" + r"$\,\times$", fontsize=tfs, pad=2.5)
        # basis image name under the panel
        a.set_xlabel(rf"$B_{{{j + 1}}}$", fontsize=tfs, labelpad=1.5)
    a = ax_at(cols["sum"], yc_top, fh); frame_img(a, f_tilde)
    a.set_title(rf"$\tilde f_i$ ($k={k}$)", fontsize=tfs, pad=2.5)

    # ---- bottom row: same weights on the correlation map of each basis image
    a = ax_at(cols["f"], yc_bot, pw)
    a.imshow(S, cmap=ListedColormap(["#1b3b6f", "#e6d3a7"]), vmin=-1, vmax=1, interpolation="nearest")
    a.set_title(r"map $S$", fontsize=tfs, pad=2.5)
    for j in shown:
        a = ax_at(cols[j], yc_bot, pw)
        lo, hi = vsym(Ms[j][:hv, :wv])
        heat(a, Ms[j], cmap_div, lo, hi)
        a.set_title(rf"$c_{{i{j + 1}}}\!\times\! M_{{{j + 1}}}$", fontsize=tfs, pad=2.5)
    vmin, vmax = float(C_exact[:hv, :wv].min()), float(C_exact[:hv, :wv].max())
    a = ax_at(cols["sum"], yc_bot, pw); heat(a, C_tilde, cmap_heat, vmin, vmax)
    ty, tx = np.unravel_index(int(np.argmax(C_tilde[:hv, :wv])), (hv, wv))
    a.add_patch(mpatches.Circle((tx, ty), radius=6, fill=False, edgecolor=green, linewidth=1.3))
    a.set_title(r"$\tilde C_i=\sum_j c_{ij}M_j$", fontsize=tfs, pad=2.5)
    a = ax_at(cols["exact"], yc_bot, pw); heat(a, C_exact, cmap_heat, vmin, vmax)
    ey, ex = np.unravel_index(int(np.argmax(C_exact[:hv, :wv])), (hv, wv))
    a.add_patch(mpatches.Circle((ex, ey), radius=6, fill=False, edgecolor=green, linewidth=1.3))
    a.set_title(r"exact $C_i$", fontsize=tfs, pad=2.5)

    # ---- operators and arrows (figure coordinates)
    def mid_gap(c0, c1):
        return (xs[c0] + pw + xs[c1]) / 2 / Wd

    ops_top = [(0, 1, r"$\approx$"), (1, 2, "+"), (2, 3, "+"), (3, 4, "+"), (4, 5, "+"), (5, 6, "=")]
    for c0, c1, t in ops_top:
        fig.text(mid_gap(c0, c1), yc_top / Hd, t, ha="center", va="center", fontsize=8.5)
    ops_bot = [(1, 2, "+"), (2, 3, "+"), (3, 4, "+"), (4, 5, "+"), (5, 6, "=")]
    for c0, c1, t in ops_bot:
        fig.text(mid_gap(c0, c1), yc_bot / Hd, t, ha="center", va="center", fontsize=8.5)
    fig.text(mid_gap(6, 7), yc_bot / Hd, "vs.", ha="center", va="center", fontsize=6.8)
    fig.text((xs[4] + pw / 2) / Wd, yc_top / Hd, r"$\cdots$", ha="center", va="center", fontsize=9)
    fig.text((xs[4] + pw / 2) / Wd, yc_bot / Hd, r"$\cdots$", ha="center", va="center", fontsize=9)

    y_arr_top = (yc_top - fh / 2 - 0.2) / Hd
    y_arr_bot = (yc_bot + pw / 2 + 0.2) / Hd
    for j in shown:
        xm = (xs[cols[j]] + pw / 2) / Wd
        fig.add_artist(mpatches.FancyArrowPatch((xm, y_arr_top), (xm, y_arr_bot), transform=fig.transFigure,
                                                arrowstyle="-|>", mutation_scale=6, lw=0.8, color="#222222"))
        fig.text(xm + 0.012, (y_arr_top + y_arr_bot) / 2, "correlate\nwith $S$\n(FFT)", ha="left", va="center",
                 fontsize=5.8, linespacing=1.05)
    # arrow from S up to the bottom row is implicit; note that S is used in every correlation
    out = FIG_DIR / "fig_svdmix.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}; peak tilde {(ty, tx)} vs exact {(ey, ex)}; max|C-Ct|={np.abs(C_exact - C_tilde)[:hv,:wv].max():.0f}")


def make_fig_render(A: np.ndarray, frame_idx: int = 1082, alpha_deg: float = 25.0):
    """Fig. 'rotation': where the rotation happens. (a) search stage: the small frame is rotated
    (bilinear + threshold, mask mu=0 outside) and slid over the stored, unrotated 1:4 map.
    (b) render stage: the output pixel lattice is rotated in world coordinates, rounded to blocks,
    and the world generator is queried at scale 1. Real data throughout."""
    import subprocess
    import matplotlib.patches as mpatches
    import matplotlib.patheffects as pe
    from matplotlib.colors import ListedColormap

    COL_OCEAN, COL_LAND, ORANGE, GREEN, RED = "#1b3b6f", "#e6d3a7", "#ff8c00", "#00a040", "#c0392b"
    cmap2 = ListedColormap([COL_OCEAN, COL_LAND])
    ids = np.load(MAP_NPY)
    oc_map = lambda a: np.where(np.isin(a, OCEAN_IDS), -1.0, 1.0)
    al = np.deg2rad(alpha_deg)
    ca, sa = np.cos(al), np.sin(al)
    h, w = 48, 64
    F = A[:, frame_idx].reshape(h, w).astype(np.float64)

    # ---- (a) rotated, thresholded, masked frame in an 80x80 box (same direction as the render stage)
    n = 80
    ii, jj = np.mgrid[0:n, 0:n]
    dz, dx = ii - (n - 1) / 2, jj - (n - 1) / 2         # box coordinates (z down, x right)
    du = ca * dx + sa * dz                              # source = R(-alpha) (dx, dz)
    dv = -sa * dx + ca * dz
    sx, sy = du + (w - 1) / 2, dv + (h - 1) / 2
    inside = (sx >= 0) & (sx <= w - 1) & (sy >= 0) & (sy <= h - 1)
    x0i = np.clip(np.floor(sx).astype(int), 0, w - 2); y0i = np.clip(np.floor(sy).astype(int), 0, h - 2)
    fx, fy = np.clip(sx - x0i, 0, 1), np.clip(sy - y0i, 0, 1)
    val = ((1 - fy) * ((1 - fx) * F[y0i, x0i] + fx * F[y0i, x0i + 1])
           + fy * ((1 - fx) * F[y0i + 1, x0i] + fx * F[y0i + 1, x0i + 1]))
    T = np.where(inside, np.where(val >= 0, 1.0, -1.0), 0.0)      # +-1 inside, 0 (weight mu=0) outside

    # best offset of this masked template on the Fig.-11 map crop (real correlation)
    y0, x0 = 1332, 1050
    S = oc_map(ids[y0 : y0 + 128, x0 : x0 + 128])
    H, W = S.shape
    P = np.zeros((H, W)); P[:n, :n] = T
    C = np.fft.ifft2(np.fft.fft2(S) * np.conj(np.fft.fft2(P))).real[: H - n + 1, : W - n + 1]
    by, bx = np.unravel_index(int(np.argmax(C)), C.shape)

    # ---- (b) real world patch: 6x6 stored cells and the 24x24 blocks under them
    r0, c0 = 1431, 1122
    cells = oc_map(ids[r0 : r0 + 6, c0 : c0 + 6])
    cxw, czw = (c0 - 1024) * 4 + 11.5, (r0 - 1024) * 4 + 11.5
    raw = subprocess.run([str(ROOT / "target" / "release" / "badapple-mc"), "sample", "--width", "24", "--height", "24"],
                         input=f"{cxw} {czw} 0 1 0\n".encode(), capture_output=True, check=True).stdout
    blocks = oc_map(np.frombuffer(raw, np.uint8).reshape(24, 24))
    # rotated output lattice: spacing 4/3 block (192x144 panel for a 64x48 frame), rotated by alpha
    nu, nv, sp = 12, 9, 4.0 / 3.0
    uu, vv = np.meshgrid((np.arange(nu) - (nu - 1) / 2) * sp, (np.arange(nv) - (nv - 1) / 2) * sp)
    px = 11.5 + ca * uu - sa * vv
    pz = 11.5 + sa * uu + ca * vv
    rx, rz = np.clip(np.rint(px).astype(int), 0, 23), np.clip(np.rint(pz).astype(int), 0, 23)
    dot_val = blocks[rz, rx]

    Wd, Hd = 7.0, 2.02
    fig = plt.figure(figsize=(Wd, Hd))
    def axin(x0_, y0_, w_, h_):
        a = fig.add_axes([x0_ / Wd, y0_ / Hd, w_ / Wd, h_ / Hd])
        a.set_xticks([]); a.set_yticks([])
        for sp_ in a.spines.values():
            sp_.set_visible(True); sp_.set_color("#666666"); sp_.set_linewidth(0.5)
        return a
    lab = dict(fontsize=5.8, labelpad=2.0, linespacing=1.1)
    yc = 0.93

    # A1: frame
    a1 = axin(0.08, yc - 0.265, 0.70, 0.53)
    a1.imshow(F, cmap="gray", vmin=-1, vmax=1, interpolation="nearest")
    a1.set_xlabel("frame $F$ ($\\pm 1$,\n$64\\times 48$)", **lab)
    # A2: rotated + masked
    a2 = axin(1.16, yc - 0.35, 0.70, 0.70)
    cm3 = ListedColormap(["#111111", "#d9d9d9", "#f4f4f4"])
    a2.imshow(T, cmap=cm3, vmin=-1, vmax=1, interpolation="nearest")
    a2.set_xlabel("rotated by $\\alpha$, thresholded;\ngray: weight $\\mu=0$ ($80\\times 80$)", **lab)
    # A3: stored map with the template
    a3 = axin(2.27, yc - 0.46, 0.92, 0.92)
    a3.imshow(S, cmap=cmap2, vmin=-1, vmax=1, interpolation="nearest")
    a3.contour(np.arange(bx, bx + n), np.arange(by, by + n), np.where(T == 0, 0.5, T), levels=[0.0],
               colors=ORANGE, linewidths=0.7)
    # footprint of the rotated rectangle
    corners = np.array([[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2]])
    rc = np.stack([ca * corners[:, 0] - sa * corners[:, 1], sa * corners[:, 0] + ca * corners[:, 1]], 1)
    cxb, czb = bx + (n - 1) / 2, by + (n - 1) / 2
    a3.add_patch(mpatches.Polygon(rc + [cxb, czb], closed=True, fill=False, edgecolor=GREEN, linewidth=0.9))
    a3.set_xlim(-0.5, 127.5); a3.set_ylim(127.5, -0.5)
    a3.set_xlabel("slid over the stored map,\nwhich is never rotated", **lab)

    # B1: stored cells
    b1 = axin(3.74, yc - 0.70, 1.40, 1.40)
    b1.imshow(cells, cmap=cmap2, vmin=-1, vmax=1, interpolation="nearest")
    for k_ in range(1, 6):
        b1.axvline(k_ - 0.5, color="white", lw=0.4, alpha=0.7); b1.axhline(k_ - 0.5, color="white", lw=0.4, alpha=0.7)
    b1.set_xlabel("stored map: 6$\\times$6 cells,\none cell = 4$\\times$4 blocks", **lab)
    # B2: blocks + lattice
    b2 = axin(5.46, yc - 0.70, 1.40, 1.40)
    b2.imshow(blocks, cmap=cmap2, vmin=-1, vmax=1, interpolation="nearest")
    for k_ in range(1, 6):
        b2.axvline(4 * k_ - 0.5, color="white", lw=0.4, alpha=0.7); b2.axhline(4 * k_ - 0.5, color="white", lw=0.4, alpha=0.7)
    b2.scatter(px.ravel(), pz.ravel(), s=5, c=np.where(dot_val.ravel() < 0, COL_OCEAN, COL_LAND),
               edgecolors="#111111", linewidths=0.35, zorder=3)
    # one dot's rounding: outline the block it lands in
    d_idx = int(np.argmin(np.abs(pz - 12.5).ravel() + 0.02 * np.abs(px - 5).ravel()))
    qx, qz = rx.ravel()[d_idx], rz.ravel()[d_idx]
    b2.add_patch(mpatches.Rectangle((qx - 0.5, qz - 0.5), 1, 1, fill=False, edgecolor="#111111", linewidth=0.9, zorder=4))
    # lattice axes (u, v) at the lattice corner and the angle alpha
    p0 = np.array([px[0, 0], pz[0, 0]])
    halo = [pe.withStroke(linewidth=1.6, foreground="white")]
    b2.add_patch(mpatches.FancyArrowPatch(tuple(p0), tuple(p0 + 4.2 * np.array([ca, sa])), arrowstyle="-|>",
                                          mutation_scale=5, color=RED, lw=0.9, zorder=5, path_effects=halo))
    b2.add_patch(mpatches.FancyArrowPatch(tuple(p0), tuple(p0 + 4.2 * np.array([-sa, ca])), arrowstyle="-|>",
                                          mutation_scale=5, color=RED, lw=0.9, zorder=5, path_effects=halo))
    b2.plot([p0[0], p0[0] + 4.6], [p0[1], p0[1]], color=RED, lw=0.5, ls=(0, (2, 1.5)), zorder=5)
    b2.text(*(p0 + 4.8 * np.array([ca, sa]) + [0.3, 0.3]), "$u$", color=RED, fontsize=6.2, zorder=6, path_effects=halo)
    b2.text(*(p0 + 4.8 * np.array([-sa, ca]) + [-0.6, 0.4]), "$v$", color=RED, fontsize=6.2, zorder=6, path_effects=halo)
    b2.text(p0[0] + 2.6, p0[1] + 0.9, "$\\alpha$", color=RED, fontsize=5.6, zorder=6, path_effects=halo)
    b2.set_xlim(-0.5, 23.5); b2.set_ylim(23.5, -0.5)
    b2.set_xlabel("world blocks under it, real borders;\nrotated output lattice (dots)", **lab)
    # world axes
    for a_ in (b1, b2):
        a_.annotate("", xy=(1.0, 1.045), xytext=(0.0, 1.045), xycoords="axes fraction", textcoords="axes fraction",
                    arrowprops=dict(arrowstyle="-|>", lw=0.6, color="#333333", mutation_scale=4), annotation_clip=False)
        a_.text(1.0, 1.06, "$x$", transform=a_.transAxes, fontsize=5.8, ha="right", va="bottom")
        a_.annotate("", xy=(-0.045, 0.0), xytext=(-0.045, 1.0), xycoords="axes fraction", textcoords="axes fraction",
                    arrowprops=dict(arrowstyle="-|>", lw=0.6, color="#333333", mutation_scale=4), annotation_clip=False)
        a_.text(-0.06, 0.0, "$z$", transform=a_.transAxes, fontsize=5.8, ha="right", va="top")

    # headers and arrows
    fig.text(1.66 / Wd, 1.90 / Hd, "(a) search: the frame is rotated, the map is not", ha="center", fontsize=6.6, weight="bold")
    fig.text(5.30 / Wd, 1.90 / Hd, "(b) render: the sampling lattice is rotated in the world", ha="center", fontsize=6.6, weight="bold")
    def arrow(xa, xb, txt):
        fig.add_artist(mpatches.FancyArrowPatch((xa / Wd, yc / Hd), (xb / Wd, yc / Hd), transform=fig.transFigure,
                                                arrowstyle="-|>", mutation_scale=6, lw=0.8, color="#222222"))
        fig.text((xa + xb) / 2 / Wd, (yc + 0.07) / Hd, txt, ha="center", va="bottom", fontsize=5.4, linespacing=1.05)
    arrow(0.82, 1.12, "rotate\nby $\\alpha$")
    arrow(1.90, 2.23, "slide,\ncount")
    fig.add_artist(mpatches.FancyArrowPatch((3.27 / Wd, yc / Hd), (3.64 / Wd, yc / Hd), transform=fig.transFigure,
                                            arrowstyle="-|>", mutation_scale=6, lw=0.8, color="#222222"))
    fig.text(3.455 / Wd, (yc + 0.07) / Hd, "winner", ha="center", va="bottom", fontsize=5.4)
    fig.text(5.28 / Wd, (yc + 0.03) / Hd, "", fontsize=5)
    fig.add_artist(mpatches.FancyArrowPatch((5.18 / Wd, yc / Hd), (5.43 / Wd, yc / Hd), transform=fig.transFigure,
                                            arrowstyle="-|>", mutation_scale=5, lw=0.7, color="#555555", ls=":"))
    out = FIG_DIR / "fig_rotation_stages.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}; best offset ({by},{bx}) alpha={alpha_deg}")


if __name__ == "__main__":
    A = load_frame_matrix()
    U, S, _ = randomized_svd(A, k=100, q=4, oversample=20, seed=42)
    make_fig_basis(U, S)
    make_fig_recon(A, U, frame_idx=1007)
    make_fig_svdmix(A, U, frame_idx=1007, k=20)
    make_fig_render(A, frame_idx=1082, alpha_deg=25.0)
    make_fig_spectrum(A, S)
    make_fig_crossover()
    if (ROOT / "out" / "split_curve.csv").exists():
        make_fig_split()
