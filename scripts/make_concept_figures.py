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


def make_fig_split_examples():
    """(f) 3x4 comparison for frames 4839 (p30), 1007 (p50), 5032 (p70): Orig | 1x1 | 2x2 | 4x4."""
    import subprocess
    import sys

    sys.path.insert(0, str(ROOT / "scripts"))
    from render_video import BIOME_LUT, RENDER_BIN, SYM_MAP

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
            [str(RENDER_BIN), "batch", "NEWEST", "1", str(out_w), str(out_h)],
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
            [str(RENDER_BIN), "batch", "NEWEST", "1", str(tpw), str(tph)],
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


if __name__ == "__main__":
    A = load_frame_matrix()
    U, S, _ = randomized_svd(A, k=100, q=4, oversample=20, seed=42)
    make_fig_basis(U, S)
    make_fig_recon(A, U, frame_idx=1007)
    make_fig_spectrum(A, S)
    make_fig_crossover()
    if (ROOT / "out" / "split_curve.csv").exists():
        make_fig_split()
