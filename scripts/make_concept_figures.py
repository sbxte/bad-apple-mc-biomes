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


if __name__ == "__main__":
    A = load_frame_matrix()
    U, S, _ = randomized_svd(A, k=100, q=4, oversample=20, seed=42)
    make_fig_basis(U, S)
    make_fig_recon(A, U, frame_idx=1007)
    make_fig_spectrum(A, S)
    make_fig_crossover()
