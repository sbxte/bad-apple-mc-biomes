#!/usr/bin/env python3
"""Generate pedagogical Fourier / DFT / FFT figures for paper/main.tex (Tasks 37-42)."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

MAP_NPY = ROOT / "data" / "maps" / "ids_NEWEST_seed1_s4_n2048.npy"
FRAMES_NPY = ROOT / "data" / "frames" / "badapple_64x48.npy"
OCEAN_IDS = [0, 10, 24, 44, 45, 46, 47, 48, 49, 50]

# Consistent palette across all Round 7 figures
COL_SIG = "#1f3a93"   # signal x (dark blue)
COL_WAVE = "#d9731a"  # wave / template y (orange)
COL_POS = "#2e8b57"   # positive product (green)
COL_NEG = "#c0392b"   # negative product (red)
COL_EVEN = "#c0392b"  # even samples (red)
COL_ODD = "#1f77b4"   # odd samples (blue)
COL_OCEAN = "#1b3b6f" # ocean (-1)
COL_LAND = "#e6d3a7"  # land (+1)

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


def make_fig_dot_hist():
    """Task 37: Dot product as a histogram of +/-1 pixel agreements (3.4 x 2.6 in)."""
    rng = np.random.default_rng(12)
    n = 16
    x = rng.choice([-1, 1], size=n)
    y = x.copy()
    # Flip 4 indices (25% disagree, 75% agree)
    flip_idx = [2, 6, 11, 14]
    y[flip_idx] *= -1

    h = x * y
    dot_val = int(np.sum(h))
    n_agree = int(np.sum(h > 0))
    n_diff = int(np.sum(h < 0))
    mism = (n - dot_val) // 2
    assert mism == n_diff == 4 and dot_val == n_agree - n_diff == 8

    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(3.4, 2.6), gridspec_kw={"height_ratios": [1.0, 1.45]}
    )

    # Top panel: aligned +/-1 cells for x and y
    grid = np.vstack([x, y])
    cmap_bw = ListedColormap(["#2b2b2b", "#f4f4f4"])
    ax_top.imshow(grid, cmap=cmap_bw, vmin=-1, vmax=1, aspect="auto")
    for r in range(2):
        for c in range(n):
            val = grid[r, c]
            txt_col = "#111111" if val > 0 else "#f4f4f4"
            ax_top.text(c, r, "+" if val > 0 else "−", ha="center", va="center", fontsize=6.8, color=txt_col, fontweight="bold")
    for c in range(n + 1):
        ax_top.axvline(c - 0.5, color="#888888", lw=0.4)
    ax_top.axhline(0.5, color="#888888", lw=0.6)
    ax_top.set_yticks([0, 1])
    ax_top.set_yticklabels(["$x$", "$y$"], fontsize=8.0)
    ax_top.set_xticks([])
    ax_top.set_xlim(-0.5, n - 0.5)
    for sp in ax_top.spines.values():
        sp.set_visible(True)
        sp.set_color("#666666")
        sp.set_linewidth(0.6)

    # Bottom panel: bar chart of h_i = x_i * y_i
    xs = np.arange(n)
    colors = [COL_POS if v > 0 else COL_NEG for v in h]
    ax_bot.bar(xs, h, width=0.68, color=colors, edgecolor="none")
    ax_bot.axhline(0, color="#333333", lw=0.7)
    ax_bot.set_xlim(-0.5, n - 0.5)
    ax_bot.set_ylim(-1.45, 1.75)
    ax_bot.set_xticks([0, 4, 8, 12, 15])
    ax_bot.set_yticks([-1, 0, 1])
    ax_bot.set_xlabel("Index $i$")
    ax_bot.set_ylabel("$h_i = x_i y_i$")
    ax_bot.text(
        0.5,
        1.22,
        f"$\\mathrm{{sum}} = \\langle x, y \\rangle = {n_agree} - {n_diff} = +{dot_val}$"
        f"    |    mismatches $= (16 - {dot_val})/2 = {mism}$",
        ha="center",
        va="bottom",
        fontsize=6.4,
        transform=ax_bot.get_yaxis_transform(),
    )

    fig.tight_layout(pad=0.35, h_pad=0.35)
    out = FIG_DIR / "fig_dot_hist.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def make_fig_dft_wave():
    """Task 38: k-th DFT coefficient as agreement with a cosine wave (3.4 x 3.4 in)."""
    rng = np.random.default_rng(7)
    n = 16
    ns = np.arange(n)
    x = np.cos(2.0 * np.pi * 2 * ns / n) + 0.18 * rng.standard_normal(n)
    X = np.fft.fft(x)

    fig, axes = plt.subplots(2, 2, figsize=(3.4, 3.4), sharex=True)
    t_fine = np.linspace(0, n - 1, 200)

    for col, k in enumerate([2, 5]):
        wave = np.cos(2.0 * np.pi * k * ns / n)
        wave_fine = np.cos(2.0 * np.pi * k * t_fine / n)
        prod = x * wave
        re_xk = float(np.real(X[k]))
        assert abs(re_xk - float(np.sum(prod))) < 1e-10

        ax1 = axes[0, col]
        ax1.axhline(0, color="#888888", lw=0.5)
        ax1.plot(t_fine, wave_fine, color=COL_WAVE, lw=1.0, alpha=0.85, label="$\\cos$")
        markerline, stemlines, _ = ax1.stem(ns, x, basefmt=" ")
        plt.setp(stemlines, color=COL_SIG, linewidth=0.9)
        plt.setp(markerline, color=COL_SIG, markersize=2.8)
        ax1.plot(ns, wave, "o", color=COL_WAVE, ms=2.2)
        ax1.set_title(f"$k = {k}$", fontsize=8.0, pad=3.0)
        ax1.set_ylim(-1.55, 1.55)
        ax1.set_yticks([-1, 0, 1])

        ax2 = axes[1, col]
        ax2.axhline(0, color="#333333", lw=0.6)
        bar_cols = [COL_POS if v >= 0 else COL_NEG for v in prod]
        ax2.bar(ns, prod, width=0.68, color=bar_cols)
        ax2.set_ylim(-1.45, 1.65)
        ax2.set_yticks([-1, 0, 1])
        ax2.set_xticks([0, 4, 8, 12, 15])
        ax2.set_xlabel("$n$")
        ax2.text(
            0.5,
            0.93,
            f"$\\mathrm{{Re}}\\,X_{{{k}}} = {re_xk:+.2f}$",
            ha="center",
            va="top",
            fontsize=6.8,
            fontweight="bold",
            transform=ax2.transAxes,
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#cccccc", alpha=0.9),
        )

    axes[0, 0].set_ylabel("$x_n$ & wave")
    axes[1, 0].set_ylabel("$x_n \\cos(\\cdot)$")
    axes[0, 1].set_yticklabels([])
    axes[1, 1].set_yticklabels([])

    fig.tight_layout(pad=0.35, w_pad=0.35, h_pad=0.35)
    out = FIG_DIR / "fig_dft_wave.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out} (Re X_2={np.real(X[2]):+.2f}, Re X_5={np.real(X[5]):+.2f})")


def make_fig_dft_shift():
    """Task 39: Shifting a signal rotates its DFT phasor without changing length (3.4 x 2.6 in)."""
    n = 16
    k = 2
    s = 3
    ns = np.arange(n)
    # Signal with strong k=2 component (phase offset so original phasor is at +20 deg)
    x = np.cos(2.0 * np.pi * k * ns / n - np.deg2rad(20.0)) + 0.25 * np.cos(2.0 * np.pi * 1 * ns / n)
    x_sh = np.roll(x, s)

    X = np.fft.fft(x)
    X_sh = np.fft.fft(x_sh)
    # Numeric verification of DFT shift theorem: X_shifted[k] = X[k] * exp(-2j*pi*k*s/N)
    rot_factor = np.exp(-2j * np.pi * k * s / n)
    assert np.allclose(X_sh[k], X[k] * rot_factor, atol=1e-12)

    z0 = X[k] / abs(X[k])
    z1 = X_sh[k] / abs(X_sh[k])
    ang0 = float(np.degrees(np.angle(z0)))
    ang1 = float(np.degrees(np.angle(z1)))
    delta_deg = -360.0 * k * s / n  # -135.0 deg

    fig, (ax_l, ax_r) = plt.subplots(
        1, 2, figsize=(3.4, 2.6), gridspec_kw={"width_ratios": [1.18, 1.0]}
    )

    # Left: original vs shifted stems
    ax_l.axhline(0, color="#888888", lw=0.5)
    m0, st0, _ = ax_l.stem(ns - 0.14, x, basefmt=" ")
    plt.setp(st0, color=COL_SIG, linewidth=0.9)
    plt.setp(m0, color=COL_SIG, markersize=2.6)
    m1, st1, _ = ax_l.stem(ns + 0.14, x_sh, basefmt=" ")
    plt.setp(st1, color=COL_WAVE, linewidth=0.9)
    plt.setp(m1, color=COL_WAVE, markersize=2.6)
    ax_l.annotate(
        "",
        xy=(4.0, 1.32),
        xytext=(1.0, 1.32),
        arrowprops=dict(arrowstyle="->", color="#222222", lw=0.9),
    )
    ax_l.text(2.5, 1.42, f"shift $s={s}$", ha="center", va="bottom", fontsize=6.6)
    ax_l.set_xlim(-0.8, n - 0.2)
    ax_l.set_ylim(-1.45, 1.75)
    ax_l.set_xticks([0, 4, 8, 12, 15])
    ax_l.set_yticks([-1, 0, 1])
    ax_l.set_xlabel("Sample $n$")
    ax_l.set_ylabel("Signal")
    ax_l.set_title("(a) Time shift", fontsize=7.6, pad=3.0)

    # Right: unit circle + rotated phasor
    th = np.linspace(0, 2 * np.pi, 200)
    ax_r.plot(np.cos(th), np.sin(th), color="#bbbbbb", lw=0.9)
    ax_r.axhline(0, color="#cccccc", lw=0.5)
    ax_r.axvline(0, color="#cccccc", lw=0.5)

    ax_r.annotate("", xy=(z0.real, z0.imag), xytext=(0, 0),
                  arrowprops=dict(arrowstyle="->", color=COL_SIG, lw=1.6, shrinkA=0, shrinkB=0))
    ax_r.annotate("", xy=(z1.real, z1.imag), xytext=(0, 0),
                  arrowprops=dict(arrowstyle="->", color=COL_WAVE, lw=1.6, shrinkA=0, shrinkB=0))

    # Draw rotation arc from ang0 clockwise to ang0 + delta_deg
    arc_ang = np.linspace(np.deg2rad(ang0), np.deg2rad(ang0 + delta_deg), 60)
    r_arc = 0.45
    ax_r.plot(r_arc * np.cos(arc_ang), r_arc * np.sin(arc_ang), color="#222222", lw=0.9)
    mid_ang = np.deg2rad(ang0 + delta_deg * 0.5)
    ax_r.text(0.68 * np.cos(mid_ang), 0.68 * np.sin(mid_ang), f"${delta_deg:.0f}^\\circ$",
              ha="center", va="center", fontsize=6.6, fontweight="bold")

    ax_r.text(z0.real * 0.80, z0.imag + 0.18, "$X_2$", color=COL_SIG, fontsize=7.0, fontweight="bold", ha="center")
    ax_r.text(z1.real + 0.12, z1.imag - 0.30, "$X_2^{\\mathrm{shift}}$", color=COL_WAVE, fontsize=6.6, fontweight="bold", ha="center")
    ax_r.text(0.0, 0.58, "same length,\nrotated", ha="center", va="center", fontsize=6.1, color="#333333")

    ax_r.set_aspect("equal")
    ax_r.set_xlim(-1.25, 1.25)
    ax_r.set_ylim(-1.25, 1.25)
    ax_r.set_xticks([-1, 0, 1])
    ax_r.set_yticks([-1, 0, 1])
    ax_r.set_xlabel("Re")
    ax_r.set_ylabel("Im", labelpad=0.5)
    ax_r.set_title("(b) Phasor $X_2$", fontsize=7.6, pad=3.0)

    fig.tight_layout(pad=0.32, w_pad=0.45)
    out = FIG_DIR / "fig_dft_shift.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out} (delta={delta_deg:.1f} deg, |X_2|={abs(X[k]):.2f})")


def make_fig_fft_split():
    """Task 40: Even/odd decimation of a cosine wave (N=16, k=3, 3.4 x 3.2 in)."""
    n = 16
    k = 3
    ns = np.arange(n)
    ms = np.arange(n // 2)

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(3.4, 3.2))

    # (a) Full N=16 wave with even (red) and odd (blue) dots
    t1 = np.linspace(0, n - 1, 300)
    ax1.axhline(0, color="#bbbbbb", lw=0.5)
    ax1.plot(t1, np.cos(2 * np.pi * k * t1 / n), color="#888888", lw=0.9)
    ax1.plot(ns[0::2], np.cos(2 * np.pi * k * ns[0::2] / n), "o", color=COL_EVEN, ms=3.5, label="even")
    ax1.plot(ns[1::2], np.cos(2 * np.pi * k * ns[1::2] / n), "o", color=COL_ODD, ms=3.5, label="odd")
    ax1.set_xlim(-0.5, n - 0.5)
    ax1.set_ylim(-1.30, 1.75)
    ax1.set_xticks([0, 4, 8, 12, 15])
    ax1.set_yticks([-1, 0, 1])
    ax1.set_ylabel("(a) All $n$")
    ax1.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.95, fontsize=6.1, handletextpad=0.2, columnspacing=0.6)

    # (b) Even samples n = 2m on half-size wave cos(2*pi*k*m / (N/2))
    t2 = np.linspace(0, n // 2 - 1, 200)
    y_even = np.cos(2 * np.pi * k * (2 * ms) / n)
    ax2.axhline(0, color="#bbbbbb", lw=0.5)
    ax2.plot(t2, np.cos(2 * np.pi * k * t2 / (n // 2)), color=COL_EVEN, lw=0.95, alpha=0.8)
    ax2.plot(ms, y_even, "o", color=COL_EVEN, ms=3.6)
    ax2.text(0.98, 0.94, "same wave, $N/2$ samples", ha="right", va="top", fontsize=6.3,
             transform=ax2.transAxes, bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="#dddddd", alpha=0.94))
    ax2.set_xlim(-0.35, n // 2 - 0.65)
    ax2.set_ylim(-1.30, 1.75)
    ax2.set_xticks(ms)
    ax2.set_yticks([-1, 0, 1])
    ax2.set_ylabel("(b) Even $2m$")

    # (c) Odd samples n = 2m + 1 on shifted half-size wave
    y_odd = np.cos(2 * np.pi * k * (2 * ms + 1) / n)
    ax3.axhline(0, color="#bbbbbb", lw=0.5)
    ax3.plot(t2, np.cos(2 * np.pi * k * (t2 + 0.5) / (n // 2)), color=COL_ODD, lw=0.95, alpha=0.8)
    ax3.plot(ms, y_odd, "o", color=COL_ODD, ms=3.6)
    ax3.text(0.98, 0.94, "$=$ wave rotated by $\\omega^k$", ha="right", va="top", fontsize=6.3,
             transform=ax3.transAxes, bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="#dddddd", alpha=0.94))
    ax3.set_xlim(-0.35, n // 2 - 0.65)
    ax3.set_ylim(-1.30, 1.75)
    ax3.set_xticks(ms)
    ax3.set_yticks([-1, 0, 1])
    ax3.set_xlabel("Re-indexed sample $m$")
    ax3.set_ylabel("(c) Odd $2m{+}1$")

    fig.tight_layout(pad=0.32, h_pad=0.35)
    out = FIG_DIR / "fig_fft_split.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def make_fig_template_overlay():
    """Task 41: Sliding 64x48 frame 1007 over a 320x240 coastal crop + correlation heatmap (7.0 x 2.4 in)."""
    # Selected coastal crop origin on seed-1 1:4 2048^2 ocean map: (y0=1220, x0=900)
    # Land fraction ~62%, peak correlation C = +2384 at valid offset (180, 190).
    ids = np.load(MAP_NPY)
    y0, x0 = 1220, 900
    crop_ids = ids[y0 : y0 + 240, x0 : x0 + 320]
    S = np.where(np.isin(crop_ids, OCEAN_IDS), -1.0, 1.0).astype(np.float32)

    fr_u8 = np.load(FRAMES_NPY)[1007]
    F = np.where(fr_u8 >= 128, 1.0, -1.0).astype(np.float32)
    H, W = S.shape
    h, w = F.shape
    hv, wv = H - h + 1, W - w + 1

    # Valid-mode cross-correlation via numpy rfft2 (zero-padded to H x W)
    F_pad = np.zeros((H, W), dtype=np.float32)
    F_pad[:h, :w] = F
    C_full = np.fft.irfft2(np.fft.rfft2(S) * np.conj(np.fft.rfft2(F_pad)), s=(H, W))
    C_valid = C_full[:hv, :wv]

    # 3 ghost slide positions + 1 highlighted best position
    best_y, best_x = np.unravel_index(int(np.argmax(C_valid)), C_valid.shape)
    positions = [
        (25, 25, False),
        (25, 115, False),
        (105, 115, False),
        (int(best_y), int(best_x), True),
    ]

    fig, (ax_l, ax_r) = plt.subplots(
        1, 2, figsize=(7.0, 2.4), gridspec_kw={"width_ratios": [1.45, 1.0]}
    )

    # Left panel: two-color map crop + 4 template overlays
    cmap_map = ListedColormap([COL_OCEAN, COL_LAND])
    ax_l.imshow(S, cmap=cmap_map, vmin=-1, vmax=1, interpolation="nearest")

    # RGBA overlay of frame 1007 (semi-transparent white/black)
    fr_rgba = np.zeros((h, w, 4), dtype=np.float32)
    fr_rgba[F > 0] = [1.0, 1.0, 1.0, 0.50]
    fr_rgba[F < 0] = [0.0, 0.0, 0.0, 0.55]

    for py, px, is_best in positions:
        alpha_scale = 1.0 if is_best else 0.55
        ov = fr_rgba.copy()
        ov[..., 3] *= alpha_scale
        ax_l.imshow(ov, extent=(px - 0.5, px + w - 0.5, py + h - 0.5, py - 0.5), interpolation="nearest", zorder=3)
        rect = mpatches.Rectangle(
            (px - 0.5, py - 0.5),
            w,
            h,
            fill=False,
            edgecolor=COL_WAVE if is_best else "#cccccc",
            linewidth=2.0 if is_best else 0.9,
            linestyle="-" if is_best else "--",
            zorder=4,
        )
        ax_l.add_patch(rect)

    # Slide arrows between consecutive positions (center to center)
    for (y1, x1, _), (y2, x2, _) in zip(positions[:-1], positions[1:]):
        ax_l.annotate(
            "",
            xy=(x2 + w / 2, y2 + h / 2),
            xytext=(x1 + w / 2, y1 + h / 2),
            arrowprops=dict(arrowstyle="->", color="#ffffff", lw=1.1, shrinkA=10, shrinkB=10),
            zorder=5,
        )

    ax_l.text(
        8,
        226,
        "repeat at every $(y, x)$",
        color="white",
        fontsize=6.6,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.2", facecolor="#141418", edgecolor="none", alpha=0.80),
        zorder=6,
    )
    ax_l.set_xlim(-0.5, W - 0.5)
    ax_l.set_ylim(H - 0.5, -0.5)
    ax_l.set_xlabel("Map column $x$ (crop cells)")
    ax_l.set_ylabel("Map row $y$")
    ax_l.set_title("(a) Sliding $64\\times 48$ frame over $320\\times 240$ map", fontsize=7.8, pad=3.0)

    # Right panel: valid correlation heatmap C(y, x)
    vmax = float(np.max(np.abs(C_valid)))
    im = ax_r.imshow(C_valid, cmap="RdBu_r", vmin=-vmax, vmax=vmax, interpolation="nearest", aspect="auto")
    for py, px, is_best in positions:
        ax_r.plot(
            px,
            py,
            "o",
            color=COL_WAVE if is_best else "#444444",
            markeredgecolor="white",
            markeredgewidth=0.7,
            ms=6.0 if is_best else 4.0,
            zorder=5,
        )
    cbar = fig.colorbar(im, ax=ax_r, fraction=0.055, pad=0.03)
    cbar.set_label("$C$ = agreement", fontsize=7.0)
    cbar.ax.tick_params(labelsize=6.4)
    ax_r.set_xlabel("Offset $x$")
    ax_r.set_ylabel("Offset $y$")
    ax_r.set_title("(b) Correlation map $C(y, x)$", fontsize=7.8, pad=3.0)

    fig.tight_layout(pad=0.35, w_pad=0.6)
    out = FIG_DIR / "fig_template_overlay.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out} (best C={C_valid[best_y, best_x]:.1f} at ({best_y},{best_x}))")


def make_fig_freq_pipeline():
    """Task 42: 6-stage FFT correlation pipeline on a 128x128 subcrop (7.0 x 1.9 in)."""
    # 128x128 subcrop centered near the best match inside the Task 41 coastal region
    ids = np.load(MAP_NPY)
    y0, x0 = 1332, 1050
    sub_ids = ids[y0 : y0 + 128, x0 : x0 + 128]
    S = np.where(np.isin(sub_ids, OCEAN_IDS), -1.0, 1.0).astype(np.float32)

    fr_u8 = np.load(FRAMES_NPY)[1007]
    F = np.where(fr_u8 >= 128, 1.0, -1.0).astype(np.float32)
    H, W = S.shape
    h, w = F.shape
    hv, wv = H - h + 1, W - w + 1

    F_pad = np.zeros((H, W), dtype=np.float32)
    F_pad[:h, :w] = F

    FS = np.fft.fft2(S)
    FF = np.fft.fft2(F_pad)
    prod = FS * np.conj(FF)
    C_fft = np.fft.ifft2(prod).real

    # Direct sliding dot-product verification on valid region
    C_direct = np.zeros((hv, wv), dtype=np.float64)
    for r in range(hv):
        for c in range(wv):
            C_direct[r, c] = float(np.sum(S[r : r + h, c : c + w] * F))
    assert np.allclose(C_fft[:hv, :wv], C_direct, atol=1e-3), (
        f"max diff = {np.max(np.abs(C_fft[:hv, :wv] - C_direct))}"
    )

    spec_S = np.log10(1.0 + np.abs(np.fft.fftshift(FS)))
    spec_F = np.log10(1.0 + np.abs(np.fft.fftshift(FF)))
    spec_P = np.log10(1.0 + np.abs(np.fft.fftshift(prod)))

    fig, axes = plt.subplots(1, 6, figsize=(7.0, 1.9))
    cmap_map = ListedColormap([COL_OCEAN, COL_LAND])
    cmap_fpad = ListedColormap(["#111111", "#888888", "#f4f4f4"])

    axes[0].imshow(S, cmap=cmap_map, vmin=-1, vmax=1, interpolation="nearest")
    axes[1].imshow(spec_S, cmap="magma", interpolation="nearest")
    axes[2].imshow(F_pad, cmap=cmap_fpad, vmin=-1, vmax=1, interpolation="nearest")
    axes[3].imshow(spec_F, cmap="magma", interpolation="nearest")
    axes[4].imshow(spec_P, cmap="magma", interpolation="nearest")

    # Grey out the offsets where the frame would stick out of S (the IFFT output
    # wraps around there), so every colored pixel is a real offset.
    C_valid = C_fft[:hv, :wv]
    invalid = np.ones(C_fft.shape, dtype=bool)
    invalid[:hv, :wv] = False
    cmap_c = plt.get_cmap("YlOrRd").copy()
    cmap_c.set_bad("#d9d9d9")
    axes[5].imshow(np.ma.masked_array(C_fft, mask=invalid), cmap=cmap_c,
                   vmin=float(C_valid.min()), vmax=float(C_valid.max()), interpolation="nearest")
    max_y, max_x = np.unravel_index(int(np.argmax(C_valid)), (hv, wv))
    green = "#00a040"
    axes[5].add_patch(mpatches.Circle((max_x, max_y), radius=6, fill=False, edgecolor=green, linewidth=1.6))
    # The same offset in S: the frame's footprint, whose top-left corner is the circle's position.
    axes[0].add_patch(mpatches.Rectangle((max_x - 0.5, max_y - 0.5), w, h, fill=False,
                                         edgecolor=green, linewidth=0.9))
    axes[0].plot([max_x], [max_y], marker="o", ms=2.6, mfc=green, mec="none")

    symbols = [
        "$S$",
        "$\\mathcal{F}(S)$",
        "$F_{\\mathrm{pad}}$",
        "$\\mathcal{F}(F_{\\mathrm{pad}})$",
        "$\\mathcal{F}(S)\\cdot\\overline{\\mathcal{F}(F)}$",
        "$C = \\mathcal{F}^{-1}(\\cdots)$",
    ]
    subnotes = [
        "",
        "",
        "",
        "",
        "pointwise: one multiply\nper frequency",
        "one value per offset\n(gray: frame leaves S)",
    ]

    for i, ax in enumerate(axes):
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_color("#666666")
            sp.set_linewidth(0.5)
        ax.set_title(symbols[i], fontsize=7.2, pad=3.0)
        if subnotes[i]:
            ax.set_xlabel(subnotes[i], fontsize=5.8, labelpad=3.0)

    fig.subplots_adjust(left=0.01, right=0.99, top=0.84, bottom=0.20, wspace=0.31)

    # Draw operator arrows/symbols cleanly in the gaps between panels
    ops = [
        (0, 1, "FFT\n$\\rightarrow$"),
        (1, 2, ""),
        (2, 3, "FFT\n$\\rightarrow$"),
        (3, 4, "$\\times$"),
        (4, 5, "IFFT\n$\\rightarrow$"),
    ]
    for i_l, i_r, op in ops:
        if not op:
            continue
        p_l = axes[i_l].get_position()
        p_r = axes[i_r].get_position()
        xm = 0.5 * (p_l.x1 + p_r.x0)
        ym = 0.5 * (p_l.y0 + p_l.y1)
        fig.text(xm, ym, op, ha="center", va="center", fontsize=6.2, color="#222222", linespacing=0.85)

    out = FIG_DIR / "fig_freq_pipeline.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out} (direct vs FFT max diff = {np.max(np.abs(C_fft[:hv, :wv] - C_direct)):.2e})")


if __name__ == "__main__":
    make_fig_dot_hist()
    make_fig_dft_wave()
    make_fig_dft_shift()
    make_fig_fft_split()
    make_fig_template_overlay()
    make_fig_freq_pipeline()
