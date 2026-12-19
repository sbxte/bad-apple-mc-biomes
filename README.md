# Finding *Bad Apple!!* Frames in Vanilla Minecraft Biome Maps

FFT cross-correlation versus SVD-compressed binary template matching over unmodified vanilla Minecraft Overworld biome maps (seed 1, Minecraft 1.21 Winter Drop via `cubiomes`, sea level `y = 15`).

## Repository Layout
- `rust_core/` — Rust implementation (`realfft`/`rustfft`, `faer`, `rayon`, bit-packed `u64` popcount oracle, randomized SVD, masked arbitrary-angle rotations, CLI, and correctness tests) + `cubiomes_render.c` true-sample coordinate-rotation renderer.
- `scripts/` — `genmap.c` and `prepare_data.sh` to clone `cubiomes`, compile C helpers, and regenerate the `.npy` biome maps and preprocessed 64×48 frames into `data/`.
- `data/` — holds the frozen 200-frame evaluation indices (`eval_frames.json`). Large generated `.npy` maps and extracted frames are gitignored and rebuilt by `scripts/prepare_data.sh`.
- `paper/` — IEEEtran LaTeX paper (`main.tex`, `references.bib`, `Makefile`).

## Setup & Data Preparation
Requires: Rust (`cargo`), `gcc` (with OpenMP), `python3` + `numpy`, `ffmpeg` (for extracting frames from `badapple.mp4`), and `latexmk` + `pdflatex` (for the paper).

```bash
# 1. Clone cubiomes, build genmap + cubiomes_render, generate maps (seed 1, y=15),
#    and extract 64x48 grayscale frames from your Bad Apple!! video:
./scripts/prepare_data.sh /path/to/badapple.mp4
```

## Build, Test, and Benchmark (Rust Core)
```bash
cd rust_core

# Run unit + integration tests (native CPU flags enabled via .cargo/config.toml)
cargo test --release

# Run Criterion microbenchmarks for hot kernels
cargo bench --bench kernels

# Build release binary
cargo build --release

# Same-session popcount / tiled FFT / SVD benchmark (12T & 1T, full 6,572-frame basis)
./target/release/badapple-mc bench --threads 12 --n-frames 40 --full-basis
./target/release/badapple-mc bench --threads 1  --n-frames 10 --full-basis

# Frozen 200-frame canonical baseline (1:4 2048^2, ocean, sym8 + polarity flip)
./target/release/badapple-mc eval --threads 12

# Masked arbitrary-angle exact FFT sweep (e.g. 15-deg or 5-deg steps)
./target/release/badapple-mc sweep --step-deg 15 --n-frames 40 --threads 12

# Full k x P break-even timing sweep
./target/release/badapple-mc breakeven --threads 12 --n-frames 100

# Full dense thin SVD vs randomized SVD timing (3072 x 6572 frame matrix)
./target/release/badapple-mc full-svd --k 40 --threads 12

# Match every frame (SVD k=20, sym8 + flip); writes per-frame matches as JSON
./target/release/badapple-mc match-video --k 20 --batch 512 --threads 12 --out-json ../out/matches.json
```

Temporally smooth rotation search for the video (15-degree sweep, 64 candidates per frame,
chunked and resumable; split frame ranges across machines and merge afterwards):
```bash
./target/release/badapple-mc sweep-video --start 0 --end 6572 --step-deg 15 --out-json ../out/sw.json --resume
./target/release/badapple-mc merge --out ../out/merged.json ../out/sw.json       # merges chunks, checks for gaps
./target/release/badapple-mc smooth --matches ../out/merged.json --out ../out/path.json \
    --lam-pol 12 --lam-pos 8 --pos-cap 48 --lam-rot 6 --lam-mir 8                # Viterbi over candidates
./target/release/badapple-mc render --path ../out/path.json --out ../out/badapple_smooth.mp4 [--audio /path/to/badapple.mp4]
```

Mosaic variant: split every frame into R x C tiles and match each tile independently
(SVD, `sym8` + flip). `--split 1 1` is the exact-frame search; anything else is a
mosaic of exact sub-frames and the rendered video says so in its bar:
```bash
./target/release/badapple-mc match-video --split 2 2 --eval-only --k 20 --out-json ../out/split22.json  # 200 frozen frames
./target/release/badapple-mc match-video --split 4 4 --k 20 --batch 1024 --out-json ../out/split44.json  # full video
./target/release/badapple-mc render --split-matches ../out/split44.json --grid --out ../out/badapple_mosaic_4x4.mp4
```

Render plain `match-video` output (polarity Viterbi smoothing, true-sampled biomes via
`cubiomes_render batch`, H.264 via `ffmpeg`):
```bash
./target/release/badapple-mc render --matches ../out/matches.json --out ../out/badapple.mp4
```
*(The earlier Python scripts `scripts/merge_matches.py`, `scripts/smooth_matches.py`, and
`scripts/render_video.py` are kept as a parity reference until removed.)*

Stack a `1x1` exact-frame video with `2x2` and `4x4` mosaic videos into a single labeled
comparison video (`1280×1280`, H.264 CRF 20, optional audio stream copy and duration cap):
```bash
scripts/make_comparison_video.sh \
    out/badapple_smooth.mp4 out/badapple_mosaic_2x2.mp4 out/badapple_mosaic_4x4.mp4 \
    out/comparison.mp4 --audio /path/to/badapple.mp4
# Quick 10-second preview without audio:
scripts/make_comparison_video.sh \
    out/badapple_vanilla_2048_k20.mp4 out/badapple_mosaic_2x2.mp4 out/badapple_mosaic_4x4.mp4 \
    out/comparison_10s.mp4 --seconds 10
```
Figure scripts need `numpy` and `matplotlib`; video rendering requires `ffmpeg` on `PATH` and the compiled `cubiomes_render` C helper.

Regenerate the paper figures (all vector PDFs under `paper/figures/`):
```bash
python3 scripts/make_paper_figures.py     # result figures
python3 scripts/make_concept_figures.py   # SVD basis, spectrum, reconstruction, crossover
```

## Build the Paper
```bash
cd paper
make        # builds paper/main.pdf via latexmk
```
