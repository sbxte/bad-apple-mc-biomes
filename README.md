# Finding *Bad Apple!!* Frames in Vanilla Minecraft Biome Maps

FFT cross-correlation versus SVD-compressed binary template matching over unmodified vanilla Minecraft Overworld biome maps (seed 1, Minecraft 1.21 Winter Drop via `cubiomes`, sea level `y = 15`).

## Repository Layout
- `core/` — library crate `badapple-core`: map and frame loading, ±1 binarization, tiled real FFT correlation (`realfft`/`rustfft`), bit-packed `u64` popcount oracle, randomized SVD and the SVD matcher (`faer`, `rayon`), sym8 and masked arbitrary-angle rotations, Viterbi smoothing, the `cubiomes` world (map generation and true-sample rendering of rotated windows), the video frame compositor, and the correctness tests and Criterion benchmarks.
- `cli/` — binary crate `badapple-mc`: one subcommand per experiment (`cli/src/cmd/`), plus the ffmpeg pipe for rendering.
- `vendor/cubiomes-sys/` — the `cubiomes-sys` 0.1.3 FFI crate with its bundled cubiomes C source, patched to build with current clang (see `vendor/cubiomes-sys/PATCHED.md`).
- `scripts/` — `prepare_data.sh` (build, generate maps, extract frames), figure scripts, `make_comparison_video.sh`, `homelab_bench.sh`.
- `data/` — holds the frozen 200-frame evaluation indices (`eval_frames.json`). Large generated `.npy` maps and extracted frames are gitignored and rebuilt by `scripts/prepare_data.sh`.
- `paper/` — IEEEtran LaTeX paper (`main.tex`, `references.bib`, `Makefile`).

## Setup & Data Preparation
Requires: Rust (`cargo`), a C compiler and libclang (cubiomes is compiled and bound at build time), `ffmpeg` (frame extraction and video rendering), `python3` + `numpy` + `matplotlib` (figures only), and `latexmk` + `pdflatex` (the paper).

```bash
# Build, generate the maps (seed 1, sea level) and extract 64x48 grayscale frames
# from your Bad Apple!! video:
./scripts/prepare_data.sh /path/to/badapple.mp4
```

## Build, Test, and Benchmark
Run everything from the repository root; the default `data/` paths are relative to it.
```bash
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
./target/release/badapple-mc match-video --k 20 --batch 512 --threads 12 --out-json out/matches.json
```

Temporally smooth rotation search for the video (15-degree sweep, 64 candidates per frame,
chunked and resumable; split frame ranges across machines and merge afterwards):
```bash
./target/release/badapple-mc sweep-video --start 0 --end 6572 --step-deg 15 --out-json out/sw.json --resume
./target/release/badapple-mc merge --out out/merged.json out/sw.json       # merges chunks, checks for gaps
./target/release/badapple-mc smooth --matches out/merged.json --out out/path.json \
    --lam-pol 12 --lam-pos 8 --pos-cap 48 --lam-rot 6 --lam-mir 8                # Viterbi over candidates
./target/release/badapple-mc render --path out/path.json --out out/badapple_smooth.mp4 [--audio /path/to/badapple.mp4]
```

Mosaic variant: split every frame into R x C tiles and match each tile independently
(SVD, `sym8` + flip). `--split 1 1` is the exact-frame search; anything else is a
mosaic of exact sub-frames and the rendered video says so in its bar:
```bash
./target/release/badapple-mc match-video --split 2 2 --eval-only --k 20 --out-json out/split22.json  # 200 frozen frames
./target/release/badapple-mc match-video --split 4 4 --k 20 --batch 1024 --out-json out/split44.json  # full video
./target/release/badapple-mc render --split-matches out/split44.json --grid --out out/badapple_mosaic_4x4.mp4
```

Render plain `match-video` output (polarity Viterbi smoothing, biomes true-sampled from
the world through `cubiomes`, H.264 via `ffmpeg`):
```bash
./target/release/badapple-mc render --matches out/matches.json --out out/badapple.mp4
```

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

Other helpers: `badapple-mc genmap --scale 4 --size 2048 --out map.npy` generates one map,
`badapple-mc extract-frames --video badapple.mp4` writes the 64×48 frames, and
`badapple-mc sample --width W --height H` reads `cx cz angle_deg scale mirror` lines on stdin and
writes `W*H` biome IDs per line to stdout.

## Regenerate the Paper Figures
All figures in `paper/figures/` come from two scripts (they need `numpy` and `matplotlib`;
`make_concept_figures.py` also needs the release binary, for `badapple-mc sample`):

```bash
# Inputs for the split-example figure (deterministic; a few minutes)
for s in "1 1" "2 2" "4 4"; do set -- $s
    ./target/release/badapple-mc match-video --eval-only --split $1 $2 --out-json out/eval_split_$1x$2.json
done

# Theory figures: dot-product histogram, DFT wave and shift, FFT split, template overlay, FFT pipeline
uv run --with numpy --with matplotlib python -I scripts/make_fourier_figures.py
# SVD basis, spectrum, SVD matcher, true-sample rendering and rotation stages,
# crossover, split examples
uv run --with numpy --with matplotlib python -I scripts/make_concept_figures.py
```

The crossover figure plots timings recorded on the test machine, kept in `data/results/`
(see `data/results/README.md` for the command that re-measures them).

## Build the Paper
```bash
cd paper
make        # builds paper/main.pdf via latexmk
```

The author's name, NIM and e-mail come from `paper/author.tex`, which is not committed. Copy
`paper/author.example.tex` to `paper/author.tex` and fill it in; without it the build uses placeholders.
The hand-written signature (`paper/signature.jpg`) is likewise local only.
