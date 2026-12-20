//! `badapple-mc`: command-line driver for the matcher in `badapple-core`.
//! Run it from the repository root so the default `data/` paths resolve.

mod cmd;
mod util;

use anyhow::Result;
use clap::{Parser, Subcommand};

#[derive(Parser)]
#[command(
    name = "badapple-mc",
    about = "FFT vs SVD binary template matching on vanilla Minecraft biome maps"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Generate a vanilla biome-ID map (.npy) with cubiomes.
    Genmap(cmd::genmap::Args),
    /// True-sample rotated biome patches: queries on stdin, biome IDs on stdout.
    Sample(cmd::sample::Args),
    /// Extract 64x48 grayscale frames from the Bad Apple!! video into an .npy.
    ExtractFrames(cmd::extract_frames::Args),
    /// Time popcount, tiled FFT and SVD matching on the evaluation frames.
    Bench(cmd::bench::Args),
    /// Exact sym8 + flip matching of the evaluation frames.
    Eval(cmd::eval::Args),
    /// Masked arbitrary-angle sweep on an evenly spaced subset of the evaluation frames.
    Sweep(cmd::sweep::Args),
    /// SVD vs tiled FFT timing across map sizes and ranks.
    Breakeven(cmd::breakeven::Args),
    /// Time a full dense thin SVD of the 3072 x N frame matrix against randomized SVD.
    FullSvd(cmd::full_svd::Args),
    /// SVD-matched sym8 + flip search over all frames (or tiles of each frame).
    MatchVideo(cmd::match_video::Args),
    /// Masked-sweep search over a range of frames, keeping a candidate pool per frame.
    SweepVideo(cmd::sweep_video::Args),
    /// Temporal Viterbi smoothing over per-frame candidate matches.
    Smooth(cmd::smooth::Args),
    /// Merge chunked sweep-video JSON files into one sorted JSON.
    Merge(cmd::merge::Args),
    /// Render matched frames (path, matches, or split mosaic) to MP4 with ffmpeg.
    Render(cmd::render::Args),
}

fn main() -> Result<()> {
    match Cli::parse().cmd {
        Cmd::Genmap(a) => cmd::genmap::run(a),
        Cmd::Sample(a) => cmd::sample::run(a),
        Cmd::ExtractFrames(a) => cmd::extract_frames::run(a),
        Cmd::Bench(a) => cmd::bench::run(a),
        Cmd::Eval(a) => cmd::eval::run(a),
        Cmd::Sweep(a) => cmd::sweep::run(a),
        Cmd::Breakeven(a) => cmd::breakeven::run(a),
        Cmd::FullSvd(a) => cmd::full_svd::run(a),
        Cmd::MatchVideo(a) => cmd::match_video::run(a),
        Cmd::SweepVideo(a) => cmd::sweep_video::run(a),
        Cmd::Smooth(a) => cmd::smooth::run(a),
        Cmd::Merge(a) => cmd::merge::run(a),
        Cmd::Render(a) => cmd::render::run(a),
    }
}
