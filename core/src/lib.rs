//! FFT and SVD-compressed binary template matching of *Bad Apple!!* frames against
//! vanilla Minecraft biome maps.
//!
//! - [`io`], [`biomes`]: loading maps and frames, and turning biome IDs into ±1.
//! - [`fft2`], [`correlate`], [`popcount`]: exact matching (tiled real FFT
//!   cross-correlation, cross-checked by a bit-packed popcount oracle).
//! - [`svd`]: randomized SVD basis and the compressed matcher.
//! - [`rotate`]: the eight 90° symmetries and masked arbitrary-angle rotations.
//! - [`smooth`]: Viterbi smoothing of per-frame matches over time.
//! - [`world`]: the `cubiomes` world generator (maps and true-sample rendering).
//! - [`render`]: the video frame compositor.
//! - [`format`], [`stats`]: JSON record types and summary statistics.

pub mod biomes;
pub mod correlate;
pub mod fft2;
pub mod format;
pub mod io;
pub mod popcount;
pub mod render;
pub mod rotate;
pub mod smooth;
pub mod stats;
pub mod svd;
pub mod world;
