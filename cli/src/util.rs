//! Shared defaults and helpers for the subcommands.

use anyhow::Result;
use faer::Par;
use serde::Serialize;
use std::path::{Path, PathBuf};

// Default inputs, relative to the repository root (run the CLI from there).
pub const MAP_2048: &str = "data/maps/ids_NEWEST_seed1_s4_n2048.npy";
pub const MAP_4096: &str = "data/maps/ids_NEWEST_seed1_s4_n4096.npy";
pub const FRAMES: &str = "data/frames/badapple_64x48.npy";
pub const EVAL_JSON: &str = "data/eval_frames.json";

/// World seed of every map in the paper.
pub const SEED: i64 = 1;

/// Size the global rayon pool and return the matching `faer` parallelism.
pub fn init_threads(threads: usize) -> Par {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build_global()
        .ok();
    if threads <= 1 {
        Par::Seq
    } else {
        Par::rayon(threads)
    }
}

pub fn ensure_parent_dir(path: &Path) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    Ok(())
}

/// Write `val` as JSON through a `.tmp` file and a rename, so an interrupted run
/// never leaves a truncated file behind.
pub fn write_json<T: Serialize + ?Sized>(path: &Path, val: &T, pretty: bool) -> Result<()> {
    ensure_parent_dir(path)?;
    let tmp = {
        let mut os = path.as_os_str().to_os_string();
        os.push(".tmp");
        PathBuf::from(os)
    };
    let text = if pretty {
        serde_json::to_string_pretty(val)?
    } else {
        serde_json::to_string(val)?
    };
    std::fs::write(&tmp, text)?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

/// The `[start, end)` window of `rows`, truncated to at most `max` rows.
pub fn frame_window<T>(rows: &[T], start: usize, end: Option<usize>, max: Option<usize>) -> &[T] {
    let end = end.unwrap_or(rows.len()).min(rows.len());
    let slice = &rows[start.min(end)..end];
    &slice[..max.map_or(slice.len(), |m| m.min(slice.len()))]
}
