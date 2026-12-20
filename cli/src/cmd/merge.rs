use crate::util::write_json;
use anyhow::{Result, ensure};
use badapple_core::format::merge_chunks;
use std::path::PathBuf;

#[derive(clap::Args)]
pub struct Args {
    #[arg(long)]
    out: PathBuf,
    /// Accept missing frames (duplicates are always rejected).
    #[arg(long, default_value_t = false)]
    allow_partial: bool,
    #[arg(required = true)]
    chunks: Vec<PathBuf>,
}

pub fn run(a: Args) -> Result<()> {
    ensure!(!a.chunks.is_empty(), "at least one input chunk is required");
    let merged = merge_chunks(&a.chunks, a.allow_partial)?;
    write_json(&a.out, &merged, false)?;
    println!(
        "Merged {} frames from {} chunk(s) -> {}",
        merged.len(),
        a.chunks.len(),
        a.out.display()
    );
    Ok(())
}
