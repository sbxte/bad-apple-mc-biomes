use crate::util::{SEED, ensure_parent_dir};
use anyhow::{Result, ensure};
use badapple_core::world::World;
use ndarray_npy::write_npy;
use std::path::PathBuf;
use std::time::Instant;

#[derive(clap::Args)]
pub struct Args {
    /// Blocks per map cell: 4, 16 or 64.
    #[arg(long, default_value_t = 4)]
    scale: u32,
    /// Map width and height in cells; the map is centered on block (0, 0).
    #[arg(long, default_value_t = 2048)]
    size: u32,
    #[arg(long, default_value_t = SEED)]
    seed: i64,
    #[arg(long, default_value_t = 12)]
    threads: usize,
    /// Output .npy (uint8 biome IDs, rows = z, columns = x).
    #[arg(long)]
    out: PathBuf,
}

pub fn run(a: Args) -> Result<()> {
    ensure!(a.size.is_multiple_of(2), "map size must be even");
    crate::util::init_threads(a.threads);
    let t0 = Instant::now();
    let origin = -((a.size / 2) as i32);
    let ids = World::new(a.seed).gen_map(origin, origin, a.size, a.size, a.scale)?;
    ensure_parent_dir(&a.out)?;
    write_npy(&a.out, &ids)?;
    println!(
        "generated {} ({0}x{0} cells at 1:{}, seed {}) in {:.1} s",
        a.size,
        a.scale,
        a.seed,
        t0.elapsed().as_secs_f64()
    );
    println!("  -> {}", a.out.display());
    Ok(())
}
