use crate::util::SEED;
use anyhow::{Context, Result, ensure};
use badapple_core::world::{SampleQuery, World};
use std::io::{BufRead, Write};

/// Reads one query per line, `cx cz angle_deg scale mirror` (block center, lattice
/// angle in degrees, blocks per pixel, 0 or 1), and writes `width * height` uint8
/// biome IDs per query to stdout, flushing after each so callers can interleave.
#[derive(clap::Args)]
pub struct Args {
    #[arg(long)]
    width: usize,
    #[arg(long)]
    height: usize,
    #[arg(long, default_value_t = SEED)]
    seed: i64,
    #[arg(long, default_value_t = 12)]
    threads: usize,
}

fn parse_query(line: &str) -> Result<SampleQuery> {
    let f: Vec<&str> = line.split_whitespace().collect();
    ensure!(
        f.len() == 5,
        "expected 'cx cz angle_deg scale mirror', got '{line}'"
    );
    Ok(SampleQuery {
        cx: f[0].parse()?,
        cz: f[1].parse()?,
        angle_deg: f[2].parse()?,
        scale: f[3].parse()?,
        mirror: f[4].parse::<i32>()? != 0,
    })
}

pub fn run(a: Args) -> Result<()> {
    crate::util::init_threads(a.threads);
    let world = World::new(a.seed);
    let mut buf = vec![0u8; a.width * a.height];
    let mut out = std::io::stdout().lock();

    for line in std::io::stdin().lock().lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let q = parse_query(&line).with_context(|| format!("bad query '{line}'"))?;
        world.sample_rotated(&q, a.width, a.height, &mut buf);
        out.write_all(&buf)?;
        out.flush()?;
    }
    Ok(())
}
