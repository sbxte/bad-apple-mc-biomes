use crate::util::write_json;
use anyhow::Result;
use badapple_core::format::{Cand, FrameMatch, read_json};
use badapple_core::smooth::{SmoothMetrics, compute_metrics, viterbi_smooth};
use std::path::PathBuf;
use std::time::Instant;

/// Penalties are in percentage points of mismatch, the same unit as the frame cost.
#[derive(clap::Args)]
pub struct Args {
    /// Per-frame matches (output of `sweep-video` or `match-video`).
    #[arg(long)]
    matches: PathBuf,
    #[arg(long)]
    out: PathBuf,
    /// Penalty per polarity flip.
    #[arg(long, default_value_t = 12.0)]
    lam_pol: f64,
    /// Penalty for a position jump of `pos_cap` map cells or more (linear below it).
    #[arg(long, default_value_t = 8.0)]
    lam_pos: f64,
    #[arg(long, default_value_t = 48.0)]
    pos_cap: f64,
    /// Penalty per 90 degrees of rotation change.
    #[arg(long, default_value_t = 6.0)]
    lam_rot: f64,
    /// Penalty per mirror flip.
    #[arg(long, default_value_t = 8.0)]
    lam_mir: f64,
}

fn report(name: &str, m: &SmoothMetrics) {
    println!(
        "  {name}med={:.2}%, p90={:.2}%, pol_flips={}, pos>24={}, rot>15={}, mir_flips={}",
        m.median_pct, m.p90_pct, m.pol_flips, m.pos_jumps_gt24, m.rot_jumps_gt15, m.mir_flips
    );
}

pub fn run(a: Args) -> Result<()> {
    let t0 = Instant::now();
    let matches: Vec<FrameMatch> = read_json(&a.matches)?;

    let independent: Vec<Cand> = matches.iter().map(FrameMatch::best).collect();
    let ind_m = compute_metrics(&independent)?;

    let path = viterbi_smooth(
        &matches, a.lam_pol, a.lam_pos, a.pos_cap, a.lam_rot, a.lam_mir,
    )?;
    let smoothed: Vec<Cand> = path.iter().map(|p| p.choice.clone()).collect();
    let sm_m = compute_metrics(&smoothed)?;

    write_json(&a.out, &path, false)?;

    println!(
        "Params: lam_pol={}, lam_pos={} (cap={}), lam_rot={}, lam_mir={} | N={} ({:.3} s)",
        a.lam_pol,
        a.lam_pos,
        a.pos_cap,
        a.lam_rot,
        a.lam_mir,
        matches.len(),
        t0.elapsed().as_secs_f64()
    );
    report("Independent best: ", &ind_m);
    report("Smoothed path:    ", &sm_m);
    Ok(())
}
