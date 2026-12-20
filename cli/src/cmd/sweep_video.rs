use crate::util::{FRAMES, MAP_2048, init_threads, write_json};
use anyhow::{Result, ensure};
use badapple_core::format::{Cand, FrameMatch, RotChoice, read_json};
use badapple_core::stats::peak_rss_mb;
use badapple_core::{correlate, io, rotate};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Instant;

#[derive(clap::Args)]
pub struct Args {
    #[arg(long, default_value = MAP_2048)]
    map: PathBuf,
    #[arg(long, default_value = FRAMES)]
    frames: PathBuf,
    #[arg(long, default_value_t = 0)]
    start: usize,
    #[arg(long)]
    end: Option<usize>,
    /// Extra in-plane angle step in degrees, swept over 0..90 on top of the sym8 group.
    #[arg(long, default_value_t = 15)]
    step_deg: usize,
    #[arg(long, default_value_t = 16)]
    batch: usize,
    /// Candidates kept per frame for `smooth`.
    #[arg(long, default_value_t = 64)]
    cands: usize,
    /// Write a checkpoint every this many batches.
    #[arg(long, default_value_t = 8)]
    ckpt_every: usize,
    #[arg(long, default_value_t = 12)]
    threads: usize,
    #[arg(long)]
    out_json: PathBuf,
    /// Keep frames already present in `out_json` and only match the rest.
    #[arg(long, default_value_t = false)]
    resume: bool,
}

/// Keep the best `k` candidates, but always include the best of each polarity:
/// the best +1 replaces the last entry, and the best -1 replaces the worst entry that
/// is not the best +1. Returns the pool sorted by mismatch.
fn finalize_pool(mut pool: Vec<Cand>, best_pos: &Cand, best_neg: &Cand, k: usize) -> Vec<Cand> {
    pool.sort_by(|a, b| a.mism_pct.total_cmp(&b.mism_pct));
    pool.truncate(k);

    if !pool.iter().any(|c| c.same_placement(best_pos)) {
        if pool.len() == k {
            *pool.last_mut().unwrap() = best_pos.clone();
        } else {
            pool.push(best_pos.clone());
        }
    }
    if !pool.iter().any(|c| c.same_placement(best_neg)) {
        if pool.len() == k {
            if let Some(i) = pool.iter().rposition(|c| !c.same_placement(best_pos)) {
                pool[i] = best_neg.clone();
            }
        } else {
            pool.push(best_neg.clone());
        }
    }

    pool.sort_by(|a, b| a.mism_pct.total_cmp(&b.mism_pct));
    pool
}

pub fn run(a: Args) -> Result<()> {
    ensure!(a.step_deg > 0, "step_deg must be > 0");
    ensure!(a.batch > 0, "batch must be > 0");
    ensure!(a.cands >= 2, "cands must be >= 2");
    ensure!(a.ckpt_every > 0, "ckpt_every must be > 0");
    init_threads(a.threads);

    let s = io::binarize_ids(&io::load_biome_ids(&a.map)?, "ocean")?;
    let all_f = io::load_frames_pm1(&a.frames, 128)?;
    let total_frames = all_f.dim().0;
    let (start, end) = (a.start, a.end.unwrap_or(total_frames).min(total_frames));
    ensure!(start <= end, "start ({start}) must be <= end ({end})");

    let mut done: BTreeMap<usize, FrameMatch> = BTreeMap::new();
    if a.resume && a.out_json.exists() {
        let existing: Vec<FrameMatch> = read_json(&a.out_json)?;
        done.extend(existing.into_iter().map(|m| (m.frame, m)));
    }

    let pending: Vec<usize> = (start..end).filter(|fr| !done.contains_key(fr)).collect();
    let total_pending = pending.len();
    let save = |done: &BTreeMap<usize, FrameMatch>| -> Result<()> {
        let sorted: Vec<&FrameMatch> = done.values().collect();
        write_json(&a.out_json, &sorted, false)
    };

    if total_pending == 0 {
        save(&done)?;
        println!(
            "frames {start}..{end} already complete ({} total)",
            done.len()
        );
        return Ok(());
    }

    let t_start = Instant::now();
    let mut processed = 0usize;

    for (batches_done, chunk) in (1..).zip(pending.chunks(a.batch)) {
        let t_batch = Instant::now();
        let fs = io::select_frames(&all_f, chunk);
        let n = fs.dim().0;

        let unset = RotChoice {
            mism_pct: f64::INFINITY,
            theta_deg: 0.0,
            sym: "R0".into(),
            y: 0,
            x: 0,
        };
        let mut best_pos = vec![unset.clone(); n];
        let mut best_neg = vec![unset; n];
        let mut pools: Vec<Vec<Cand>> = vec![Vec::new(); n];

        for theta in (0..90).step_by(a.step_deg) {
            let (tw_base, w_sums) = rotate::rotate_batch_masked(&fs, theta as f64);

            for sym in rotate::ALL8 {
                let fv = rotate::apply_sym_batch(&tw_base, sym);
                let per_frame_cands = correlate::exact_search_cands(&s, &fv, 512, Some(&w_sums));
                let sym_s = format!("{sym:?}");

                for i in 0..n {
                    for c in &per_frame_cands[i] {
                        let pct = 100.0 * c.mism / w_sums[i];
                        let best = if c.pol > 0 {
                            &mut best_pos[i]
                        } else {
                            &mut best_neg[i]
                        };
                        if pct < best.mism_pct {
                            *best = RotChoice {
                                mism_pct: pct,
                                theta_deg: theta as f64,
                                sym: sym_s.clone(),
                                y: c.y,
                                x: c.x,
                            };
                        }
                        pools[i].push(Cand {
                            mism_pct: pct,
                            theta_deg: theta as f64,
                            sym: sym_s.clone(),
                            pol: c.pol,
                            y: c.y,
                            x: c.x,
                        });
                    }
                }
            }
        }

        for (i, pool) in pools.into_iter().enumerate() {
            let cands = finalize_pool(
                pool,
                &best_pos[i].with_pol(1),
                &best_neg[i].with_pol(-1),
                a.cands,
            );
            done.insert(
                chunk[i],
                FrameMatch {
                    frame: chunk[i],
                    pos: best_pos[i].clone(),
                    neg: best_neg[i].clone(),
                    cands,
                },
            );
        }

        processed += n;
        if batches_done % a.ckpt_every == 0 || processed == total_pending {
            save(&done)?;
        }

        let batch_ms = t_batch.elapsed().as_secs_f64() / n as f64 * 1e3;
        let avg_sec_per_f = t_start.elapsed().as_secs_f64() / processed as f64;
        let eta_sec = avg_sec_per_f * (total_pending - processed) as f64;
        let rss_str = peak_rss_mb()
            .map(|mb| format!(", peak RSS {mb:.0} MB"))
            .unwrap_or_default();
        println!(
            "frames {}..{} done, {batch_ms:.1} ms/frame, ETA {eta_sec:.1}s ({processed}/{total_pending}{rss_str})",
            chunk[0],
            chunk[n - 1] + 1
        );
    }
    Ok(())
}
