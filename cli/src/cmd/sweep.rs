use crate::util::{EVAL_JSON, FRAMES, MAP_2048, init_threads, write_json};
use anyhow::{Result, ensure};
use badapple_core::format::SweepBest;
use badapple_core::stats::{median, percentile_nearest};
use badapple_core::{correlate, io, rotate};
use std::path::PathBuf;
use std::time::Instant;

#[derive(clap::Args)]
pub struct Args {
    #[arg(long, default_value = MAP_2048)]
    map: PathBuf,
    #[arg(long, default_value = FRAMES)]
    frames: PathBuf,
    #[arg(long, default_value = EVAL_JSON)]
    eval_json: PathBuf,
    /// Extra in-plane angle step in degrees, swept over 0..90 on top of the sym8 group.
    #[arg(long, default_value_t = 15)]
    step_deg: usize,
    #[arg(long, default_value_t = 40)]
    n_frames: usize,
    #[arg(long, default_value_t = 12)]
    threads: usize,
    #[arg(long)]
    out_json: Option<PathBuf>,
}

pub fn run(a: Args) -> Result<()> {
    ensure!(a.step_deg > 0, "step_deg must be > 0");
    init_threads(a.threads);

    let s = io::binarize_ids(&io::load_biome_ids(&a.map)?, "ocean")?;
    let all_f = io::load_frames_pm1(&a.frames, 128)?;
    let meta = io::load_eval_meta(&a.eval_json)?;

    let ev = &meta.eval_indices;
    let stride_idx: Vec<usize> = (0..a.n_frames)
        .map(|i| ev[i * (ev.len() - 1) / (a.n_frames.max(2) - 1)])
        .collect();
    let fs = io::select_frames(&all_f, &stride_idx);
    let n = fs.dim().0;

    let mut best: Vec<SweepBest> = stride_idx
        .iter()
        .map(|&fr| SweepBest {
            frame: fr,
            mism_pct: f64::INFINITY,
            theta_deg: 0.0,
            sym: "R0".into(),
            pol: 1,
            y: 0,
            x: 0,
        })
        .collect();

    let t0 = Instant::now();
    for theta in (0..90).step_by(a.step_deg) {
        let (tw_base, w_sums) = rotate::rotate_batch_masked(&fs, theta as f64);

        for sym in rotate::ALL8 {
            let fv = rotate::apply_sym_batch(&tw_base, sym);
            let r = correlate::exact_search(&s, &fv, 512, true, Some(&w_sums));
            let (mn, yn, xn) = (r.mism_neg.unwrap(), r.y_neg.unwrap(), r.x_neg.unwrap());

            for i in 0..n {
                let hits = [
                    (100.0 * r.mism_pos[i] / w_sums[i], 1, r.y_pos[i], r.x_pos[i]),
                    (100.0 * mn[i] / w_sums[i], -1, yn[i], xn[i]),
                ];
                for (pct, pol, y, x) in hits {
                    if pct < best[i].mism_pct {
                        best[i] = SweepBest {
                            frame: stride_idx[i],
                            mism_pct: pct,
                            theta_deg: theta as f64,
                            sym: format!("{sym:?}"),
                            pol,
                            y,
                            x,
                        };
                    }
                }
            }
        }
    }

    let el = t0.elapsed().as_secs_f64();
    let pcts: Vec<f64> = best.iter().map(|b| b.mism_pct).collect();
    println!(
        "Rust Sweep (step={} deg, N={n}, {}T): median={:.2}%, p90={:.2}%, {:.0} ms/frame ({:.1}s total)",
        a.step_deg,
        a.threads,
        median(pcts.clone()),
        percentile_nearest(pcts, 90.0),
        el / n as f64 * 1e3,
        el
    );

    if let Some(p) = a.out_json {
        write_json(&p, &best, true)?;
    }
    Ok(())
}
