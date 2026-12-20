use crate::util::{EVAL_JSON, FRAMES, MAP_2048, init_threads};
use anyhow::Result;
use badapple_core::stats::{median, percentile_nearest};
use badapple_core::{correlate, io, rotate};
use std::path::PathBuf;

#[derive(clap::Args)]
pub struct Args {
    #[arg(long, default_value = MAP_2048)]
    map: PathBuf,
    #[arg(long, default_value = FRAMES)]
    frames: PathBuf,
    #[arg(long, default_value = EVAL_JSON)]
    eval_json: PathBuf,
    /// Two-color split of the biomes: ocean, water or deepocean.
    #[arg(long, default_value = "ocean")]
    split: String,
    #[arg(long, default_value_t = 12)]
    threads: usize,
}

pub fn run(a: Args) -> Result<()> {
    init_threads(a.threads);

    let s = io::binarize_ids(&io::load_biome_ids(&a.map)?, &a.split)?;
    let all_f = io::load_frames_pm1(&a.frames, 128)?;
    let meta = io::load_eval_meta(&a.eval_json)?;
    let fs = io::select_frames(&all_f, &meta.eval_indices);

    let n = fs.dim().0;
    let hw = (fs.dim().1 * fs.dim().2) as f64;
    let mut best = vec![f64::INFINITY; n];
    let mut total_sec = 0.0;

    for sym in rotate::ALL8 {
        let fv = rotate::apply_sym_batch(&fs, sym);
        let r = correlate::exact_search(&s, &fv, 512, true, None);
        let mn = r.mism_neg.unwrap();
        total_sec += r.elapsed_sec;
        for i in 0..n {
            best[i] = best[i].min(r.mism_pos[i]).min(mn[i]);
        }
    }

    let pcts: Vec<f64> = best.iter().map(|&m| 100.0 * m / hw).collect();
    let mean = pcts.iter().sum::<f64>() / n as f64;
    println!(
        "Rust Eval (N={n}, split={}, sym8+flip, {}T, {:.1}s): median={:.2}%, p90={:.2}%, mean={:.2}%",
        a.split,
        a.threads,
        total_sec,
        median(pcts.clone()),
        percentile_nearest(pcts, 90.0),
        mean
    );
    Ok(())
}
