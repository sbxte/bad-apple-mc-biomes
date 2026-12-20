use crate::util::{EVAL_JSON, FRAMES, MAP_2048, init_threads};
use anyhow::Result;
use badapple_core::stats::median;
use badapple_core::{correlate, io, popcount, svd};
use std::path::PathBuf;

#[derive(clap::Args)]
pub struct Args {
    #[arg(long, default_value = MAP_2048)]
    map: PathBuf,
    #[arg(long, default_value = FRAMES)]
    frames: PathBuf,
    #[arg(long, default_value = EVAL_JSON)]
    eval_json: PathBuf,
    #[arg(long, default_value_t = 40)]
    n_frames: usize,
    #[arg(long, default_value_t = 12)]
    threads: usize,
    /// Build the basis from all frames (as the full-video run does) instead of the timed subset.
    #[arg(long, default_value_t = false)]
    full_basis: bool,
}

pub fn run(a: Args) -> Result<()> {
    let par = init_threads(a.threads);

    let s = io::binarize_ids(&io::load_biome_ids(&a.map)?, "ocean")?;
    let all_f = io::load_frames_pm1(&a.frames, 128)?;
    let meta = io::load_eval_meta(&a.eval_json)?;

    let idx = &meta.eval_indices[..a.n_frames.min(meta.eval_indices.len())];
    let fs = io::select_frames(&all_f, idx);
    let n = idx.len() as f64;
    let hw = (fs.dim().1 * fs.dim().2) as f64;

    let rp = popcount::popcount_search(&s, &fs, false);
    let re = correlate::exact_search(&s, &fs, 512, false, None);
    assert_eq!(rp.mism_pos, re.mism_pos, "popcount != exact FFT");

    let basis = if a.full_basis {
        svd::build_svd_basis(&all_f, 40, 42, par).select_frames(idx)
    } else {
        svd::build_svd_basis(&fs, 40, 42, par)
    };

    println!(
        "=== Rust Bench ({}T, N={}, full_basis={}, map={}x{}, r0, no flip) ===",
        a.threads,
        idx.len(),
        a.full_basis,
        s.dim().0,
        s.dim().1
    );
    println!(
        "  Popcount (exact):  {:6.2} ms/frame",
        rp.elapsed_sec / n * 1e3
    );
    println!(
        "  Tiled FFT (T=512): {:6.2} ms/frame",
        re.elapsed_sec / n * 1e3
    );

    for k in [20usize, 40] {
        let (rs, t) =
            svd::svd_search_and_rescore(&s, &fs, &basis, svd::SvdSearch::new(k, false), par);
        let diff: Vec<f64> = rs
            .mism_pos
            .iter()
            .zip(&re.mism_pos)
            .map(|(a, b)| 100.0 * (a - b) / hw)
            .collect();
        println!(
            "  SVD k={k}:          {:6.2} ms/frame (comb={:.2}, nms={:.2}, resc={:.2}) | +med={:.2} pp",
            (t.combine_sec + t.nms_sec + t.rescore_sec) / n * 1e3,
            t.combine_sec / n * 1e3,
            t.nms_sec / n * 1e3,
            t.rescore_sec / n * 1e3,
            median(diff),
        );
    }
    println!("  rSVD (k=40) build: {:.3} s", basis.elapsed_svd_sec);
    Ok(())
}
