use crate::util::{EVAL_JSON, FRAMES, MAP_4096, init_threads, write_json};
use anyhow::{Result, ensure};
use badapple_core::stats::median;
use badapple_core::{correlate, io, svd};
use serde::Serialize;
use std::path::PathBuf;

#[derive(clap::Args)]
pub struct Args {
    /// 4096 x 4096 map; the smaller sizes are center crops of it.
    #[arg(long, default_value = MAP_4096)]
    map4096: PathBuf,
    #[arg(long, default_value = FRAMES)]
    frames: PathBuf,
    #[arg(long, default_value = EVAL_JSON)]
    eval_json: PathBuf,
    #[arg(long, default_value_t = 100)]
    n_frames: usize,
    #[arg(long, default_value_t = 12)]
    threads: usize,
    /// Map sizes to time (center crops of the 4096 map; each at most 4096).
    #[arg(long, value_delimiter = ',', default_values_t = [512usize, 1024, 2048, 4096])]
    sizes: Vec<usize>,
    /// SVD ranks to time. The basis is built once at the largest rank.
    #[arg(long, value_delimiter = ',', default_values_t = [5usize, 10, 15, 20, 25, 30, 40, 60])]
    ks: Vec<usize>,
    #[arg(long)]
    out_json: Option<PathBuf>,
}

#[derive(Serialize)]
struct BreakevenRow {
    map_l: usize,
    k: usize,
    fft_tiled_ms: f64,
    svd_combine_ms: f64,
    svd_nms_ms: f64,
    svd_rescore_ms: f64,
    svd_total_ms: f64,
    gemm_gflops: f64,
    mism_inc_median_pp: f64,
    mism_inc_max_pp: f64,
}

pub fn run(a: Args) -> Result<()> {
    ensure!(
        !a.ks.is_empty() && !a.sizes.is_empty(),
        "need at least one rank and one size"
    );
    ensure!(
        a.sizes.iter().all(|&l| (64..=4096).contains(&l)),
        "sizes must be in 64..=4096"
    );
    let par = init_threads(a.threads);

    let ids4096 = io::load_biome_ids(&a.map4096)?;
    let all_f = io::load_frames_pm1(&a.frames, 128)?;
    let meta = io::load_eval_meta(&a.eval_json)?;

    let idx = &meta.eval_indices[..a.n_frames.min(meta.eval_indices.len())];
    let fs = io::select_frames(&all_f, idx);
    let n = idx.len() as f64;
    let hw = (fs.dim().1 * fs.dim().2) as f64;

    let basis_k = *a.ks.iter().max().unwrap();
    let basis = svd::build_svd_basis(&all_f, basis_k, 42, par).select_frames(idx);
    println!(
        "Built full-video {}-frame rSVD (k={basis_k}) in {:.3} s ({}T)",
        all_f.dim().0,
        basis.elapsed_svd_sec,
        a.threads
    );

    let mut rows = Vec::new();
    for &l in &a.sizes {
        let ids_l = if l < 4096 {
            io::crop_center_2d(&ids4096, l)
        } else {
            ids4096.clone()
        };
        let s = io::binarize_ids(&ids_l, "ocean")?;
        let p_valid = ((l - 48 + 1) * (l - 64 + 1)) as f64;

        let re = correlate::exact_search(&s, &fs, 512, false, None);
        let fft_ms = re.elapsed_sec / n * 1e3;
        println!("-- Map {l}x{l}: Rust Tiled FFT = {fft_ms:.2} ms/f --");

        for &k in &a.ks {
            let (rs, t) =
                svd::svd_search_and_rescore(&s, &fs, &basis, svd::SvdSearch::new(k, false), par);

            let comb_ms = t.combine_sec / n * 1e3;
            let nms_ms = t.nms_sec / n * 1e3;
            let resc_ms = t.rescore_sec / n * 1e3;
            let tot_ms = comb_ms + nms_ms + resc_ms;
            let gf = (2.0 * k as f64 * p_valid) / (t.combine_sec / n) / 1e9;

            let diffs: Vec<f64> = rs
                .mism_pos
                .iter()
                .zip(&re.mism_pos)
                .map(|(a, b)| 100.0 * (a - b) / hw)
                .collect();
            let med_pp = median(diffs.clone());
            let max_pp = diffs.iter().copied().fold(0.0f64, f64::max);

            println!(
                "  k={k:2}: comb={comb_ms:5.2}ms ({gf:5.1} GF/s), nms={nms_ms:4.2}ms, tot={tot_ms:5.2}ms | +{med_pp:.2}/+{max_pp:.2} pp"
            );

            rows.push(BreakevenRow {
                map_l: l,
                k,
                fft_tiled_ms: fft_ms,
                svd_combine_ms: comb_ms,
                svd_nms_ms: nms_ms,
                svd_rescore_ms: resc_ms,
                svd_total_ms: tot_ms,
                gemm_gflops: gf,
                mism_inc_median_pp: med_pp,
                mism_inc_max_pp: max_pp,
            });
        }
    }

    if let Some(p) = a.out_json {
        write_json(&p, &rows, true)?;
    }
    Ok(())
}
