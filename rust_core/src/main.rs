use anyhow::Result;
use badapple_mc::{correlate, io, popcount, rotate, svd};
use clap::{Parser, Subcommand};
use faer::Par;
use ndarray::{Array3, s};
use serde::Serialize;
use std::path::PathBuf;
use std::time::Instant;

#[derive(Parser)]
#[command(
    name = "badapple-mc",
    about = "FFT vs SVD binary template matching on vanilla Minecraft biome maps"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    Bench {
        #[arg(long, default_value = "../data/maps/ids_NEWEST_seed1_s4_n2048.npy")]
        map: PathBuf,
        #[arg(long, default_value = "../data/frames/badapple_64x48.npy")]
        frames: PathBuf,
        #[arg(long, default_value = "../data/eval_frames.json")]
        eval_json: PathBuf,
        #[arg(long, default_value_t = 40)]
        n_frames: usize,
        #[arg(long, default_value_t = 12)]
        threads: usize,
        #[arg(long, default_value_t = false)]
        full_basis: bool,
    },
    Eval {
        #[arg(long, default_value = "../data/maps/ids_NEWEST_seed1_s4_n2048.npy")]
        map: PathBuf,
        #[arg(long, default_value = "../data/frames/badapple_64x48.npy")]
        frames: PathBuf,
        #[arg(long, default_value = "../data/eval_frames.json")]
        eval_json: PathBuf,
        #[arg(long, default_value = "ocean")]
        split: String,
        #[arg(long, default_value_t = 12)]
        threads: usize,
    },
    Sweep {
        #[arg(long, default_value = "../data/maps/ids_NEWEST_seed1_s4_n2048.npy")]
        map: PathBuf,
        #[arg(long, default_value = "../data/frames/badapple_64x48.npy")]
        frames: PathBuf,
        #[arg(long, default_value = "../data/eval_frames.json")]
        eval_json: PathBuf,
        #[arg(long, default_value_t = 15)]
        step_deg: usize,
        #[arg(long, default_value_t = 40)]
        n_frames: usize,
        #[arg(long, default_value_t = 12)]
        threads: usize,
        #[arg(long)]
        out_json: Option<PathBuf>,
    },
    Breakeven {
        #[arg(long, default_value = "../data/maps/ids_NEWEST_seed1_s4_n4096.npy")]
        map4096: PathBuf,
        #[arg(long, default_value = "../data/frames/badapple_64x48.npy")]
        frames: PathBuf,
        #[arg(long, default_value = "../data/eval_frames.json")]
        eval_json: PathBuf,
        #[arg(long, default_value_t = 100)]
        n_frames: usize,
        #[arg(long, default_value_t = 12)]
        threads: usize,
        #[arg(long)]
        out_json: Option<PathBuf>,
    },
}

#[derive(Serialize)]
struct SweepMatch {
    frame: usize,
    mism_pct: f64,
    theta_deg: f64,
    sym: String,
    pol: i32,
    y: usize,
    x: usize,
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

#[inline]
fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    let n = v.len();

    if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

#[inline]
fn percentile(mut v: Vec<f64>, p: f64) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    let idx = ((p / 100.0) * (v.len() - 1) as f64).round() as usize;

    v[idx]
}

fn slice_basis(full: svd::SvdBasis, idx: &[usize]) -> svd::SvdBasis {
    let sub_coef = faer::Mat::<f32>::from_fn(idx.len(), full.k, |i, j| full.coef[(idx[i], j)]);

    svd::SvdBasis {
        k: full.k,
        h: full.h,
        w: full.w,
        basis: full.basis,
        singular_values: full.singular_values,
        coef: sub_coef,
        elapsed_svd_sec: full.elapsed_svd_sec,
    }
}

fn run_bench(
    map: PathBuf,
    frames: PathBuf,
    eval_json: PathBuf,
    n_frames: usize,
    threads: usize,
    full_basis: bool,
) -> Result<()> {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build_global()
        .ok();
    let par = if threads <= 1 {
        Par::Seq
    } else {
        Par::rayon(threads)
    };

    let s = io::binarize_ids(&io::load_biome_ids(&map)?, "ocean")?;
    let all_f = io::load_frames_pm1(&frames, 128)?;
    let meta = io::load_eval_meta(&eval_json)?;

    let idx = &meta.eval_indices[..n_frames.min(meta.eval_indices.len())];
    let fs = io::select_frames(&all_f, idx);
    let n = idx.len() as f64;
    let hw = (fs.dim().1 * fs.dim().2) as f64;

    let rp = popcount::popcount_search(&s, &fs, false);
    let re = correlate::exact_search(&s, &fs, 512, false, None);
    assert_eq!(rp.mism_pos, re.mism_pos, "popcount != exact FFT");

    let basis = if full_basis {
        slice_basis(svd::build_svd_basis(&all_f, 40, 42, par), idx)
    } else {
        svd::build_svd_basis(&fs, 40, 42, par)
    };

    let (rs20, t20) = svd::svd_search_and_rescore(&s, &fs, &basis, 20, 50, 512, 8, false, par);
    let (rs40, t40) = svd::svd_search_and_rescore(&s, &fs, &basis, 40, 50, 512, 8, false, par);

    let diff20: Vec<f64> = rs20
        .mism_pos
        .iter()
        .zip(&re.mism_pos)
        .map(|(a, b)| 100.0 * (a - b) / hw)
        .collect();
    let diff40: Vec<f64> = rs40
        .mism_pos
        .iter()
        .zip(&re.mism_pos)
        .map(|(a, b)| 100.0 * (a - b) / hw)
        .collect();

    println!(
        "=== Rust Bench ({threads}T, N={}, full_basis={full_basis}, map={}x{}, r0, no flip) ===",
        idx.len(),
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
    println!(
        "  SVD k=20:          {:6.2} ms/frame (comb={:.2}, nms={:.2}, resc={:.2}) | +med={:.2} pp",
        (t20.combine_sec + t20.nms_sec + t20.rescore_sec) / n * 1e3,
        t20.combine_sec / n * 1e3,
        t20.nms_sec / n * 1e3,
        t20.rescore_sec / n * 1e3,
        median(diff20),
    );
    println!(
        "  SVD k=40:          {:6.2} ms/frame (comb={:.2}, nms={:.2}, resc={:.2}) | +med={:.2} pp",
        (t40.combine_sec + t40.nms_sec + t40.rescore_sec) / n * 1e3,
        t40.combine_sec / n * 1e3,
        t40.nms_sec / n * 1e3,
        t40.rescore_sec / n * 1e3,
        median(diff40),
    );
    println!("  rSVD (k=40) build: {:.3} s", basis.elapsed_svd_sec);

    Ok(())
}

fn run_eval(
    map: PathBuf,
    frames: PathBuf,
    eval_json: PathBuf,
    split: String,
    threads: usize,
) -> Result<()> {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build_global()
        .ok();

    let s = io::binarize_ids(&io::load_biome_ids(&map)?, &split)?;
    let all_f = io::load_frames_pm1(&frames, 128)?;
    let meta = io::load_eval_meta(&eval_json)?;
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
        "Rust Eval (N={n}, split={split}, sym8+flip, {threads}T, {:.1}s): median={:.2}%, p90={:.2}%, mean={:.2}%",
        total_sec,
        median(pcts.clone()),
        percentile(pcts, 90.0),
        mean
    );

    Ok(())
}

fn run_sweep(
    map: PathBuf,
    frames: PathBuf,
    eval_json: PathBuf,
    step_deg: usize,
    n_frames: usize,
    threads: usize,
    out_json: Option<PathBuf>,
) -> Result<()> {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build_global()
        .ok();

    let s = io::binarize_ids(&io::load_biome_ids(&map)?, "ocean")?;
    let all_f = io::load_frames_pm1(&frames, 128)?;
    let meta = io::load_eval_meta(&eval_json)?;

    let stride_idx: Vec<usize> = (0..n_frames)
        .map(|i| meta.eval_indices[i * (meta.eval_indices.len() - 1) / (n_frames.max(2) - 1)])
        .collect();
    let fs = io::select_frames(&all_f, &stride_idx);
    let n = fs.dim().0;

    let mut best: Vec<SweepMatch> = stride_idx
        .iter()
        .map(|&fr| SweepMatch {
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
    let mut theta = 0usize;

    while theta < 90 {
        let (first_t, first_w) =
            rotate::rotate_frame_masked(&fs.slice(s![0, .., ..]).to_owned(), theta as f64);
        let (hr, wr) = first_t.dim();

        let mut tw_base = Array3::<f32>::zeros((n, hr, wr));
        let mut w_sums = vec![0.0f64; n];
        tw_base.slice_mut(s![0, .., ..]).assign(&first_t);
        w_sums[0] = first_w;

        for i in 1..n {
            let (ti, wi) =
                rotate::rotate_frame_masked(&fs.slice(s![i, .., ..]).to_owned(), theta as f64);
            tw_base.slice_mut(s![i, .., ..]).assign(&ti);
            w_sums[i] = wi;
        }

        for sym in rotate::ALL8 {
            let fv = rotate::apply_sym_batch(&tw_base, sym);
            let r = correlate::exact_search(&s, &fv, 512, true, Some(&w_sums));
            let mn = r.mism_neg.unwrap();
            let yn = r.y_neg.unwrap();
            let xn = r.x_neg.unwrap();

            for i in 0..n {
                let p_pct = 100.0 * r.mism_pos[i] / w_sums[i];
                if p_pct < best[i].mism_pct {
                    best[i] = SweepMatch {
                        frame: stride_idx[i],
                        mism_pct: p_pct,
                        theta_deg: theta as f64,
                        sym: format!("{sym:?}"),
                        pol: 1,
                        y: r.y_pos[i],
                        x: r.x_pos[i],
                    };
                }

                let n_pct = 100.0 * mn[i] / w_sums[i];
                if n_pct < best[i].mism_pct {
                    best[i] = SweepMatch {
                        frame: stride_idx[i],
                        mism_pct: n_pct,
                        theta_deg: theta as f64,
                        sym: format!("{sym:?}"),
                        pol: -1,
                        y: yn[i],
                        x: xn[i],
                    };
                }
            }
        }

        theta += step_deg;
    }

    let el = t0.elapsed().as_secs_f64();
    let pcts: Vec<f64> = best.iter().map(|b| b.mism_pct).collect();

    println!(
        "Rust Sweep (step={step_deg} deg, N={n}, {threads}T): median={:.2}%, p90={:.2}%, {:.0} ms/frame ({:.1}s total)",
        median(pcts.clone()),
        percentile(pcts, 90.0),
        el / n as f64 * 1e3,
        el
    );

    if let Some(p) = out_json {
        std::fs::write(p, serde_json::to_string_pretty(&best)?)?;
    }

    Ok(())
}

fn run_breakeven(
    map4096: PathBuf,
    frames: PathBuf,
    eval_json: PathBuf,
    n_frames: usize,
    threads: usize,
    out_json: Option<PathBuf>,
) -> Result<()> {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build_global()
        .ok();
    let par = if threads <= 1 {
        Par::Seq
    } else {
        Par::rayon(threads)
    };

    let ids4096 = io::load_biome_ids(&map4096)?;
    let all_f = io::load_frames_pm1(&frames, 128)?;
    let meta = io::load_eval_meta(&eval_json)?;

    let idx = &meta.eval_indices[..n_frames.min(meta.eval_indices.len())];
    let fs = io::select_frames(&all_f, idx);
    let n = idx.len() as f64;
    let hw = (fs.dim().1 * fs.dim().2) as f64;

    let basis = slice_basis(svd::build_svd_basis(&all_f, 60, 42, par), idx);
    println!(
        "Built full-video 6572-frame rSVD (k=60) in {:.3} s ({threads}T)",
        basis.elapsed_svd_sec
    );

    let mut rows = Vec::new();

    for &l in &[512usize, 1024, 2048, 4096] {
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

        for &k in &[5usize, 10, 15, 20, 25, 30, 40, 60] {
            let (rs, t) = svd::svd_search_and_rescore(&s, &fs, &basis, k, 50, 512, 8, false, par);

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

    if let Some(p) = out_json {
        std::fs::write(p, serde_json::to_string_pretty(&rows)?)?;
    }

    Ok(())
}

fn main() -> Result<()> {
    match Cli::parse().cmd {
        Cmd::Bench {
            map,
            frames,
            eval_json,
            n_frames,
            threads,
            full_basis,
        } => run_bench(map, frames, eval_json, n_frames, threads, full_basis),
        Cmd::Eval {
            map,
            frames,
            eval_json,
            split,
            threads,
        } => run_eval(map, frames, eval_json, split, threads),
        Cmd::Sweep {
            map,
            frames,
            eval_json,
            step_deg,
            n_frames,
            threads,
            out_json,
        } => run_sweep(
            map, frames, eval_json, step_deg, n_frames, threads, out_json,
        ),
        Cmd::Breakeven {
            map4096,
            frames,
            eval_json,
            n_frames,
            threads,
            out_json,
        } => run_breakeven(map4096, frames, eval_json, n_frames, threads, out_json),
    }
}
