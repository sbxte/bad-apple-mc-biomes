use anyhow::Result;
use badapple_mc::{correlate, io, popcount, rotate, smooth, svd, video};
use clap::{Parser, Subcommand};
use faer::Par;
use ndarray::{Array3, s};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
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
    /// Time a full dense thin SVD of the 3072 x N frame matrix against randomized SVD.
    FullSvd {
        #[arg(long, default_value = "../data/frames/badapple_64x48.npy")]
        frames: PathBuf,
        #[arg(long, default_value_t = 40)]
        k: usize,
        #[arg(long, default_value_t = 12)]
        threads: usize,
    },
    MatchVideo {
        #[arg(long, default_value = "../data/maps/ids_NEWEST_seed1_s4_n2048.npy")]
        map: PathBuf,
        #[arg(long, default_value = "../data/frames/badapple_64x48.npy")]
        frames: PathBuf,
        #[arg(long, default_value_t = 20)]
        k: usize,
        #[arg(long, default_value_t = 512)]
        batch: usize,
        #[arg(long, default_value_t = 12)]
        threads: usize,
        #[arg(long)]
        out_json: PathBuf,
        #[arg(long, num_args = 2, value_names = ["R", "C"], default_values_t = [1usize, 1usize])]
        split: Vec<usize>,
        #[arg(long, default_value_t = false)]
        eval_only: bool,
        #[arg(long, default_value = "../data/eval_frames.json")]
        eval_json: PathBuf,
    },
    SweepVideo {
        #[arg(long, default_value = "../data/maps/ids_NEWEST_seed1_s4_n2048.npy")]
        map: PathBuf,
        #[arg(long, default_value = "../data/frames/badapple_64x48.npy")]
        frames: PathBuf,
        #[arg(long, default_value_t = 0)]
        start: usize,
        #[arg(long)]
        end: Option<usize>,
        #[arg(long, default_value_t = 15)]
        step_deg: usize,
        #[arg(long, default_value_t = 16)]
        batch: usize,
        #[arg(long, default_value_t = 64)]
        cands: usize,
        #[arg(long, default_value_t = 8)]
        ckpt_every: usize,
        #[arg(long, default_value_t = 12)]
        threads: usize,
        #[arg(long)]
        out_json: PathBuf,
        #[arg(long, default_value_t = false)]
        resume: bool,
    },
    /// Temporal Viterbi smoothing over per-frame candidate matches.
    Smooth {
        #[arg(long)]
        matches: PathBuf,
        #[arg(long)]
        out: PathBuf,
        #[arg(long, default_value_t = 12.0)]
        lam_pol: f64,
        #[arg(long, default_value_t = 8.0)]
        lam_pos: f64,
        #[arg(long, default_value_t = 48.0)]
        pos_cap: f64,
        #[arg(long, default_value_t = 6.0)]
        lam_rot: f64,
        #[arg(long, default_value_t = 8.0)]
        lam_mir: f64,
    },
    /// Merge chunked sweep-video JSON files into one sorted JSON.
    Merge {
        #[arg(long)]
        out: PathBuf,
        #[arg(long, default_value_t = false)]
        allow_partial: bool,
        #[arg(required = true)]
        chunks: Vec<PathBuf>,
    },
    /// Render matched frames (path, matches, or split mosaic) to MP4 via cubiomes_render + ffmpeg.
    Render {
        #[arg(long)]
        path: Option<PathBuf>,
        #[arg(long)]
        matches: Option<PathBuf>,
        #[arg(long)]
        split_matches: Option<PathBuf>,
        #[arg(long, default_value = "../data/frames/badapple_64x48.npy")]
        frames: PathBuf,
        #[arg(long)]
        render_bin: Option<PathBuf>,
        #[arg(long)]
        out: PathBuf,
        #[arg(long)]
        audio: Option<PathBuf>,
        #[arg(long, default_value_t = false)]
        grid: bool,
        #[arg(long, default_value_t = 2048)]
        map_size: usize,
        #[arg(long, default_value_t = 3)]
        panel_scale: usize,
        #[arg(long, default_value_t = 2.0)]
        pol_penalty: f64,
        #[arg(long, default_value_t = 30)]
        fps: usize,
        #[arg(long, default_value_t = 0)]
        start: usize,
        #[arg(long)]
        end: Option<usize>,
        #[arg(long)]
        max_frames: Option<usize>,
        #[arg(long, default_value_t = 4)]
        threads: usize,
    },
}

#[derive(Serialize, Clone)]
struct PolChoice {
    mism_pct: f64,
    sym: String,
    y: usize,
    x: usize,
}

#[derive(Serialize)]
struct VideoFrameMatch {
    frame: usize,
    pos: PolChoice,
    neg: PolChoice,
}

#[derive(Serialize)]
struct SplitTileMatch {
    r: usize,
    c: usize,
    pos: PolChoice,
    neg: PolChoice,
}

#[derive(Serialize)]
struct SplitVideoFrameMatch {
    frame: usize,
    split: [usize; 2],
    tiles: Vec<SplitTileMatch>,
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

#[derive(Serialize, Deserialize, Clone)]
struct SweepPolChoice {
    mism_pct: f64,
    theta_deg: f64,
    sym: String,
    y: usize,
    x: usize,
}

#[derive(Serialize, Deserialize, Clone)]
struct SweepCand {
    mism_pct: f64,
    theta_deg: f64,
    sym: String,
    pol: i32,
    y: usize,
    x: usize,
}

#[derive(Serialize, Deserialize, Clone)]
struct SweepVideoFrameMatch {
    frame: usize,
    pos: SweepPolChoice,
    neg: SweepPolChoice,
    #[serde(default)]
    cands: Vec<SweepCand>,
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

fn read_peak_rss_mb() -> Option<f64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            let kb: f64 = rest.split_whitespace().next()?.parse().ok()?;
            return Some(kb / 1024.0);
        }
    }
    None
}

#[allow(clippy::too_many_arguments)]
fn run_sweep_video(
    map: PathBuf,
    frames: PathBuf,
    start: usize,
    end: Option<usize>,
    step_deg: usize,
    batch: usize,
    cands_k: usize,
    ckpt_every: usize,
    threads: usize,
    out_json: PathBuf,
    resume: bool,
) -> Result<()> {
    anyhow::ensure!(step_deg > 0, "step_deg must be > 0");
    anyhow::ensure!(batch > 0, "batch must be > 0");
    anyhow::ensure!(cands_k >= 2, "cands must be >= 2");
    anyhow::ensure!(ckpt_every > 0, "ckpt_every must be > 0");

    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build_global()
        .ok();

    let s = io::binarize_ids(&io::load_biome_ids(&map)?, "ocean")?;
    let all_f = io::load_frames_pm1(&frames, 128)?;
    let total_frames = all_f.dim().0;
    let end = end.unwrap_or(total_frames).min(total_frames);
    anyhow::ensure!(start <= end, "start ({start}) must be <= end ({end})");

    let mut done_map: BTreeMap<usize, SweepVideoFrameMatch> = BTreeMap::new();
    if resume && out_json.exists() {
        let existing: Vec<SweepVideoFrameMatch> =
            serde_json::from_str(&std::fs::read_to_string(&out_json)?)?;
        for m in existing {
            done_map.insert(m.frame, m);
        }
    }

    let pending: Vec<usize> = (start..end)
        .filter(|fr| !done_map.contains_key(fr))
        .collect();
    let total_pending = pending.len();

    if let Some(parent) = out_json.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let tmp_path = {
        let mut os = out_json.as_os_str().to_os_string();
        os.push(".tmp");
        PathBuf::from(os)
    };

    if total_pending == 0 {
        let sorted: Vec<&SweepVideoFrameMatch> = done_map.values().collect();
        std::fs::write(&tmp_path, serde_json::to_string(&sorted)?)?;
        std::fs::rename(&tmp_path, &out_json)?;
        println!(
            "frames {start}..{end} already complete ({} total)",
            done_map.len()
        );
        return Ok(());
    }

    let t_start = Instant::now();
    let mut processed = 0usize;
    let mut batches_done = 0usize;

    for chunk in pending.chunks(batch) {
        let t_batch = Instant::now();
        let fs = io::select_frames(&all_f, chunk);
        let n = fs.dim().0;

        let empty_choice = SweepPolChoice {
            mism_pct: f64::INFINITY,
            theta_deg: 0.0,
            sym: "R0".into(),
            y: 0,
            x: 0,
        };
        let mut best_pos = vec![empty_choice.clone(); n];
        let mut best_neg = vec![empty_choice; n];
        let mut pools: Vec<Vec<SweepCand>> = (0..n).map(|_| Vec::new()).collect();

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
                let per_frame_cands = correlate::exact_search_cands(&s, &fv, 512, Some(&w_sums));
                let sym_s = format!("{sym:?}");

                for i in 0..n {
                    let ws = w_sums[i];
                    for c in &per_frame_cands[i] {
                        let pct = 100.0 * c.mism / ws;
                        if c.pol > 0 && pct < best_pos[i].mism_pct {
                            best_pos[i] = SweepPolChoice {
                                mism_pct: pct,
                                theta_deg: theta as f64,
                                sym: sym_s.clone(),
                                y: c.y,
                                x: c.x,
                            };
                        } else if c.pol < 0 && pct < best_neg[i].mism_pct {
                            best_neg[i] = SweepPolChoice {
                                mism_pct: pct,
                                theta_deg: theta as f64,
                                sym: sym_s.clone(),
                                y: c.y,
                                x: c.x,
                            };
                        }

                        pools[i].push(SweepCand {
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

            theta += step_deg;
        }

        for i in 0..n {
            let fr = chunk[i];
            let pool = &mut pools[i];
            pool.sort_by(|a, b| a.mism_pct.total_cmp(&b.mism_pct));
            pool.truncate(cands_k);

            // Guarantee both best positive and best negative candidates are present.
            let has_pos = pool.iter().any(|c| {
                c.pol == 1
                    && c.y == best_pos[i].y
                    && c.x == best_pos[i].x
                    && c.sym == best_pos[i].sym
                    && (c.theta_deg - best_pos[i].theta_deg).abs() < 1e-9
            });
            if !has_pos {
                let bp = SweepCand {
                    mism_pct: best_pos[i].mism_pct,
                    theta_deg: best_pos[i].theta_deg,
                    sym: best_pos[i].sym.clone(),
                    pol: 1,
                    y: best_pos[i].y,
                    x: best_pos[i].x,
                };
                if pool.len() == cands_k {
                    *pool.last_mut().unwrap() = bp;
                } else {
                    pool.push(bp);
                }
            }

            let has_neg = pool.iter().any(|c| {
                c.pol == -1
                    && c.y == best_neg[i].y
                    && c.x == best_neg[i].x
                    && c.sym == best_neg[i].sym
                    && (c.theta_deg - best_neg[i].theta_deg).abs() < 1e-9
            });
            if !has_neg {
                let bn = SweepCand {
                    mism_pct: best_neg[i].mism_pct,
                    theta_deg: best_neg[i].theta_deg,
                    sym: best_neg[i].sym.clone(),
                    pol: -1,
                    y: best_neg[i].y,
                    x: best_neg[i].x,
                };
                if pool.len() == cands_k {
                    // Replace the worst candidate that isn't best_pos.
                    if let Some(pos_idx) = pool.iter().rposition(|c| {
                        !(c.pol == 1
                            && c.y == best_pos[i].y
                            && c.x == best_pos[i].x
                            && c.sym == best_pos[i].sym
                            && (c.theta_deg - best_pos[i].theta_deg).abs() < 1e-9)
                    }) {
                        pool[pos_idx] = bn;
                    }
                } else {
                    pool.push(bn);
                }
            }

            pool.sort_by(|a, b| a.mism_pct.total_cmp(&b.mism_pct));

            done_map.insert(
                fr,
                SweepVideoFrameMatch {
                    frame: fr,
                    pos: best_pos[i].clone(),
                    neg: best_neg[i].clone(),
                    cands: std::mem::take(pool),
                },
            );
        }

        processed += n;
        batches_done += 1;
        let is_final = processed == total_pending;
        if batches_done % ckpt_every == 0 || is_final {
            let sorted: Vec<&SweepVideoFrameMatch> = done_map.values().collect();
            std::fs::write(&tmp_path, serde_json::to_string(&sorted)?)?;
            std::fs::rename(&tmp_path, &out_json)?;
        }

        let batch_ms = t_batch.elapsed().as_secs_f64() / n as f64 * 1e3;
        let avg_sec_per_f = t_start.elapsed().as_secs_f64() / processed as f64;
        let eta_sec = avg_sec_per_f * (total_pending - processed) as f64;
        let a = chunk[0];
        let b = chunk[n - 1] + 1;
        let rss_str = read_peak_rss_mb()
            .map(|mb| format!(", peak RSS {mb:.0} MB"))
            .unwrap_or_default();
        println!(
            "frames {a}..{b} done, {batch_ms:.1} ms/frame, ETA {:.1}s ({processed}/{total_pending}{rss_str})",
            eta_sec
        );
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

fn run_match_video(
    map: PathBuf,
    frames: PathBuf,
    k: usize,
    batch: usize,
    threads: usize,
    out_json: PathBuf,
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

    let t_all = Instant::now();
    let s = io::binarize_ids(&io::load_biome_ids(&map)?, "ocean")?;
    let all_f = io::load_frames_pm1(&frames, 128)?;
    let (n, h, w) = all_f.dim();
    let hw = (h * w) as f64;

    let mut best_pos: Vec<PolChoice> = vec![
        PolChoice {
            mism_pct: 100.0,
            sym: String::new(),
            y: 0,
            x: 0,
        };
        n
    ];
    let mut best_neg = best_pos.clone();

    for sym in rotate::ALL8 {
        let t_sym = Instant::now();
        let rot_f = rotate::apply_sym_batch(&all_f, sym);
        let full_basis = svd::build_svd_basis(&rot_f, k, 42, par);
        let sym_name = format!("{sym:?}");

        let mut start = 0;
        while start < n {
            let end = (start + batch).min(n);
            let idx: Vec<usize> = (start..end).collect();
            let sub_f = rot_f.slice(s![start..end, .., ..]).to_owned();
            let sub_basis = slice_basis_ref(&full_basis, &idx);

            let (res, _) =
                svd::svd_search_and_rescore(&s, &sub_f, &sub_basis, k, 50, 512, 8, true, par);
            let mn = res.mism_neg.as_ref().unwrap();
            let yn = res.y_neg.as_ref().unwrap();
            let xn = res.x_neg.as_ref().unwrap();

            for local in 0..(end - start) {
                let gi = start + local;
                let mp_pct = 100.0 * res.mism_pos[local] / hw;
                if mp_pct < best_pos[gi].mism_pct {
                    best_pos[gi] = PolChoice {
                        mism_pct: mp_pct,
                        sym: sym_name.clone(),
                        y: res.y_pos[local],
                        x: res.x_pos[local],
                    };
                }

                let mn_pct = 100.0 * mn[local] / hw;
                if mn_pct < best_neg[gi].mism_pct {
                    best_neg[gi] = PolChoice {
                        mism_pct: mn_pct,
                        sym: sym_name.clone(),
                        y: yn[local],
                        x: xn[local],
                    };
                }
            }

            start = end;
        }

        eprintln!(
            "  sym {:>4}: done in {:.2} s",
            sym_name,
            t_sym.elapsed().as_secs_f64()
        );
    }

    let best_any: Vec<f64> = (0..n)
        .map(|i| best_pos[i].mism_pct.min(best_neg[i].mism_pct))
        .collect();
    let med = median(best_any.clone());
    let p90 = percentile(best_any, 90.0);

    let out: Vec<VideoFrameMatch> = (0..n)
        .map(|i| VideoFrameMatch {
            frame: i,
            pos: best_pos[i].clone(),
            neg: best_neg[i].clone(),
        })
        .collect();

    std::fs::write(&out_json, serde_json::to_string(&out)?)?;
    println!(
        "Matched all {n} frames (SVD k={k}, sym8+flip, {threads}T) in {:.1} s | median={med:.2}%, p90={p90:.2}%",
        t_all.elapsed().as_secs_f64()
    );

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_match_video_split(
    map: PathBuf,
    frames: PathBuf,
    k: usize,
    batch: usize,
    threads: usize,
    out_json: PathBuf,
    split_r: usize,
    split_c: usize,
    eval_only: bool,
    eval_json: PathBuf,
) -> Result<()> {
    anyhow::ensure!(split_r >= 1 && split_c >= 1, "split dims must be >= 1");
    anyhow::ensure!(
        48 % split_r == 0 && 64 % split_c == 0,
        "48 must be divisible by R ({split_r}) and 64 by C ({split_c})"
    );

    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build_global()
        .ok();
    let par = if threads <= 1 {
        Par::Seq
    } else {
        Par::rayon(threads)
    };

    let t_all = Instant::now();
    let s = io::binarize_ids(&io::load_biome_ids(&map)?, "ocean")?;
    let all_f = io::load_frames_pm1(&frames, 128)?;

    let frame_indices: Vec<usize> = if eval_only {
        io::load_eval_meta(&eval_json)?.eval_indices
    } else {
        (0..all_f.dim().0).collect()
    };
    let sel_f = if eval_only {
        io::select_frames(&all_f, &frame_indices)
    } else {
        all_f
    };

    let (n_frames, h, w) = sel_f.dim();
    anyhow::ensure!(h == 48 && w == 64, "expected 48x64 frames, got {h}x{w}");
    let th = h / split_r;
    let tw = w / split_c;
    let tile_hw = (th * tw) as f64;
    let n_per_frame = split_r * split_c;
    let n_tiles = n_frames * n_per_frame;

    // Stack all N * R * C tiles as (n_tiles, th, tw)
    let mut all_tiles = Array3::<f32>::zeros((n_tiles, th, tw));
    for fi in 0..n_frames {
        for r in 0..split_r {
            for c in 0..split_c {
                let tid = fi * n_per_frame + r * split_c + c;
                let r0 = r * th;
                let c0 = c * tw;
                all_tiles
                    .slice_mut(s![tid, .., ..])
                    .assign(&sel_f.slice(s![fi, r0..r0 + th, c0..c0 + tw]));
            }
        }
    }

    let k_eff = k.min(th * tw).min(n_tiles);
    let mut best_pos: Vec<PolChoice> = vec![
        PolChoice {
            mism_pct: 100.0,
            sym: String::new(),
            y: 0,
            x: 0,
        };
        n_tiles
    ];
    let mut best_neg = best_pos.clone();

    for sym in rotate::ALL8 {
        let t_sym = Instant::now();
        let rot_t = rotate::apply_sym_batch(&all_tiles, sym);
        let full_basis = svd::build_svd_basis(&rot_t, k_eff, 42, par);
        let sym_name = format!("{sym:?}");

        let mut start = 0;
        while start < n_tiles {
            let end = (start + batch).min(n_tiles);
            let idx: Vec<usize> = (start..end).collect();
            let sub_t = rot_t.slice(s![start..end, .., ..]).to_owned();
            let sub_basis = slice_basis_ref(&full_basis, &idx);

            let (res, _) =
                svd::svd_search_and_rescore(&s, &sub_t, &sub_basis, k_eff, 50, 512, 8, true, par);
            let mn = res.mism_neg.as_ref().unwrap();
            let yn = res.y_neg.as_ref().unwrap();
            let xn = res.x_neg.as_ref().unwrap();

            for local in 0..(end - start) {
                let gi = start + local;
                let mp_pct = 100.0 * res.mism_pos[local] / tile_hw;
                if mp_pct < best_pos[gi].mism_pct {
                    best_pos[gi] = PolChoice {
                        mism_pct: mp_pct,
                        sym: sym_name.clone(),
                        y: res.y_pos[local],
                        x: res.x_pos[local],
                    };
                }

                let mn_pct = 100.0 * mn[local] / tile_hw;
                if mn_pct < best_neg[gi].mism_pct {
                    best_neg[gi] = PolChoice {
                        mism_pct: mn_pct,
                        sym: sym_name.clone(),
                        y: yn[local],
                        x: xn[local],
                    };
                }
            }

            start = end;
        }

        eprintln!(
            "  split {split_r}x{split_c} sym {:>4}: done in {:.2} s",
            sym_name,
            t_sym.elapsed().as_secs_f64()
        );
    }

    // Frame-level mismatch: shared polarity per frame = argmin of summed tile mismatch
    let mut frame_misms = Vec::with_capacity(n_frames);
    for fi in 0..n_frames {
        let base = fi * n_per_frame;
        let sum_pos: f64 = (0..n_per_frame).map(|t| best_pos[base + t].mism_pct).sum();
        let sum_neg: f64 = (0..n_per_frame).map(|t| best_neg[base + t].mism_pct).sum();
        frame_misms.push(sum_pos.min(sum_neg) / n_per_frame as f64);
    }
    let med = median(frame_misms.clone());
    let p90 = percentile(frame_misms.clone(), 90.0);
    let mean = frame_misms.iter().sum::<f64>() / n_frames as f64;

    if let Some(parent) = out_json.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }

    if split_r == 1 && split_c == 1 {
        let out: Vec<VideoFrameMatch> = (0..n_frames)
            .map(|fi| VideoFrameMatch {
                frame: frame_indices[fi],
                pos: best_pos[fi].clone(),
                neg: best_neg[fi].clone(),
            })
            .collect();
        std::fs::write(&out_json, serde_json::to_string(&out)?)?;
    } else {
        let out: Vec<SplitVideoFrameMatch> = (0..n_frames)
            .map(|fi| {
                let base = fi * n_per_frame;
                let mut tiles = Vec::with_capacity(n_per_frame);
                for r in 0..split_r {
                    for c in 0..split_c {
                        let tid = base + r * split_c + c;
                        tiles.push(SplitTileMatch {
                            r,
                            c,
                            pos: best_pos[tid].clone(),
                            neg: best_neg[tid].clone(),
                        });
                    }
                }
                SplitVideoFrameMatch {
                    frame: frame_indices[fi],
                    split: [split_r, split_c],
                    tiles,
                }
            })
            .collect();
        std::fs::write(&out_json, serde_json::to_string(&out)?)?;
    }

    println!(
        "Matched {n_frames} frames (split={split_r}x{split_c}, tile={th}x{tw}, SVD k={k_eff}, sym8+flip, {threads}T) in {:.1} s | median={med:.2}%, p90={p90:.2}%, mean={mean:.2}%",
        t_all.elapsed().as_secs_f64()
    );

    Ok(())
}

fn slice_basis_ref(full: &svd::SvdBasis, idx: &[usize]) -> svd::SvdBasis {
    let sub_coef = faer::Mat::<f32>::from_fn(idx.len(), full.k, |i, j| full.coef[(idx[i], j)]);

    svd::SvdBasis {
        k: full.k,
        h: full.h,
        w: full.w,
        basis: full.basis.clone(),
        singular_values: full.singular_values.clone(),
        coef: sub_coef,
        elapsed_svd_sec: full.elapsed_svd_sec,
    }
}

fn run_full_svd(frames: PathBuf, k: usize, threads: usize) -> Result<()> {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build_global()
        .ok();
    let par = if threads <= 1 {
        Par::Seq
    } else {
        Par::rayon(threads)
    };
    let ts = io::load_frames_pm1(&frames, 128)?;
    let (m, h, w) = ts.dim();
    let d = h * w;
    let sl = ts.as_slice().expect("contiguous");
    let a = faer::Mat::<f32>::from_fn(d, m, |r, c| sl[c * d + r]);
    println!("A is {d} x {m}, threads={threads}");

    let t0 = Instant::now();
    let (_u, sv_r) = svd::randomized_svd(&a, k, k.max(24), 5, 42, par);
    let t_rand = t0.elapsed().as_secs_f64();

    let t1 = Instant::now();
    let full = a.thin_svd().expect("faer thin_svd failed");
    let t_full = t1.elapsed().as_secs_f64();
    let s_full = full.S().column_vector();
    let mut max_rel = 0.0f64;
    for i in 0..sv_r.len() {
        let rel = ((sv_r[i] - s_full[i]).abs() / s_full[i]) as f64;
        max_rel = max_rel.max(rel);
    }
    println!(
        "randomized k={k}: {t_rand:.3} s | faer full thin_svd: {t_full:.3} s | speedup {:.1}x | max rel sigma err {max_rel:.3e}",
        t_full / t_rand
    );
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
        Cmd::FullSvd { frames, k, threads } => run_full_svd(frames, k, threads),
        Cmd::MatchVideo {
            map,
            frames,
            k,
            batch,
            threads,
            out_json,
            split,
            eval_only,
            eval_json,
        } => {
            let (sr, sc) = (split[0], split[1]);
            if sr == 1 && sc == 1 && !eval_only {
                run_match_video(map, frames, k, batch, threads, out_json)
            } else {
                run_match_video_split(
                    map, frames, k, batch, threads, out_json, sr, sc, eval_only, eval_json,
                )
            }
        }
        Cmd::SweepVideo {
            map,
            frames,
            start,
            end,
            step_deg,
            batch,
            cands,
            ckpt_every,
            threads,
            out_json,
            resume,
        } => run_sweep_video(
            map, frames, start, end, step_deg, batch, cands, ckpt_every, threads, out_json, resume,
        ),
        Cmd::Smooth {
            matches,
            out,
            lam_pol,
            lam_pos,
            pos_cap,
            lam_rot,
            lam_mir,
        } => smooth::run_smooth(matches, out, lam_pol, lam_pos, pos_cap, lam_rot, lam_mir),
        Cmd::Merge {
            out,
            allow_partial,
            chunks,
        } => smooth::run_merge(out, chunks, allow_partial),
        Cmd::Render {
            path,
            matches,
            split_matches,
            frames,
            render_bin,
            out,
            audio,
            grid,
            map_size,
            panel_scale,
            pol_penalty,
            fps,
            start,
            end,
            max_frames,
            threads,
        } => video::run_render(video::RenderConfig {
            path_json: path,
            matches_json: matches,
            split_matches_json: split_matches,
            frames_npy: frames,
            render_bin,
            out_mp4: out,
            audio,
            grid,
            map_size,
            panel_scale,
            pol_penalty,
            fps,
            start,
            end,
            max_frames,
            threads,
        }),
    }
}
