use crate::util::{EVAL_JSON, FRAMES, MAP_2048, init_threads, write_json};
use anyhow::{Result, ensure};
use badapple_core::format::{Choice, FrameMatch, SplitFrameMatch, TileMatch};
use badapple_core::stats::{median, percentile_nearest};
use badapple_core::{io, rotate, svd};
use ndarray::{Array3, s};
use std::path::PathBuf;
use std::time::Instant;

#[derive(clap::Args)]
pub struct Args {
    #[arg(long, default_value = MAP_2048)]
    map: PathBuf,
    #[arg(long, default_value = FRAMES)]
    frames: PathBuf,
    /// SVD rank (number of basis images).
    #[arg(long, default_value_t = 20)]
    k: usize,
    /// Frames (or tiles) per SVD search batch.
    #[arg(long, default_value_t = 512)]
    batch: usize,
    #[arg(long, default_value_t = 12)]
    threads: usize,
    #[arg(long)]
    out_json: PathBuf,
    /// Cut each frame into R x C tiles and match every tile independently.
    #[arg(long, num_args = 2, value_names = ["R", "C"], default_values_t = [1usize, 1usize])]
    split: Vec<usize>,
    /// Match only the evaluation frames instead of the whole video.
    #[arg(long, default_value_t = false)]
    eval_only: bool,
    #[arg(long, default_value = EVAL_JSON)]
    eval_json: PathBuf,
}

/// Stack every frame's `split_r x split_c` tiles as `(n * split_r * split_c, th, tw)`,
/// frame-major and row-major within a frame.
fn stack_tiles(frames: &Array3<f32>, split_r: usize, split_c: usize) -> Array3<f32> {
    let (n, h, w) = frames.dim();
    let (th, tw) = (h / split_r, w / split_c);
    let mut tiles = Array3::<f32>::zeros((n * split_r * split_c, th, tw));
    for fi in 0..n {
        for r in 0..split_r {
            for c in 0..split_c {
                let tid = (fi * split_r + r) * split_c + c;
                tiles.slice_mut(s![tid, .., ..]).assign(&frames.slice(s![
                    fi,
                    r * th..(r + 1) * th,
                    c * tw..(c + 1) * tw
                ]));
            }
        }
    }
    tiles
}

pub fn run(a: Args) -> Result<()> {
    let (split_r, split_c) = (a.split[0], a.split[1]);
    ensure!(split_r >= 1 && split_c >= 1, "split dims must be >= 1");
    ensure!(
        48usize.is_multiple_of(split_r) && 64usize.is_multiple_of(split_c),
        "48 must be divisible by R ({split_r}) and 64 by C ({split_c})"
    );
    let par = init_threads(a.threads);

    let t_all = Instant::now();
    let s = io::binarize_ids(&io::load_biome_ids(&a.map)?, "ocean")?;
    let all_f = io::load_frames_pm1(&a.frames, 128)?;
    let (frame_indices, sel_f) = if a.eval_only {
        let idx = io::load_eval_meta(&a.eval_json)?.eval_indices;
        let sel = io::select_frames(&all_f, &idx);
        (idx, sel)
    } else {
        ((0..all_f.dim().0).collect(), all_f)
    };

    let (n_frames, h, w) = sel_f.dim();
    ensure!(h == 48 && w == 64, "expected 48x64 frames, got {h}x{w}");
    let (th, tw) = (h / split_r, w / split_c);
    let tile_hw = (th * tw) as f64;
    let n_per_frame = split_r * split_c;
    let all_tiles = stack_tiles(&sel_f, split_r, split_c);
    let n_tiles = all_tiles.dim().0;
    let k_eff = a.k.min(th * tw).min(n_tiles);

    let unset = Choice {
        mism_pct: 100.0,
        sym: String::new(),
        y: 0,
        x: 0,
    };
    let mut best_pos = vec![unset; n_tiles];
    let mut best_neg = best_pos.clone();

    for sym in rotate::ALL8 {
        let t_sym = Instant::now();
        let rot_t = rotate::apply_sym_batch(&all_tiles, sym);
        let full_basis = svd::build_svd_basis(&rot_t, k_eff, 42, par);
        let sym_name = format!("{sym:?}");

        for start in (0..n_tiles).step_by(a.batch) {
            let end = (start + a.batch).min(n_tiles);
            let idx: Vec<usize> = (start..end).collect();
            let sub_t = rot_t.slice(s![start..end, .., ..]).to_owned();
            let sub_basis = full_basis.select_frames(&idx);

            let (res, _) = svd::svd_search_and_rescore(
                &s,
                &sub_t,
                &sub_basis,
                svd::SvdSearch::new(k_eff, true),
                par,
            );
            let (mn, yn, xn) = (
                res.mism_neg.as_ref().unwrap(),
                res.y_neg.as_ref().unwrap(),
                res.x_neg.as_ref().unwrap(),
            );

            for local in 0..(end - start) {
                let gi = start + local;
                let mp_pct = 100.0 * res.mism_pos[local] / tile_hw;
                if mp_pct < best_pos[gi].mism_pct {
                    best_pos[gi] = Choice {
                        mism_pct: mp_pct,
                        sym: sym_name.clone(),
                        y: res.y_pos[local],
                        x: res.x_pos[local],
                    };
                }
                let mn_pct = 100.0 * mn[local] / tile_hw;
                if mn_pct < best_neg[gi].mism_pct {
                    best_neg[gi] = Choice {
                        mism_pct: mn_pct,
                        sym: sym_name.clone(),
                        y: yn[local],
                        x: xn[local],
                    };
                }
            }
        }

        eprintln!(
            "  split {split_r}x{split_c} sym {sym_name:>4}: done in {:.2} s",
            t_sym.elapsed().as_secs_f64()
        );
    }

    // Frame-level mismatch: one polarity per frame, the one with the lower tile sum.
    let frame_misms: Vec<f64> = (0..n_frames)
        .map(|fi| {
            let tiles = fi * n_per_frame..(fi + 1) * n_per_frame;
            let sum_pos: f64 = tiles.clone().map(|t| best_pos[t].mism_pct).sum();
            let sum_neg: f64 = tiles.map(|t| best_neg[t].mism_pct).sum();
            sum_pos.min(sum_neg) / n_per_frame as f64
        })
        .collect();
    let mean = frame_misms.iter().sum::<f64>() / n_frames as f64;

    if n_per_frame == 1 {
        let out: Vec<FrameMatch<Choice>> = (0..n_frames)
            .map(|fi| FrameMatch {
                frame: frame_indices[fi],
                pos: best_pos[fi].clone(),
                neg: best_neg[fi].clone(),
                cands: Vec::new(),
            })
            .collect();
        write_json(&a.out_json, &out, false)?;
    } else {
        let out: Vec<SplitFrameMatch<Choice>> = (0..n_frames)
            .map(|fi| SplitFrameMatch {
                frame: frame_indices[fi],
                split: [split_r, split_c],
                tiles: (0..n_per_frame)
                    .map(|t| TileMatch {
                        r: t / split_c,
                        c: t % split_c,
                        pos: best_pos[fi * n_per_frame + t].clone(),
                        neg: best_neg[fi * n_per_frame + t].clone(),
                    })
                    .collect(),
            })
            .collect();
        write_json(&a.out_json, &out, false)?;
    }

    println!(
        "Matched {n_frames} frames (split={split_r}x{split_c}, tile={th}x{tw}, SVD k={k_eff}, sym8+flip, {}T) in {:.1} s | median={:.2}%, p90={:.2}%, mean={mean:.2}%",
        a.threads,
        t_all.elapsed().as_secs_f64(),
        median(frame_misms.clone()),
        percentile_nearest(frame_misms, 90.0),
    );
    Ok(())
}
