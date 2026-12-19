use crate::smooth::{MatchEntry, PathEntry, PolChoiceIn, match_to_render_query, sym_info};
use ab_glyph::{Font, FontRef, PxScale, ScaleFont, point};
use anyhow::{Context, Result, bail, ensure};
use ndarray::Array3;
use ndarray_npy::read_npy;
use rayon::prelude::*;
use serde::Deserialize;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Instant;

static FONT_BYTES: &[u8] = include_bytes!("../assets/DejaVuSansMono.ttf");

const OCEAN_IDS: [u8; 10] = [0, 10, 24, 44, 45, 46, 47, 48, 49, 50];

const BIOME_COLORS: &[(u8, [u8; 3])] = &[
    (0, [0, 0, 112]),
    (1, [141, 179, 96]),
    (2, [250, 148, 24]),
    (3, [96, 96, 96]),
    (4, [5, 102, 33]),
    (5, [11, 102, 89]),
    (6, [7, 249, 178]),
    (7, [0, 0, 255]),
    (10, [112, 112, 214]),
    (11, [160, 160, 255]),
    (12, [255, 255, 255]),
    (14, [255, 0, 255]),
    (16, [250, 222, 85]),
    (21, [83, 123, 9]),
    (23, [98, 139, 23]),
    (24, [0, 0, 48]),
    (25, [162, 162, 132]),
    (26, [250, 240, 192]),
    (27, [48, 116, 68]),
    (29, [64, 81, 26]),
    (30, [49, 85, 74]),
    (32, [89, 102, 81]),
    (35, [189, 178, 95]),
    (36, [167, 157, 100]),
    (37, [217, 69, 21]),
    (38, [176, 151, 101]),
    (44, [0, 0, 172]),
    (45, [0, 0, 144]),
    (46, [32, 32, 112]),
    (48, [0, 0, 64]),
    (49, [32, 32, 56]),
    (50, [64, 64, 144]),
    (129, [181, 219, 136]),
    (132, [45, 142, 73]),
    (140, [180, 220, 220]),
    (149, [123, 163, 49]),
    (155, [88, 156, 108]),
    (160, [129, 142, 121]),
    (177, [140, 164, 96]),
    (178, [223, 236, 229]),
    (179, [218, 237, 235]),
    (180, [192, 216, 224]),
    (181, [234, 245, 245]),
    (182, [160, 160, 160]),
    (185, [247, 185, 204]),
];

struct Luts {
    biome: [[u8; 3]; 256],
    is_ocean: [bool; 256],
}

impl Luts {
    fn new() -> Self {
        let mut biome = [[120u8, 120, 120]; 256];
        for &(id, col) in BIOME_COLORS {
            biome[id as usize] = col;
        }
        let mut is_ocean = [false; 256];
        for id in OCEAN_IDS {
            is_ocean[id as usize] = true;
        }
        Self { biome, is_ocean }
    }
}

#[derive(Debug, Clone, Deserialize)]
struct SplitTileIn {
    r: usize,
    c: usize,
    pos: PolChoiceIn,
    neg: PolChoiceIn,
}

#[derive(Debug, Clone, Deserialize)]
struct SplitMatchEntry {
    frame: usize,
    split: [usize; 2],
    tiles: Vec<SplitTileIn>,
}

/// 2-state polarity Viterbi: minimize total mismatch plus `switch_penalty` (pp) per polarity flip.
fn viterbi_polarity(pos_neg_costs: &[(f64, f64)], switch_penalty: f64) -> Vec<i32> {
    let n = pos_neg_costs.len();
    let mut dp = vec![[0.0f64; 2]; n];
    let mut back = vec![[0usize; 2]; n];

    dp[0][0] = pos_neg_costs[0].0;
    dp[0][1] = pos_neg_costs[0].1;

    for i in 1..n {
        let costs = [pos_neg_costs[i].0, pos_neg_costs[i].1];
        for s in 0..2 {
            let stay = dp[i - 1][s];
            let swap = dp[i - 1][1 - s] + switch_penalty;
            if stay <= swap {
                dp[i][s] = stay + costs[s];
                back[i][s] = s;
            } else {
                dp[i][s] = swap + costs[s];
                back[i][s] = 1 - s;
            }
        }
    }

    let mut path_state = vec![0usize; n];
    path_state[n - 1] = if dp[n - 1][0] <= dp[n - 1][1] { 0 } else { 1 };
    for i in (0..n - 1).rev() {
        path_state[i] = back[i + 1][path_state[i + 1]];
    }

    let raw_pol: Vec<usize> = pos_neg_costs
        .iter()
        .map(|&(p, ng)| if p <= ng { 0 } else { 1 })
        .collect();
    let raw_flips = (1..n).filter(|&i| raw_pol[i] != raw_pol[i - 1]).count();
    let vit_flips = (1..n)
        .filter(|&i| path_state[i] != path_state[i - 1])
        .count();
    let mut raw_m: Vec<f64> = pos_neg_costs.iter().map(|&(p, ng)| p.min(ng)).collect();
    let mut vit_m: Vec<f64> = (0..n)
        .map(|i| {
            if path_state[i] == 0 {
                pos_neg_costs[i].0
            } else {
                pos_neg_costs[i].1
            }
        })
        .collect();
    raw_m.sort_by(|a, b| a.total_cmp(b));
    vit_m.sort_by(|a, b| a.total_cmp(b));
    let med = |v: &[f64]| {
        if v.len() % 2 == 1 {
            v[v.len() / 2]
        } else {
            0.5 * (v[v.len() / 2 - 1] + v[v.len() / 2])
        }
    };
    println!(
        "Polarity Viterbi (lambda={switch_penalty:.1} pp): flips {raw_flips} -> {vit_flips} | median {:.2}% -> {:.2}%",
        med(&raw_m),
        med(&vit_m)
    );

    path_state
        .into_iter()
        .map(|s| if s == 0 { 1 } else { -1 })
        .collect()
}

/// Draw anti-aliased ASCII text onto an RGB24 canvas at `(start_x, start_y)` (top-left).
fn draw_text_rgb(
    canvas: &mut [u8],
    vid_w: usize,
    vid_h: usize,
    font: &FontRef<'_>,
    text: &str,
    start_x: f32,
    start_y: f32,
    px_size: f32,
    fg: [u8; 3],
) {
    let scale = PxScale::from(px_size);
    let scaled = font.as_scaled(scale);
    let baseline = start_y + scaled.ascent();
    let mut caret_x = start_x;
    let mut prev_id = None;

    for ch in text.chars() {
        let gid = font.glyph_id(ch);
        if let Some(prev) = prev_id {
            caret_x += scaled.kern(prev, gid);
        }
        prev_id = Some(gid);

        let glyph = gid.with_scale_and_position(scale, point(caret_x, baseline));
        if let Some(outlined) = font.outline_glyph(glyph) {
            let bb = outlined.px_bounds();
            outlined.draw(|gx, gy, cov| {
                let px = bb.min.x as i32 + gx as i32;
                let py = bb.min.y as i32 + gy as i32;
                if px >= 0 && py >= 0 && (px as usize) < vid_w && (py as usize) < vid_h {
                    let a = cov.clamp(0.0, 1.0);
                    let off = (py as usize * vid_w + px as usize) * 3;
                    for c in 0..3 {
                        let bg_v = canvas[off + c] as f32;
                        let fg_v = fg[c] as f32;
                        canvas[off + c] = (bg_v * (1.0 - a) + fg_v * a).round() as u8;
                    }
                }
            });
        }
        caret_x += scaled.h_advance(gid);
    }
}

fn fill_bar_bg(canvas: &mut [u8], vid_w: usize, ph: usize, bar_h: usize, bg: [u8; 3]) {
    for y in ph..(ph + bar_h) {
        let row_off = y * vid_w * 3;
        for x in 0..vid_w {
            let off = row_off + x * 3;
            canvas[off] = bg[0];
            canvas[off + 1] = bg[1];
            canvas[off + 2] = bg[2];
        }
    }
}

fn draw_orig_panel(
    canvas: &mut [u8],
    vid_w: usize,
    frames_u8: &Array3<u8>,
    fr_idx: usize,
    panel_scale: usize,
) {
    let (_, h, w) = frames_u8.dim();
    for r in 0..h {
        for c in 0..w {
            let v = if frames_u8[[fr_idx, r, c]] >= 128 {
                255u8
            } else {
                0u8
            };
            let y0 = r * panel_scale;
            let x0 = c * panel_scale;
            for dy in 0..panel_scale {
                let row_off = (y0 + dy) * vid_w * 3;
                for dx in 0..panel_scale {
                    let off = row_off + (x0 + dx) * 3;
                    canvas[off] = v;
                    canvas[off + 1] = v;
                    canvas[off + 2] = v;
                }
            }
        }
    }
}

fn spawn_ffmpeg(
    vid_w: usize,
    vid_h: usize,
    fps: usize,
    audio: Option<&Path>,
    out_mp4: &Path,
) -> Result<std::process::Child> {
    if let Some(parent) = out_mp4.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }

    let mut cmd = Command::new("ffmpeg");
    cmd.args([
        "-y",
        "-loglevel",
        "warning",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        &format!("{vid_w}x{vid_h}"),
        "-r",
        &fps.to_string(),
        "-i",
        "-",
    ]);

    if let Some(a) = audio {
        cmd.arg("-i").arg(a);
        cmd.args(["-map", "0:v:0", "-map", "1:a:0?", "-c:a", "copy", "-shortest"]);
    }

    cmd.args([
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
    ])
    .arg(out_mp4)
    .stdin(Stdio::piped());

    cmd.spawn().context("failed to spawn ffmpeg")
}

fn resolve_render_bin(override_path: Option<PathBuf>) -> Result<PathBuf> {
    if let Some(p) = override_path {
        ensure!(p.exists(), "cubiomes_render not found at {}", p.display());
        return Ok(p);
    }
    for cand in [
        PathBuf::from("./cubiomes_render"),
        PathBuf::from("./rust_core/cubiomes_render"),
        PathBuf::from("../rust_core/cubiomes_render"),
    ] {
        if cand.exists() {
            return Ok(cand);
        }
    }
    bail!("could not locate cubiomes_render binary; pass --render-bin <path>")
}

#[derive(Debug, Clone)]
pub struct RenderConfig {
    pub path_json: Option<PathBuf>,
    pub matches_json: Option<PathBuf>,
    pub split_matches_json: Option<PathBuf>,
    pub frames_npy: PathBuf,
    pub render_bin: Option<PathBuf>,
    pub out_mp4: PathBuf,
    pub audio: Option<PathBuf>,
    pub grid: bool,
    pub map_size: usize,
    pub panel_scale: usize,
    pub pol_penalty: f64,
    pub fps: usize,
    pub start: usize,
    pub end: Option<usize>,
    pub max_frames: Option<usize>,
    pub threads: usize,
}

struct SingleFrameJob {
    fr_idx: usize,
    cx: f64,
    cz: f64,
    sym: String,
    theta: f64,
    pol: i32,
    mism: f64,
    query: String,
}

pub fn run_render(cfg: RenderConfig) -> Result<()> {
    rayon::ThreadPoolBuilder::new()
        .num_threads(cfg.threads)
        .build_global()
        .ok();

    let mode_count = cfg.path_json.is_some() as usize
        + cfg.matches_json.is_some() as usize
        + cfg.split_matches_json.is_some() as usize;
    ensure!(
        mode_count == 1,
        "specify exactly one of --path, --matches, or --split-matches"
    );

    let frames_u8: Array3<u8> = read_npy(&cfg.frames_npy)
        .with_context(|| format!("failed to read {}", cfg.frames_npy.display()))?;
    let render_bin = resolve_render_bin(cfg.render_bin.clone())?;
    let font = FontRef::try_from_slice(FONT_BYTES).context("failed to load embedded font")?;
    let luts = Luts::new();

    if let Some(ref split_path) = cfg.split_matches_json {
        return run_render_split(split_path, &cfg, &frames_u8, &render_bin, &font, &luts);
    }

    let pw = 64 * cfg.panel_scale;
    let ph = 48 * cfg.panel_scale;
    let bar_h = 24usize;
    let vid_w = pw * 3;
    let vid_h = ph + bar_h;
    let half_map = cfg.map_size as f64 / 2.0;
    let sample_scale = 4.0 / cfg.panel_scale as f64;

    let mut jobs: Vec<SingleFrameJob> = Vec::new();
    if let Some(ref p_json) = cfg.path_json {
        let rows: Vec<PathEntry> = serde_json::from_str(&std::fs::read_to_string(p_json)?)?;
        let end = cfg.end.unwrap_or(rows.len()).min(rows.len());
        let slice = &rows[cfg.start.min(end)..end];
        let take_n = cfg.max_frames.map_or(slice.len(), |m| m.min(slice.len()));
        for row in &slice[..take_n] {
            let c = &row.choice;
            let (cx, cz, ang, mir) =
                match_to_render_query(&c.sym, c.theta_deg, c.y, c.x, half_map)?;
            jobs.push(SingleFrameJob {
                fr_idx: row.frame,
                cx,
                cz,
                sym: c.sym.clone(),
                theta: c.theta_deg,
                pol: c.pol,
                mism: c.mism_pct,
                query: format!("{cx:.2} {cz:.2} {ang:.4} {sample_scale:.6} {mir}\n"),
            });
        }
    } else if let Some(ref m_json) = cfg.matches_json {
        let rows: Vec<MatchEntry> = serde_json::from_str(&std::fs::read_to_string(m_json)?)?;
        let end = cfg.end.unwrap_or(rows.len()).min(rows.len());
        let slice = &rows[cfg.start.min(end)..end];
        let take_n = cfg.max_frames.map_or(slice.len(), |m| m.min(slice.len()));
        let sub = &slice[..take_n];
        let costs: Vec<(f64, f64)> = sub
            .iter()
            .map(|r| (r.pos.mism_pct, r.neg.mism_pct))
            .collect();
        let pols = viterbi_polarity(&costs, cfg.pol_penalty);
        for (row, pol) in sub.iter().zip(pols) {
            let c = if pol > 0 { &row.pos } else { &row.neg };
            let (cx, cz, ang, mir) =
                match_to_render_query(&c.sym, c.theta_deg, c.y, c.x, half_map)?;
            jobs.push(SingleFrameJob {
                fr_idx: row.frame,
                cx,
                cz,
                sym: c.sym.clone(),
                theta: c.theta_deg,
                pol,
                mism: c.mism_pct,
                query: format!("{cx:.2} {cz:.2} {ang:.4} {sample_scale:.6} {mir}\n"),
            });
        }
    }

    let n = jobs.len();
    ensure!(n > 0, "no frames to render");

    let mut sampler = Command::new(&render_bin)
        .args(["batch", "NEWEST", "1", &pw.to_string(), &ph.to_string()])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .with_context(|| format!("failed to spawn {}", render_bin.display()))?;
    let mut samp_in = BufWriter::new(sampler.stdin.take().unwrap());
    let mut samp_out = BufReader::new(sampler.stdout.take().unwrap());

    let mut ff = spawn_ffmpeg(vid_w, vid_h, cfg.fps, cfg.audio.as_deref(), &cfg.out_mp4)?;
    let mut ff_in = BufWriter::new(ff.stdin.take().unwrap());

    let frame_bytes = pw * ph;
    let chunk_size = 64usize;
    let t0 = Instant::now();
    let mut rendered = 0usize;

    for chunk in jobs.chunks(chunk_size) {
        let mut raw_ids = vec![0u8; chunk.len() * frame_bytes];
        for (idx, job) in chunk.iter().enumerate() {
            samp_in.write_all(job.query.as_bytes())?;
            samp_in.flush()?;
            samp_out.read_exact(&mut raw_ids[idx * frame_bytes..(idx + 1) * frame_bytes])?;
        }

        let canvases: Vec<Vec<u8>> = chunk
            .par_iter()
            .enumerate()
            .map(|(idx, job)| {
                let ids = &raw_ids[idx * frame_bytes..(idx + 1) * frame_bytes];
                let mut canvas = vec![0u8; vid_h * vid_w * 3];

                draw_orig_panel(&mut canvas, vid_w, &frames_u8, job.fr_idx, cfg.panel_scale);

                for y in 0..ph {
                    let row_off = y * vid_w * 3;
                    let id_row = &ids[y * pw..(y + 1) * pw];
                    for x in 0..pw {
                        let id = id_row[x] as usize;
                        let mut land = !luts.is_ocean[id];
                        if job.pol < 0 {
                            land = !land;
                        }
                        let bv = if land { 255u8 } else { 0u8 };
                        let off2 = row_off + (pw + x) * 3;
                        canvas[off2] = bv;
                        canvas[off2 + 1] = bv;
                        canvas[off2 + 2] = bv;

                        let col = luts.biome[id];
                        let off3 = row_off + (2 * pw + x) * 3;
                        canvas[off3] = col[0];
                        canvas[off3 + 1] = col[1];
                        canvas[off3 + 2] = col[2];
                    }
                }

                fill_bar_bg(&mut canvas, vid_w, ph, bar_h, [20, 20, 24]);
                let pol_s = if job.pol > 0 { "+1" } else { "-1" };
                let rot_s = if job.theta.abs() > 1e-9 {
                    format!("{}+{:.0}d", job.sym, job.theta)
                } else {
                    job.sym.clone()
                };
                let label = format!(
                    "Fr {:04}/{n} | Seed 1 (1.21 WD) | ({:+5},{:+5}) | {:>8} pol={pol_s} | {:4.1}%",
                    job.fr_idx, job.cx as i64, job.cz as i64, rot_s, job.mism
                );
                draw_text_rgb(
                    &mut canvas,
                    vid_w,
                    vid_h,
                    &font,
                    &label,
                    8.0,
                    (ph + 5) as f32,
                    12.0,
                    [230, 230, 235],
                );
                canvas
            })
            .collect();

        for c in &canvases {
            ff_in.write_all(c)?;
        }

        rendered += chunk.len();
        if rendered % 1000 < chunk.len() || rendered == n {
            let dt = t0.elapsed().as_secs_f64();
            println!(
                "  Rendered {rendered:4}/{n} frames ({dt:.1} s, {:.1} fps)",
                rendered as f64 / dt.max(1e-6)
            );
        }
    }

    drop(samp_in);
    drop(ff_in);
    let s_status = sampler.wait()?;
    let f_status = ff.wait()?;
    ensure!(s_status.success(), "cubiomes_render failed: {s_status}");
    ensure!(f_status.success(), "ffmpeg failed: {f_status}");

    println!(
        "Done! Saved {} in {:.2} s",
        cfg.out_mp4.display(),
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

fn run_render_split(
    split_path: &Path,
    cfg: &RenderConfig,
    frames_u8: &Array3<u8>,
    render_bin: &Path,
    font: &FontRef<'_>,
    luts: &Luts,
) -> Result<()> {
    let rows: Vec<SplitMatchEntry> = serde_json::from_str(&std::fs::read_to_string(split_path)?)?;
    let end = cfg.end.unwrap_or(rows.len()).min(rows.len());
    let slice = &rows[cfg.start.min(end)..end];
    let take_n = cfg.max_frames.map_or(slice.len(), |m| m.min(slice.len()));
    let matches = &slice[..take_n];
    let n = matches.len();
    ensure!(n > 0, "no frames to render");

    let [split_r, split_c] = matches[0].split;
    let n_tiles = split_r * split_c;
    let th = 48 / split_r;
    let tw = 64 / split_c;

    let costs: Vec<(f64, f64)> = matches
        .iter()
        .map(|m| {
            let p: f64 = m.tiles.iter().map(|t| t.pos.mism_pct).sum::<f64>() / n_tiles as f64;
            let ng: f64 = m.tiles.iter().map(|t| t.neg.mism_pct).sum::<f64>() / n_tiles as f64;
            (p, ng)
        })
        .collect();
    let pols = viterbi_polarity(&costs, cfg.pol_penalty);

    let pw = 64 * cfg.panel_scale;
    let ph = 48 * cfg.panel_scale;
    ensure!(
        ph % split_r == 0 && pw % split_c == 0,
        "panel {pw}x{ph} not divisible by {split_r}x{split_c}"
    );
    let tile_ph = ph / split_r;
    let tile_pw = pw / split_c;
    let bar_h = 24usize;
    let vid_w = pw * 3;
    let vid_h = ph + bar_h;
    let half_map = cfg.map_size as f64 / 2.0;
    let sample_scale = 4.0 / cfg.panel_scale as f64;

    let mut sampler = Command::new(render_bin)
        .args([
            "batch",
            "NEWEST",
            "1",
            &tile_pw.to_string(),
            &tile_ph.to_string(),
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .with_context(|| format!("failed to spawn {}", render_bin.display()))?;
    let mut samp_in = BufWriter::new(sampler.stdin.take().unwrap());
    let mut samp_out = BufReader::new(sampler.stdout.take().unwrap());

    let mut ff = spawn_ffmpeg(vid_w, vid_h, cfg.fps, cfg.audio.as_deref(), &cfg.out_mp4)?;
    let mut ff_in = BufWriter::new(ff.stdin.take().unwrap());

    let tile_bytes = tile_pw * tile_ph;
    let chunk_size = 32usize;
    let t0 = Instant::now();
    let mut rendered = 0usize;

    for (chunk_idx, chunk) in matches.chunks(chunk_size).enumerate() {
        let base_i = chunk_idx * chunk_size;
        let mut raw_tiles = vec![0u8; chunk.len() * n_tiles * tile_bytes];

        for (local, m) in chunk.iter().enumerate() {
            let pol = pols[base_i + local];
            for (ti, t) in m.tiles.iter().enumerate() {
                let ch = if pol > 0 { &t.pos } else { &t.neg };
                let (ang, mir, swapped) = sym_info(&ch.sym)?;
                let (hr, wr) = if swapped { (tw, th) } else { (th, tw) };
                let cx = (ch.x as f64 + (wr as f64 - 1.0) / 2.0 - half_map) * 4.0;
                let cz = (ch.y as f64 + (hr as f64 - 1.0) / 2.0 - half_map) * 4.0;
                let q = format!("{cx:.2} {cz:.2} {ang:.1} {sample_scale:.6} {mir}\n");
                samp_in.write_all(q.as_bytes())?;
                samp_in.flush()?;
                let off = (local * n_tiles + ti) * tile_bytes;
                samp_out.read_exact(&mut raw_tiles[off..off + tile_bytes])?;
            }
        }

        let canvases: Vec<Vec<u8>> = chunk
            .par_iter()
            .enumerate()
            .map(|(local, m)| {
                let pol = pols[base_i + local];
                let mism_mean = m
                    .tiles
                    .iter()
                    .map(|t| if pol > 0 { t.pos.mism_pct } else { t.neg.mism_pct })
                    .sum::<f64>()
                    / n_tiles as f64;

                let mut canvas = vec![0u8; vid_h * vid_w * 3];
                draw_orig_panel(&mut canvas, vid_w, frames_u8, m.frame, cfg.panel_scale);

                for (ti, t) in m.tiles.iter().enumerate() {
                    let off_raw = (local * n_tiles + ti) * tile_bytes;
                    let ids = &raw_tiles[off_raw..off_raw + tile_bytes];
                    let y0 = t.r * tile_ph;
                    let x0 = t.c * tile_pw;

                    for dy in 0..tile_ph {
                        let row_off = (y0 + dy) * vid_w * 3;
                        let id_row = &ids[dy * tile_pw..(dy + 1) * tile_pw];
                        for dx in 0..tile_pw {
                            let id = id_row[dx] as usize;
                            let mut land = !luts.is_ocean[id];
                            if pol < 0 {
                                land = !land;
                            }
                            let bv = if land { 255u8 } else { 0u8 };
                            let off2 = row_off + (pw + x0 + dx) * 3;
                            canvas[off2] = bv;
                            canvas[off2 + 1] = bv;
                            canvas[off2 + 2] = bv;

                            let col = luts.biome[id];
                            let off3 = row_off + (2 * pw + x0 + dx) * 3;
                            canvas[off3] = col[0];
                            canvas[off3 + 1] = col[1];
                            canvas[off3 + 2] = col[2];
                        }
                    }
                }

                if cfg.grid {
                    for r in 1..split_r {
                        let y_line = r * tile_ph;
                        let row_off = y_line * vid_w * 3;
                        for x in pw..(3 * pw) {
                            let off = row_off + x * 3;
                            canvas[off] = 160;
                            canvas[off + 1] = 160;
                            canvas[off + 2] = 160;
                        }
                    }
                    for c in 1..split_c {
                        let x_line = c * tile_pw;
                        for y in 0..ph {
                            let row_off = y * vid_w * 3;
                            for panel_x in [pw + x_line, 2 * pw + x_line] {
                                let off = row_off + panel_x * 3;
                                canvas[off] = 160;
                                canvas[off + 1] = 160;
                                canvas[off + 2] = 160;
                            }
                        }
                    }
                }

                fill_bar_bg(&mut canvas, vid_w, ph, bar_h, [20, 20, 24]);
                let pol_s = if pol > 0 { "+1" } else { "-1" };
                let label = format!(
                    "mosaic {split_r}x{split_c} | frame {:04} | mismatch {:4.1}% | pol={pol_s} | Seed 1 (1.21 WD)",
                    m.frame, mism_mean
                );
                draw_text_rgb(
                    &mut canvas,
                    vid_w,
                    vid_h,
                    font,
                    &label,
                    8.0,
                    (ph + 5) as f32,
                    12.0,
                    [230, 230, 235],
                );
                canvas
            })
            .collect();

        for c in &canvases {
            ff_in.write_all(c)?;
        }

        rendered += chunk.len();
        if rendered % 1000 < chunk.len() || rendered == n {
            let dt = t0.elapsed().as_secs_f64();
            println!(
                "  Rendered {rendered:4}/{n} mosaic frames ({dt:.1} s, {:.1} fps)",
                rendered as f64 / dt.max(1e-6)
            );
        }
    }

    drop(samp_in);
    drop(ff_in);
    let s_status = sampler.wait()?;
    let f_status = ff.wait()?;
    ensure!(s_status.success(), "cubiomes_render failed: {s_status}");
    ensure!(f_status.success(), "ffmpeg failed: {f_status}");

    println!(
        "Done! Saved {} in {:.2} s",
        cfg.out_mp4.display(),
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}
