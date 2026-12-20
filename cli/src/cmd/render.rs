use crate::util::{FRAMES, SEED, ensure_parent_dir, frame_window, init_threads};
use anyhow::{Context, Result, ensure};
use badapple_core::format::{FrameMatch, PathEntry, SplitFrameMatch, read_json};
use badapple_core::render::Compositor;
use badapple_core::smooth::viterbi_polarity;
use badapple_core::world::{BLOCKS_PER_CELL, SampleQuery, World, match_to_render_query, sym_info};
use ndarray::{Array3, s};
use ndarray_npy::read_npy;
use rayon::prelude::*;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::Instant;

/// Exactly one of `--path`, `--matches` or `--split-matches` selects what to render.
#[derive(clap::Args)]
pub struct Args {
    /// Smoothed path (output of `smooth`): render each frame's chosen candidate.
    #[arg(long)]
    path: Option<PathBuf>,
    /// Per-frame matches: choose each frame's polarity with a polarity-only Viterbi.
    #[arg(long)]
    matches: Option<PathBuf>,
    /// Split matches (`match-video --split R C`): render each frame as a mosaic of tiles.
    #[arg(long)]
    split_matches: Option<PathBuf>,
    #[arg(long, default_value = FRAMES)]
    frames: PathBuf,
    #[arg(long)]
    out: PathBuf,
    /// Audio track to mux in (copied, cut to the video length).
    #[arg(long)]
    audio: Option<PathBuf>,
    /// Draw tile boundaries in mosaic mode.
    #[arg(long, default_value_t = false)]
    grid: bool,
    /// Width in cells of the map the matches were found on.
    #[arg(long, default_value_t = 2048)]
    map_size: usize,
    /// Video pixels per frame pixel.
    #[arg(long, default_value_t = 3)]
    panel_scale: usize,
    /// Polarity-flip penalty (pp) for `--matches` and `--split-matches`.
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
    #[arg(long, default_value_t = 12)]
    threads: usize,
}

/// Round `x` to `decimals` places. The paper's videos were rendered from queries
/// printed at these precisions, so applying the same rounding keeps re-renders identical.
fn rounded(x: f64, decimals: usize) -> f64 {
    format!("{x:.decimals$}").parse().unwrap()
}

fn query(
    cx: f64,
    cz: f64,
    angle_deg: f64,
    angle_decimals: usize,
    scale: f64,
    mirror: bool,
) -> SampleQuery {
    SampleQuery {
        cx: rounded(cx, 2),
        cz: rounded(cz, 2),
        angle_deg: rounded(angle_deg, angle_decimals),
        scale: rounded(scale, 6),
        mirror,
    }
}

fn spawn_ffmpeg(
    vid_w: usize,
    vid_h: usize,
    fps: usize,
    audio: Option<&Path>,
    out_mp4: &Path,
) -> Result<Child> {
    ensure_parent_dir(out_mp4)?;
    let mut cmd = Command::new("ffmpeg");
    cmd.args([
        "-y",
        "-loglevel",
        "warning",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
    ])
    .args([
        "-s",
        &format!("{vid_w}x{vid_h}"),
        "-r",
        &fps.to_string(),
        "-i",
        "-",
    ]);
    if let Some(a) = audio {
        cmd.arg("-i").arg(a);
        cmd.args([
            "-map",
            "0:v:0",
            "-map",
            "1:a:0?",
            "-c:a",
            "copy",
            "-shortest",
        ]);
    }
    cmd.args([
        "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p",
    ])
    .arg(out_mp4)
    .stdin(Stdio::piped());
    cmd.spawn().context("failed to spawn ffmpeg")
}

/// Pipe `n` canvases, built `chunk` at a time in parallel by `make(i)`, through ffmpeg.
fn encode<F>(a: &Args, comp: &Compositor, n: usize, chunk: usize, what: &str, make: F) -> Result<()>
where
    F: Fn(usize) -> Result<Vec<u8>> + Sync,
{
    ensure!(n > 0, "no frames to render");
    let mut ff = spawn_ffmpeg(comp.vid_w, comp.vid_h, a.fps, a.audio.as_deref(), &a.out)?;
    let mut ff_in = BufWriter::new(ff.stdin.take().unwrap());
    let t0 = Instant::now();

    for lo in (0..n).step_by(chunk) {
        let hi = (lo + chunk).min(n);
        let canvases: Vec<Vec<u8>> = (lo..hi).into_par_iter().map(&make).collect::<Result<_>>()?;
        for c in &canvases {
            ff_in.write_all(c)?;
        }
        if hi % 1000 < hi - lo || hi == n {
            let dt = t0.elapsed().as_secs_f64();
            println!(
                "  Rendered {hi:4}/{n} {what}frames ({dt:.1} s, {:.1} fps)",
                hi as f64 / dt.max(1e-6)
            );
        }
    }

    drop(ff_in);
    let status = ff.wait()?;
    ensure!(status.success(), "ffmpeg failed: {status}");
    println!(
        "Done! Saved {} in {:.2} s",
        a.out.display(),
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

struct Job {
    frame: usize,
    query: SampleQuery,
    sym: String,
    theta: f64,
    pol: i32,
    mism: f64,
}

pub fn run(a: Args) -> Result<()> {
    init_threads(a.threads);
    let modes = [
        a.path.is_some(),
        a.matches.is_some(),
        a.split_matches.is_some(),
    ];
    ensure!(
        modes.iter().filter(|&&m| m).count() == 1,
        "specify exactly one of --path, --matches, or --split-matches"
    );

    let frames_u8: Array3<u8> =
        read_npy(&a.frames).with_context(|| format!("failed to read {}", a.frames.display()))?;
    let comp = Compositor::new(a.panel_scale)?;
    let world = World::new(SEED);

    if let Some(p) = &a.split_matches {
        return render_split(&a, p, &frames_u8, &comp, &world);
    }

    let half_map = a.map_size as f64 / 2.0;
    let sample_scale = BLOCKS_PER_CELL / a.panel_scale as f64;
    let job = |frame: usize,
               c_sym: &str,
               theta: f64,
               y: usize,
               x: usize,
               pol: i32,
               mism: f64|
     -> Result<Job> {
        let (cx, cz, ang, mir) = match_to_render_query(c_sym, theta, y, x, half_map)?;
        Ok(Job {
            frame,
            query: query(cx, cz, ang, 4, sample_scale, mir),
            sym: c_sym.to_string(),
            theta,
            pol,
            mism,
        })
    };

    let jobs: Vec<Job> = if let Some(p) = &a.path {
        let rows: Vec<PathEntry> = read_json(p)?;
        frame_window(&rows, a.start, a.end, a.max_frames)
            .iter()
            .map(|r| {
                let c = &r.choice;
                job(r.frame, &c.sym, c.theta_deg, c.y, c.x, c.pol, c.mism_pct)
            })
            .collect::<Result<_>>()?
    } else {
        let rows: Vec<FrameMatch> = read_json(a.matches.as_ref().unwrap())?;
        let sub = frame_window(&rows, a.start, a.end, a.max_frames);
        let costs: Vec<(f64, f64)> = sub
            .iter()
            .map(|r| (r.pos.mism_pct, r.neg.mism_pct))
            .collect();
        let pp = viterbi_polarity(&costs, a.pol_penalty);
        print_polarity(a.pol_penalty, &pp);
        sub.iter()
            .zip(pp.pols)
            .map(|(r, pol)| {
                let c = if pol > 0 { &r.pos } else { &r.neg };
                job(r.frame, &c.sym, c.theta_deg, c.y, c.x, pol, c.mism_pct)
            })
            .collect::<Result<_>>()?
    };

    let n = jobs.len();
    encode(&a, &comp, n, 64, "", |i| {
        let j = &jobs[i];
        let mut ids = vec![0u8; comp.pw * comp.ph];
        world.sample_rotated(&j.query, comp.pw, comp.ph, &mut ids);

        let mut canvas = comp.blank();
        comp.draw_frame(&mut canvas, frames_u8.slice(s![j.frame, .., ..]));
        comp.draw_ids(&mut canvas, &ids, 0, 0, comp.pw, comp.ph, j.pol);
        let pol_s = if j.pol > 0 { "+1" } else { "-1" };
        let rot_s = if j.theta.abs() > 1e-9 {
            format!("{}+{:.0}d", j.sym, j.theta)
        } else {
            j.sym.clone()
        };
        let label = format!(
            "Fr {:04}/{n} | Seed 1 (1.21 WD) | ({:+5},{:+5}) | {rot_s:>8} pol={pol_s} | {:4.1}%",
            j.frame, j.query.cx as i64, j.query.cz as i64, j.mism
        );
        comp.draw_status(&mut canvas, &label);
        Ok(canvas)
    })
}

fn print_polarity(penalty: f64, pp: &badapple_core::smooth::PolarityPath) {
    println!(
        "Polarity Viterbi (lambda={penalty:.1} pp): flips {} -> {} | median {:.2}% -> {:.2}%",
        pp.raw_flips, pp.flips, pp.raw_median_pct, pp.median_pct
    );
}

fn render_split(
    a: &Args,
    split_path: &Path,
    frames_u8: &Array3<u8>,
    comp: &Compositor,
    world: &World,
) -> Result<()> {
    let rows: Vec<SplitFrameMatch> = read_json(split_path)?;
    let matches = frame_window(&rows, a.start, a.end, a.max_frames);
    ensure!(!matches.is_empty(), "no frames to render");

    let [split_r, split_c] = matches[0].split;
    let n_tiles = split_r * split_c;
    let (th, tw) = (48 / split_r, 64 / split_c);
    ensure!(
        comp.ph.is_multiple_of(split_r) && comp.pw.is_multiple_of(split_c),
        "panel {}x{} not divisible by {split_r}x{split_c}",
        comp.pw,
        comp.ph
    );
    let (tile_ph, tile_pw) = (comp.ph / split_r, comp.pw / split_c);
    let half_map = a.map_size as f64 / 2.0;
    let sample_scale = BLOCKS_PER_CELL / a.panel_scale as f64;

    let mean_mism = |m: &SplitFrameMatch, pol: i32| -> f64 {
        let sum: f64 = m
            .tiles
            .iter()
            .map(|t| {
                if pol > 0 {
                    t.pos.mism_pct
                } else {
                    t.neg.mism_pct
                }
            })
            .sum();
        sum / n_tiles as f64
    };
    let costs: Vec<(f64, f64)> = matches
        .iter()
        .map(|m| (mean_mism(m, 1), mean_mism(m, -1)))
        .collect();
    let pp = viterbi_polarity(&costs, a.pol_penalty);
    print_polarity(a.pol_penalty, &pp);
    let pols = pp.pols;

    encode(a, comp, matches.len(), 32, "mosaic ", |i| {
        let (m, pol) = (&matches[i], pols[i]);
        let mut canvas = comp.blank();
        comp.draw_frame(&mut canvas, frames_u8.slice(s![m.frame, .., ..]));

        let mut ids = vec![0u8; tile_pw * tile_ph];
        for t in &m.tiles {
            let ch = if pol > 0 { &t.pos } else { &t.neg };
            let (ang, mir, swapped) = sym_info(&ch.sym)?;
            let (hr, wr) = if swapped { (tw, th) } else { (th, tw) };
            let cx = (ch.x as f64 + (wr as f64 - 1.0) / 2.0 - half_map) * BLOCKS_PER_CELL;
            let cz = (ch.y as f64 + (hr as f64 - 1.0) / 2.0 - half_map) * BLOCKS_PER_CELL;
            world.sample_rotated(
                &query(cx, cz, ang, 1, sample_scale, mir),
                tile_pw,
                tile_ph,
                &mut ids,
            );
            comp.draw_ids(
                &mut canvas,
                &ids,
                t.c * tile_pw,
                t.r * tile_ph,
                tile_pw,
                tile_ph,
                pol,
            );
        }
        if a.grid {
            comp.draw_grid(&mut canvas, split_r, split_c);
        }

        let pol_s = if pol > 0 { "+1" } else { "-1" };
        let label = format!(
            "mosaic {split_r}x{split_c} | frame {:04} | mismatch {:4.1}% | pol={pol_s} | Seed 1 (1.21 WD)",
            m.frame,
            mean_mism(m, pol)
        );
        comp.draw_status(&mut canvas, &label);
        Ok(canvas)
    })
}
