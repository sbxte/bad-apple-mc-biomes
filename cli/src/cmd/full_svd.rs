use crate::util::{FRAMES, init_threads};
use anyhow::Result;
use badapple_core::{io, svd};
use std::path::PathBuf;
use std::time::Instant;

#[derive(clap::Args)]
pub struct Args {
    #[arg(long, default_value = FRAMES)]
    frames: PathBuf,
    #[arg(long, default_value_t = 40)]
    k: usize,
    #[arg(long, default_value_t = 12)]
    threads: usize,
}

pub fn run(a: Args) -> Result<()> {
    let par = init_threads(a.threads);
    let ts = io::load_frames_pm1(&a.frames, 128)?;
    let (m, h, w) = ts.dim();
    let d = h * w;
    let sl = ts.as_slice().expect("contiguous");
    let mat = faer::Mat::<f32>::from_fn(d, m, |r, c| sl[c * d + r]);
    println!("A is {d} x {m}, threads={}", a.threads);

    let t0 = Instant::now();
    let (_u, sv_r) = svd::randomized_svd(&mat, a.k, a.k.max(24), 5, 42, par);
    let t_rand = t0.elapsed().as_secs_f64();

    let t1 = Instant::now();
    let full = mat.thin_svd().expect("faer thin_svd failed");
    let t_full = t1.elapsed().as_secs_f64();
    let s_full = full.S().column_vector();
    let max_rel = (0..sv_r.len())
        .map(|i| ((sv_r[i] - s_full[i]).abs() / s_full[i]) as f64)
        .fold(0.0f64, f64::max);
    println!(
        "randomized k={}: {t_rand:.3} s | faer full thin_svd: {t_full:.3} s | speedup {:.1}x | max rel sigma err {max_rel:.3e}",
        a.k,
        t_full / t_rand
    );
    Ok(())
}
