use crate::util::ensure_parent_dir;
use anyhow::{Context, Result, ensure};
use ndarray::Array3;
use ndarray_npy::write_npy;
use std::path::PathBuf;
use std::process::{Command, Stdio};

const W: usize = 64;
const H: usize = 48;

/// Downscale every video frame to 64 x 48 with area averaging (ffmpeg's `area`
/// filter) and store the grayscale frames as a uint8 `(n, 48, 64)` .npy.
#[derive(clap::Args)]
pub struct Args {
    #[arg(long)]
    video: PathBuf,
    #[arg(long, default_value = crate::util::FRAMES)]
    out: PathBuf,
}

pub fn run(a: Args) -> Result<()> {
    let output = Command::new("ffmpeg")
        .args(["-loglevel", "error", "-i"])
        .arg(&a.video)
        .args(["-vf", &format!("scale={W}:{H}:flags=area,format=gray")])
        .args(["-f", "rawvideo", "-pix_fmt", "gray", "-"])
        .stderr(Stdio::inherit())
        .output()
        .context("failed to run ffmpeg")?;
    ensure!(output.status.success(), "ffmpeg failed: {}", output.status);

    let raw = output.stdout;
    ensure!(
        raw.len().is_multiple_of(W * H),
        "ffmpeg output is not a whole number of frames"
    );
    let frames = Array3::from_shape_vec((raw.len() / (W * H), H, W), raw)?;
    ensure_parent_dir(&a.out)?;
    write_npy(&a.out, &frames)?;
    println!("wrote {} with shape {:?}", a.out.display(), frames.dim());
    Ok(())
}
