use anyhow::{Context, Result};
use ndarray::{Array2, Array3, s};
use ndarray_npy::ReadNpyExt;
use serde::Deserialize;
use std::fs::File;
use std::path::Path;

const OCEANIC_IDS: [u8; 10] = [0, 10, 24, 44, 45, 46, 47, 48, 49, 50];
const DEEP_OCEAN_IDS: [u8; 5] = [24, 47, 48, 49, 50];
const RIVER_IDS: [u8; 2] = [7, 11];

#[derive(Debug, Deserialize)]
pub struct EvalMeta {
    pub eval_indices: Vec<usize>,
    pub clip_start: usize,
    pub clip_frames: usize,
}

pub fn load_eval_meta(path: &Path) -> Result<EvalMeta> {
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("reading eval metadata {}", path.display()))?;

    Ok(serde_json::from_str(&text)?)
}

pub fn load_biome_ids(path: &Path) -> Result<Array2<u8>> {
    let f = File::open(path).with_context(|| format!("opening map {}", path.display()))?;

    Array2::<u8>::read_npy(f).with_context(|| format!("parsing npy {}", path.display()))
}

#[inline]
fn build_lut(mode: &str) -> Result<[f32; 256]> {
    let mut lut = [1.0f32; 256];

    match mode {
        "ocean" => {
            for &id in &OCEANIC_IDS {
                lut[id as usize] = -1.0;
            }
        }
        "water" => {
            for &id in &OCEANIC_IDS {
                lut[id as usize] = -1.0;
            }
            for &id in &RIVER_IDS {
                lut[id as usize] = -1.0;
            }
        }
        "deepocean" => {
            for &id in &DEEP_OCEAN_IDS {
                lut[id as usize] = -1.0;
            }
        }
        other => anyhow::bail!("unsupported binarization mode: {other}"),
    }

    Ok(lut)
}

pub fn binarize_ids(ids: &Array2<u8>, mode: &str) -> Result<Array2<f32>> {
    let lut = build_lut(mode)?;

    Ok(ids.mapv(|id| lut[id as usize]))
}

pub fn load_frames_pm1(path: &Path, thr: u8) -> Result<Array3<f32>> {
    let f = File::open(path).with_context(|| format!("opening frames {}", path.display()))?;
    let gray =
        Array3::<u8>::read_npy(f).with_context(|| format!("parsing npy {}", path.display()))?;

    Ok(gray.mapv(|v| if v >= thr { 1.0f32 } else { -1.0f32 }))
}

pub fn select_frames(frames: &Array3<f32>, indices: &[usize]) -> Array3<f32> {
    let (_, h, w) = frames.dim();
    let mut out = Array3::<f32>::zeros((indices.len(), h, w));

    for (i, &idx) in indices.iter().enumerate() {
        out.slice_mut(s![i, .., ..])
            .assign(&frames.slice(s![idx, .., ..]));
    }

    out
}

pub fn crop_center_2d<T: Copy>(arr: &Array2<T>, n: usize) -> Array2<T> {
    let (h, w) = arr.dim();
    assert!(h >= n && w >= n);

    let y0 = (h - n) / 2;
    let x0 = (w - n) / 2;

    arr.slice(s![y0..y0 + n, x0..x0 + n]).to_owned()
}
