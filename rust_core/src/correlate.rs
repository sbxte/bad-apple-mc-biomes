use crate::fft2::{Fft2dPlan, next_fast_len};
use crate::popcount::rescore_exact_dot;
use ndarray::{Array2, Array3};
use rayon::prelude::*;
use std::time::Instant;

#[derive(Debug, Clone)]
pub struct SearchResult {
    pub mism_pos: Vec<f64>,
    pub y_pos: Vec<usize>,
    pub x_pos: Vec<usize>,
    pub mism_neg: Option<Vec<f64>>,
    pub y_neg: Option<Vec<usize>>,
    pub x_neg: Option<Vec<usize>>,
    pub elapsed_sec: f64,
}

pub fn corr_naive(s: &Array2<f32>, t: &Array2<f32>) -> Array2<f64> {
    let (big_h, big_w) = s.dim();
    let (h, w) = t.dim();
    let hv = big_h - h + 1;
    let wv = big_w - w + 1;

    let mut out = Array2::<f64>::zeros((hv, wv));

    for y in 0..hv {
        for x in 0..wv {
            let mut acc = 0.0f64;

            for r in 0..h {
                for c in 0..w {
                    acc += s[[y + r, x + c]] as f64 * t[[r, c]] as f64;
                }
            }

            out[[y, x]] = acc;
        }
    }

    out
}

pub fn tile_bounds(
    big_h: usize,
    big_w: usize,
    h: usize,
    w: usize,
    tile: usize,
) -> Vec<(usize, usize, usize, usize)> {
    let hv = big_h - h + 1;
    let wv = big_w - w + 1;
    let mut tiles = Vec::new();

    let mut y0 = 0;
    while y0 < hv {
        let vh = tile.min(hv - y0);

        let mut x0 = 0;
        while x0 < wv {
            let vw = tile.min(wv - x0);
            tiles.push((y0, x0, vh, vw));
            x0 += tile;
        }

        y0 += tile;
    }

    tiles
}

pub fn corr_fft_full(s: &Array2<f32>, t: &Array2<f32>, tile: usize) -> Array2<f32> {
    let (big_h, big_w) = s.dim();
    let (h, w) = t.dim();
    let hv = big_h - h + 1;
    let wv = big_w - w + 1;

    let t_eff = tile.min(hv).min(wv);
    let plan = Fft2dPlan::new(next_fast_len(t_eff + h - 1), next_fast_len(t_eff + w - 1));

    let s_slice = s.as_slice().expect("S must be contiguous");
    let t_slice = t.as_slice().expect("T must be contiguous");
    let tf_conj = plan.rfft2_template_conj(t_slice, h, w);

    let mut out = Array2::<f32>::zeros((hv, wv));

    for (y0, x0, vh, vw) in tile_bounds(big_h, big_w, h, w, t_eff) {
        let sf = plan.rfft2_padded(&s_slice[y0 * big_w + x0..], vh + h - 1, vw + w - 1, big_w);
        let c_tile = plan.corr_tile(&sf, &tf_conj, vh, vw);

        for r in 0..vh {
            for c in 0..vw {
                out[[y0 + r, x0 + c]] = c_tile[r * vw + c];
            }
        }
    }

    out
}

#[inline]
fn scan_tile_extrema(
    c_tile: &[f32],
    y0: usize,
    x0: usize,
    vw: usize,
    flip: bool,
    best_p: &mut (f32, usize, usize),
    best_n: &mut (f32, usize, usize),
) {
    for (idx, &val) in c_tile.iter().enumerate() {
        if val > best_p.0 {
            *best_p = (val, y0 + idx / vw, x0 + idx % vw);
        }

        if flip && -val > best_n.0 {
            *best_n = (-val, y0 + idx / vw, x0 + idx % vw);
        }
    }
}

pub fn exact_search(
    s: &Array2<f32>,
    ts: &Array3<f32>,
    tile: usize,
    flip: bool,
    w_sums: Option<&[f64]>,
) -> SearchResult {
    let t_start = Instant::now();
    let (big_h, big_w) = s.dim();
    let (m, h, w) = ts.dim();
    let hv = big_h - h + 1;
    let wv = big_w - w + 1;

    let t_eff = tile.min(hv).min(wv);
    let plan = Fft2dPlan::new(next_fast_len(t_eff + h - 1), next_fast_len(t_eff + w - 1));

    let s_slice = s.as_slice().expect("S must be contiguous");
    let ts_slice = ts.as_slice().expect("Ts must be contiguous");
    let tiles = tile_bounds(big_h, big_w, h, w, t_eff);

    let sfs: Vec<_> = tiles
        .par_iter()
        .map(|&(y0, x0, vh, vw)| {
            plan.rfft2_padded(&s_slice[y0 * big_w + x0..], vh + h - 1, vw + w - 1, big_w)
        })
        .collect();

    let tfs: Vec<_> = (0..m)
        .into_par_iter()
        .map(|i| plan.rfft2_template_conj(&ts_slice[i * h * w..(i + 1) * h * w], h, w))
        .collect();

    let per_frame: Vec<_> = (0..m)
        .into_par_iter()
        .map(|i| {
            let mut best_p = (f32::NEG_INFINITY, 0usize, 0usize);
            let mut best_n = (f32::NEG_INFINITY, 0usize, 0usize);

            for (ti, &(y0, x0, vh, vw)) in tiles.iter().enumerate() {
                let c_tile = plan.corr_tile(&sfs[ti], &tfs[i], vh, vw);
                scan_tile_extrema(&c_tile, y0, x0, vw, flip, &mut best_p, &mut best_n);
            }

            let ws = w_sums.map_or((h * w) as f64, |ws| ws[i]);
            let t_i = &ts_slice[i * h * w..(i + 1) * h * w];
            let cp = rescore_exact_dot(s_slice, big_w, t_i, h, w, &[(best_p.1, best_p.2)])[0];
            let mp = (ws - cp) / 2.0;

            let mn = if flip {
                let cn = rescore_exact_dot(s_slice, big_w, t_i, h, w, &[(best_n.1, best_n.2)])[0];
                (ws + cn) / 2.0
            } else {
                0.0
            };

            (mp, best_p.1, best_p.2, mn, best_n.1, best_n.2)
        })
        .collect();

    let mut mism_pos = Vec::with_capacity(m);
    let mut y_pos = Vec::with_capacity(m);
    let mut x_pos = Vec::with_capacity(m);
    let mut mism_neg = flip.then(|| Vec::with_capacity(m));
    let mut y_neg = flip.then(|| Vec::with_capacity(m));
    let mut x_neg = flip.then(|| Vec::with_capacity(m));

    for (mp, yp, xp, mn, yn, xn) in per_frame {
        mism_pos.push(mp);
        y_pos.push(yp);
        x_pos.push(xp);

        if flip {
            mism_neg.as_mut().unwrap().push(mn);
            y_neg.as_mut().unwrap().push(yn);
            x_neg.as_mut().unwrap().push(xn);
        }
    }

    SearchResult {
        mism_pos,
        y_pos,
        x_pos,
        mism_neg,
        y_neg,
        x_neg,
        elapsed_sec: t_start.elapsed().as_secs_f64(),
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Cand {
    pub pol: i32,
    pub y: usize,
    pub x: usize,
    pub mism: f64,
}

/// Same tiled FFT correlation as `exact_search`, but returns one best positive-polarity
/// peak and one best negative-polarity peak per tile for every frame, each rescored with
/// an exact dot product.
pub fn exact_search_cands(
    s: &Array2<f32>,
    ts: &Array3<f32>,
    tile: usize,
    w_sums: Option<&[f64]>,
) -> Vec<Vec<Cand>> {
    let (big_h, big_w) = s.dim();
    let (m, h, w) = ts.dim();
    let hv = big_h - h + 1;
    let wv = big_w - w + 1;

    let t_eff = tile.min(hv).min(wv);
    let plan = Fft2dPlan::new(next_fast_len(t_eff + h - 1), next_fast_len(t_eff + w - 1));

    let s_slice = s.as_slice().expect("S must be contiguous");
    let ts_slice = ts.as_slice().expect("Ts must be contiguous");
    let tiles = tile_bounds(big_h, big_w, h, w, t_eff);

    let sfs: Vec<_> = tiles
        .par_iter()
        .map(|&(y0, x0, vh, vw)| {
            plan.rfft2_padded(&s_slice[y0 * big_w + x0..], vh + h - 1, vw + w - 1, big_w)
        })
        .collect();

    let tfs: Vec<_> = (0..m)
        .into_par_iter()
        .map(|i| plan.rfft2_template_conj(&ts_slice[i * h * w..(i + 1) * h * w], h, w))
        .collect();

    (0..m)
        .into_par_iter()
        .map(|i| {
            let mut pos_coords = Vec::with_capacity(tiles.len());
            let mut neg_coords = Vec::with_capacity(tiles.len());

            for (ti, &(y0, x0, vh, vw)) in tiles.iter().enumerate() {
                let c_tile = plan.corr_tile(&sfs[ti], &tfs[i], vh, vw);
                let mut tile_p = (f32::NEG_INFINITY, 0usize, 0usize);
                let mut tile_n = (f32::NEG_INFINITY, 0usize, 0usize);
                scan_tile_extrema(&c_tile, y0, x0, vw, true, &mut tile_p, &mut tile_n);
                pos_coords.push((tile_p.1, tile_p.2));
                neg_coords.push((tile_n.1, tile_n.2));
            }

            let ws = w_sums.map_or((h * w) as f64, |ws| ws[i]);
            let t_i = &ts_slice[i * h * w..(i + 1) * h * w];
            let pos_dots = rescore_exact_dot(s_slice, big_w, t_i, h, w, &pos_coords);
            let neg_dots = rescore_exact_dot(s_slice, big_w, t_i, h, w, &neg_coords);

            let mut out = Vec::with_capacity(tiles.len() * 2);
            for (&(y, x), cp) in pos_coords.iter().zip(pos_dots) {
                out.push(Cand {
                    pol: 1,
                    y,
                    x,
                    mism: (ws - cp) / 2.0,
                });
            }
            for (&(y, x), cn) in neg_coords.iter().zip(neg_dots) {
                out.push(Cand {
                    pol: -1,
                    y,
                    x,
                    mism: (ws + cn) / 2.0,
                });
            }
            out
        })
        .collect()
}
