use crate::correlate::{SearchResult, tile_bounds};
use crate::fft2::{Fft2dPlan, next_fast_len};
use crate::popcount::rescore_exact_dot;
use faer::linalg::matmul::matmul;
use faer::{Accum, Mat, Par};
use ndarray::{Array2, Array3};
use rand::SeedableRng;
use rand::rngs::StdRng;
use rand_distr::{Distribution, StandardNormal};
use rayon::prelude::*;
use std::time::Instant;

pub struct SvdBasis {
    pub k: usize,
    pub h: usize,
    pub w: usize,
    pub basis: Array3<f32>,
    pub singular_values: Vec<f32>,
    pub coef: Mat<f32>,
    pub elapsed_svd_sec: f64,
}

impl SvdBasis {
    /// The same basis with only the coefficient rows (frames) listed in `idx`, in that order.
    pub fn select_frames(&self, idx: &[usize]) -> SvdBasis {
        SvdBasis {
            k: self.k,
            h: self.h,
            w: self.w,
            basis: self.basis.clone(),
            singular_values: self.singular_values.clone(),
            coef: Mat::<f32>::from_fn(idx.len(), self.k, |i, j| self.coef[(idx[i], j)]),
            elapsed_svd_sec: self.elapsed_svd_sec,
        }
    }
}

#[derive(Debug, Clone)]
pub struct SvdTimings {
    pub maps_sec: f64,
    pub combine_sec: f64,
    pub nms_sec: f64,
    pub rescore_sec: f64,
}

pub fn randomized_svd(
    a: &Mat<f32>,
    k: usize,
    p_oversample: usize,
    n_iter: usize,
    seed: u64,
    par: Par,
) -> (Mat<f32>, Vec<f32>) {
    let d = a.nrows();
    let m = a.ncols();
    let k_eff = k.min(d).min(m);
    let l = (k_eff + p_oversample).min(d).min(m);

    let mut rng = StdRng::seed_from_u64(seed);
    let omega = Mat::<f32>::from_fn(m, l, |_, _| StandardNormal.sample(&mut rng));

    let mut y = Mat::<f32>::zeros(d, l);
    matmul(
        y.as_mut(),
        Accum::Replace,
        a.as_ref(),
        omega.as_ref(),
        1.0,
        par,
    );

    let mut z = Mat::<f32>::zeros(m, l);
    for _ in 0..n_iter {
        let q = y.qr().compute_thin_Q();
        matmul(
            z.as_mut(),
            Accum::Replace,
            a.transpose(),
            q.as_ref(),
            1.0,
            par,
        );

        let qz = z.qr().compute_thin_Q();
        matmul(
            y.as_mut(),
            Accum::Replace,
            a.as_ref(),
            qz.as_ref(),
            1.0,
            par,
        );
    }

    let q = y.qr().compute_thin_Q();
    let mut b = Mat::<f32>::zeros(l, m);
    matmul(
        b.as_mut(),
        Accum::Replace,
        q.transpose(),
        a.as_ref(),
        1.0,
        par,
    );

    let svd_b = b.thin_svd().expect("faer thin_svd failed");
    let s_col = svd_b.S().column_vector();
    let sv: Vec<f32> = (0..k_eff).map(|i| s_col[i]).collect();

    let mut u_k = Mat::<f32>::zeros(d, k_eff);
    matmul(
        u_k.as_mut(),
        Accum::Replace,
        q.as_ref(),
        svd_b.U().subcols(0, k_eff),
        1.0,
        par,
    );

    (u_k, sv)
}

pub fn build_svd_basis(ts: &Array3<f32>, k: usize, seed: u64, par: Par) -> SvdBasis {
    let t0 = Instant::now();
    let (m, h, w) = ts.dim();
    let d = h * w;

    let ts_slice = ts.as_slice().expect("Ts contiguous");
    let a = Mat::<f32>::from_fn(d, m, |r, c| ts_slice[c * d + r]);

    let (u_k, sv) = randomized_svd(&a, k, k.max(24), 5, seed, par);
    let k_eff = sv.len();

    let mut coef = Mat::<f32>::zeros(m, k_eff);
    matmul(
        coef.as_mut(),
        Accum::Replace,
        a.transpose(),
        u_k.as_ref(),
        1.0,
        par,
    );

    let mut basis_vec = vec![0.0f32; k_eff * d];
    for j in 0..k_eff {
        for r in 0..d {
            basis_vec[j * d + r] = u_k[(r, j)];
        }
    }

    SvdBasis {
        k: k_eff,
        h,
        w,
        basis: Array3::from_shape_vec((k_eff, h, w), basis_vec).unwrap(),
        singular_values: sv,
        coef,
        elapsed_svd_sec: t0.elapsed().as_secs_f64(),
    }
}

#[inline]
fn block_topk_one<const NEGATE: bool>(
    am: &[f32],
    vh: usize,
    vw: usize,
    y0: usize,
    x0: usize,
    k_top: usize,
    block: usize,
) -> Vec<(f32, usize, usize)> {
    let gy = vh.div_ceil(block);
    let gx = vw.div_ceil(block);
    let k_out = k_top.min(gy * gx);
    let mut cands = Vec::with_capacity(gy * gx);

    for by in 0..gy {
        let r0 = by * block;
        let r1 = (r0 + block).min(vh);

        for bx in 0..gx {
            let c0 = bx * block;
            let c1 = (c0 + block).min(vw);

            let mut best = f32::NEG_INFINITY;
            let (mut br, mut bc) = (r0, c0);

            for r in r0..r1 {
                let row = &am[r * vw + c0..r * vw + c1];
                for (dc, &raw) in row.iter().enumerate() {
                    // const generic NEGATE monomorphizes away the sign branch in the inner loop
                    let v = if NEGATE { -raw } else { raw };
                    if v > best {
                        (best, br, bc) = (v, r, c0 + dc);
                    }
                }
            }

            cands.push((best, y0 + br, x0 + bc));
        }
    }

    if k_out < cands.len() {
        cands.select_nth_unstable_by(k_out, |a, b| b.0.total_cmp(&a.0));
        cands.truncate(k_out);
    }

    cands
}

fn rescore_pool(
    pool: &[Vec<(f32, usize, usize)>],
    s_slice: &[f32],
    big_w: usize,
    ts_slice: &[f32],
    (h, w): (usize, usize),
    k_top: usize,
    invert: bool,
) -> Vec<(f64, usize, usize)> {
    let hw = (h * w) as f64;

    pool.par_iter()
        .enumerate()
        .map(|(i, raw)| {
            let mut cands = raw.clone();
            if k_top < cands.len() {
                cands.select_nth_unstable_by(k_top, |a, b| b.0.total_cmp(&a.0));
                cands.truncate(k_top);
            }

            let coords: Vec<(usize, usize)> = cands.iter().map(|&(_, y, x)| (y, x)).collect();
            let t_i = &ts_slice[i * h * w..(i + 1) * h * w];
            let dots = rescore_exact_dot(s_slice, big_w, t_i, h, w, &coords);

            let (best_idx, &best_c) = if invert {
                dots.iter()
                    .enumerate()
                    .min_by(|a, b| a.1.total_cmp(b.1))
                    .unwrap()
            } else {
                dots.iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .unwrap()
            };

            let mism = if invert {
                (hw + best_c) / 2.0
            } else {
                (hw - best_c) / 2.0
            };

            (mism, coords[best_idx].0, coords[best_idx].1)
        })
        .collect()
}

/// Search settings for [`svd_search_and_rescore`].
#[derive(Clone, Copy, Debug)]
pub struct SvdSearch {
    /// Rank to use (capped at the basis rank).
    pub k: usize,
    /// Candidates per frame kept for exact rescoring.
    pub k_top: usize,
    /// Side of the square FFT tile over the map.
    pub tile: usize,
    /// Side of the NMS block: at most one candidate per `block x block` cells.
    pub block: usize,
    /// Also search the color-inverted frame.
    pub flip: bool,
}

impl SvdSearch {
    /// The settings used throughout the paper: 50 candidates, 512 tiles, 8x8 NMS blocks.
    pub fn new(k: usize, flip: bool) -> Self {
        Self {
            k,
            k_top: 50,
            tile: 512,
            block: 8,
            flip,
        }
    }
}

pub fn svd_search_and_rescore(
    s: &Array2<f32>,
    ts: &Array3<f32>,
    basis: &SvdBasis,
    opts: SvdSearch,
    par: Par,
) -> (SearchResult, SvdTimings) {
    let SvdSearch {
        k: k_use,
        k_top,
        tile,
        block,
        flip,
    } = opts;
    let t_total = Instant::now();
    let (big_h, big_w) = s.dim();
    let (m, h, w) = ts.dim();
    let k = k_use.min(basis.k);
    let hv = big_h - h + 1;
    let wv = big_w - w + 1;

    let t_eff = tile.min(hv).min(wv);
    let plan = Fft2dPlan::new(next_fast_len(t_eff + h - 1), next_fast_len(t_eff + w - 1));

    let s_slice = s.as_slice().unwrap();
    let ts_slice = ts.as_slice().unwrap();
    let b_slice = basis.basis.as_slice().unwrap();
    let tiles = tile_bounds(big_h, big_w, h, w, t_eff);

    let t0 = Instant::now();
    let bfs: Vec<_> = (0..k)
        .into_par_iter()
        .map(|j| plan.rfft2_template_conj(&b_slice[j * h * w..(j + 1) * h * w], h, w))
        .collect();
    let mut maps_sec = t0.elapsed().as_secs_f64();
    let mut combine_sec = 0.0;
    let mut nms_sec = 0.0;

    let mut pos_pool: Vec<Vec<(f32, usize, usize)>> = vec![Vec::new(); m];
    let mut neg_pool: Vec<Vec<(f32, usize, usize)>> = if flip {
        vec![Vec::new(); m]
    } else {
        Vec::new()
    };

    // Reuse scratch buffers across tiles to avoid repeated mmap page faults
    let coef_t = Mat::<f32>::from_fn(k, m, |j, i| basis.coef[(i, j)]);
    let max_npix = tiles
        .iter()
        .map(|&(_, _, vh, vw)| vh * vw)
        .max()
        .unwrap_or(1);
    let mut c_scratch = Mat::<f32>::zeros(max_npix, m);
    let mut mt_scratch = Mat::<f32>::zeros(max_npix, k);

    for &(y0, x0, vh, vw) in &tiles {
        let npix = vh * vw;

        let t0 = Instant::now();
        let sf = plan.rfft2_padded(&s_slice[y0 * big_w + x0..], vh + h - 1, vw + w - 1, big_w);
        let maps: Vec<Vec<f32>> = (0..k)
            .into_par_iter()
            .map(|j| plan.corr_tile(&sf, &bfs[j], vh, vw))
            .collect();
        for (j, map) in maps.iter().enumerate() {
            mt_scratch.col_as_slice_mut(j)[..npix].copy_from_slice(map);
        }
        maps_sec += t0.elapsed().as_secs_f64();

        let t0 = Instant::now();
        matmul(
            c_scratch.as_mut().subrows_mut(0, npix),
            Accum::Replace,
            mt_scratch.subrows(0, npix),
            coef_t.as_ref(),
            1.0,
            par,
        );
        combine_sec += t0.elapsed().as_secs_f64();

        let t0 = Instant::now();
        // faer::Mat is column-major, so column i is already frame i's contiguous vh*vw map (zero copy)
        let tp: Vec<_> = (0..m)
            .into_par_iter()
            .map(|i| {
                block_topk_one::<false>(
                    &c_scratch.col_as_slice(i)[..npix],
                    vh,
                    vw,
                    y0,
                    x0,
                    k_top,
                    block,
                )
            })
            .collect();
        for i in 0..m {
            pos_pool[i].extend_from_slice(&tp[i]);
        }

        if flip {
            let tn: Vec<_> = (0..m)
                .into_par_iter()
                .map(|i| {
                    block_topk_one::<true>(
                        &c_scratch.col_as_slice(i)[..npix],
                        vh,
                        vw,
                        y0,
                        x0,
                        k_top,
                        block,
                    )
                })
                .collect();
            for i in 0..m {
                neg_pool[i].extend_from_slice(&tn[i]);
            }
        }
        nms_sec += t0.elapsed().as_secs_f64();
    }

    let t0 = Instant::now();
    let res_pos = rescore_pool(&pos_pool, s_slice, big_w, ts_slice, (h, w), k_top, false);
    let res_neg =
        flip.then(|| rescore_pool(&neg_pool, s_slice, big_w, ts_slice, (h, w), k_top, true));
    let rescore_sec = t0.elapsed().as_secs_f64();

    let (mism_neg, y_neg, x_neg) = match res_neg {
        Some(rn) => (
            Some(rn.iter().map(|x| x.0).collect()),
            Some(rn.iter().map(|x| x.1).collect()),
            Some(rn.iter().map(|x| x.2).collect()),
        ),
        None => (None, None, None),
    };

    (
        SearchResult {
            mism_pos: res_pos.iter().map(|x| x.0).collect(),
            y_pos: res_pos.iter().map(|x| x.1).collect(),
            x_pos: res_pos.iter().map(|x| x.2).collect(),
            mism_neg,
            y_neg,
            x_neg,
            elapsed_sec: t_total.elapsed().as_secs_f64(),
        },
        SvdTimings {
            maps_sec,
            combine_sec,
            nms_sec,
            rescore_sec,
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::s;
    use rand::Rng;

    #[test]
    fn test_rsvd_orthogonality() {
        let mut rng = StdRng::seed_from_u64(100);
        let mut fs = Array3::<f32>::zeros((20, 48, 64));

        for i in 0..20 {
            let f = Array2::from_shape_fn((48, 64), |_| if rng.gen_bool(0.5) { 1.0 } else { -1.0 });
            fs.slice_mut(s![i, .., ..]).assign(&f);
        }

        let basis = build_svd_basis(&fs, 10, 42, Par::Seq);
        let d = 48 * 64;
        let b = basis.basis.as_slice().unwrap();

        for i in 0..basis.k {
            for j in 0..basis.k {
                let dot: f64 = (0..d)
                    .map(|p| b[i * d + p] as f64 * b[j * d + p] as f64)
                    .sum();
                let target = if i == j { 1.0 } else { 0.0 };
                assert!(
                    (dot - target).abs() < 1e-4,
                    "orthonormality failed at ({i},{j}): {dot}"
                );
            }
        }
    }

    #[test]
    fn test_block_topk_one_pos_and_neg() {
        let mut grid = vec![0.0f32; 8 * 8];
        grid[8 + 2] = 9.5;
        grid[6 * 8 + 5] = -12.0;

        let pos = block_topk_one::<false>(&grid, 8, 8, 10, 20, 1, 4);
        assert_eq!(pos.len(), 1);
        assert_eq!(pos[0], (9.5, 11, 22));

        let neg = block_topk_one::<true>(&grid, 8, 8, 10, 20, 1, 4);
        assert_eq!(neg.len(), 1);
        assert_eq!(neg[0], (12.0, 16, 25));
    }
}
