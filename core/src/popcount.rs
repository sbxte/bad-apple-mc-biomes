use crate::correlate::SearchResult;
use ndarray::{Array2, Array3};
use rayon::prelude::*;
use std::time::Instant;

fn pack_map_rows(s: &[f32], big_h: usize, big_w: usize) -> (Vec<u64>, usize) {
    // +1 trailing zero word so (base + 1) is always in bounds when sh > 0
    let stride = big_w.div_ceil(64) + 1;
    let mut packed = vec![0u64; big_h * stride];

    for r in 0..big_h {
        let sr = &s[r * big_w..(r + 1) * big_w];
        let dst = &mut packed[r * stride..(r + 1) * stride];

        for (c, &val) in sr.iter().enumerate() {
            if val > 0.0 {
                dst[c >> 6] |= 1u64 << (c & 63);
            }
        }
    }

    (packed, stride)
}

fn pack_frame_64(f: &[f32], h: usize, w: usize) -> Vec<u64> {
    assert!(w <= 64, "popcount requires w <= 64");

    let mut bits = vec![0u64; h];

    for r in 0..h {
        let mut v = 0u64;
        let fr = &f[r * w..(r + 1) * w];

        for (c, &val) in fr.iter().enumerate() {
            if val > 0.0 {
                v |= 1u64 << c;
            }
        }

        bits[r] = v;
    }

    bits
}

#[inline(always)]
fn score_pos<const FULL64: bool>(
    packed: &[u64],
    stride: usize,
    y: usize,
    w0: usize,
    sh: usize,
    fbits: &[u64],
    mask: u64,
) -> u32 {
    let mut mism = 0u32;
    let mut base = y * stride + w0;

    if sh == 0 {
        for &fb in fbits {
            let win = unsafe { *packed.get_unchecked(base) };
            let diff = if FULL64 { win ^ fb } else { (win ^ fb) & mask };
            mism += diff.count_ones();
            base += stride;
        }
    } else {
        let rsh = 64 - sh;

        for &fb in fbits {
            let (a, b) = unsafe { (*packed.get_unchecked(base), *packed.get_unchecked(base + 1)) };
            let win = (a >> sh) | (b << rsh);
            let diff = if FULL64 { win ^ fb } else { (win ^ fb) & mask };
            mism += diff.count_ones();
            base += stride;
        }
    }

    mism
}

pub fn popcount_map(s: &Array2<f32>, f: &Array2<f32>) -> Array2<u32> {
    let (big_h, big_w) = s.dim();
    let (h, w) = f.dim();
    let hv = big_h - h + 1;
    let wv = big_w - w + 1;

    let (packed, stride) = pack_map_rows(s.as_slice().unwrap(), big_h, big_w);
    let fbits = pack_frame_64(f.as_slice().unwrap(), h, w);
    let mask = if w == 64 { u64::MAX } else { (1u64 << w) - 1 };

    let mut out = vec![0u32; hv * wv];

    out.par_chunks_mut(wv).enumerate().for_each(|(y, row_out)| {
        if w == 64 {
            for (c, out) in row_out.iter_mut().enumerate() {
                *out = score_pos::<true>(&packed, stride, y, c >> 6, c & 63, &fbits, u64::MAX);
            }
        } else {
            for (c, out) in row_out.iter_mut().enumerate() {
                *out = score_pos::<false>(&packed, stride, y, c >> 6, c & 63, &fbits, mask);
            }
        }
    });

    Array2::from_shape_vec((hv, wv), out).unwrap()
}

pub fn popcount_search(s: &Array2<f32>, fs: &Array3<f32>, flip: bool) -> SearchResult {
    let t_start = Instant::now();
    let (big_h, big_w) = s.dim();
    let (m, h, w) = fs.dim();
    let hv = big_h - h + 1;
    let wv = big_w - w + 1;
    let hw = (h * w) as u32;
    let mask = if w == 64 { u64::MAX } else { (1u64 << w) - 1 };

    let (packed, stride) = pack_map_rows(s.as_slice().unwrap(), big_h, big_w);
    let fs_slice = fs.as_slice().unwrap();

    let mut mism_pos = Vec::with_capacity(m);
    let mut y_pos = Vec::with_capacity(m);
    let mut x_pos = Vec::with_capacity(m);
    let mut mism_neg = flip.then(|| Vec::with_capacity(m));
    let mut y_neg = flip.then(|| Vec::with_capacity(m));
    let mut x_neg = flip.then(|| Vec::with_capacity(m));

    for i in 0..m {
        let fbits = pack_frame_64(&fs_slice[i * h * w..(i + 1) * h * w], h, w);

        let (bmin, bymin, bxmin, bmax, bymax, bxmax) = (0..hv)
            .into_par_iter()
            .map(|y| {
                let (mut lmin, mut lymin, mut lxmin) = (hw + 1, 0usize, 0usize);
                let (mut lmax, mut lymax, mut lxmax) = (0u32, 0usize, 0usize);

                for c in 0..wv {
                    let mism = if w == 64 {
                        score_pos::<true>(&packed, stride, y, c >> 6, c & 63, &fbits, u64::MAX)
                    } else {
                        score_pos::<false>(&packed, stride, y, c >> 6, c & 63, &fbits, mask)
                    };

                    if mism < lmin {
                        (lmin, lymin, lxmin) = (mism, y, c);
                    }
                    if flip && mism >= lmax {
                        (lmax, lymax, lxmax) = (mism, y, c);
                    }
                }

                (lmin, lymin, lxmin, lmax, lymax, lxmax)
            })
            .reduce(
                || (hw + 1, 0, 0, 0, 0, 0),
                |a, b| {
                    let (min_v, min_y, min_x) = if a.0 <= b.0 {
                        (a.0, a.1, a.2)
                    } else {
                        (b.0, b.1, b.2)
                    };
                    let (max_v, max_y, max_x) = if a.3 >= b.3 {
                        (a.3, a.4, a.5)
                    } else {
                        (b.3, b.4, b.5)
                    };

                    (min_v, min_y, min_x, max_v, max_y, max_x)
                },
            );

        mism_pos.push(bmin as f64);
        y_pos.push(bymin);
        x_pos.push(bxmin);

        if flip {
            mism_neg.as_mut().unwrap().push((hw - bmax) as f64);
            y_neg.as_mut().unwrap().push(bymax);
            x_neg.as_mut().unwrap().push(bxmax);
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

pub fn rescore_exact_dot(
    s: &[f32],
    big_w: usize,
    t: &[f32],
    h: usize,
    w: usize,
    coords: &[(usize, usize)],
) -> Vec<f64> {
    coords
        .iter()
        .map(|&(y, x)| {
            let mut acc = 0.0f64;

            for r in 0..h {
                let sr = &s[(y + r) * big_w + x..(y + r) * big_w + x + w];
                let tr = &t[r * w..(r + 1) * w];

                for c in 0..w {
                    acc += sr[c] as f64 * tr[c] as f64;
                }
            }

            acc
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    fn rand_pm1(h: usize, w: usize, seed: u64) -> Array2<f32> {
        let mut rng = StdRng::seed_from_u64(seed);
        Array2::from_shape_fn((h, w), |_| if rng.gen_bool(0.5) { 1.0 } else { -1.0 })
    }

    #[test]
    fn test_popcount_word_boundaries_and_tail_mask() {
        let s = rand_pm1(70, 140, 7);

        // Test both exact 64-wide (FULL64=true) and narrow width (FULL64=false, tail masking)
        for w in [64usize, 37usize] {
            let h = 16;
            let f = rand_pm1(h, w, 100 + w as u64);
            let m_pop = popcount_map(&s, &f);

            // Check sh == 0 (c = 0, 64) and sh > 0 (c = 1, 63, 65)
            for &c in &[0usize, 1, 63, 64, 65] {
                if c + w > 140 {
                    continue;
                }
                let dot = rescore_exact_dot(
                    s.as_slice().unwrap(),
                    140,
                    f.as_slice().unwrap(),
                    h,
                    w,
                    &[(3, c)],
                )[0];
                let expected = ((h * w) as f64 - dot) as u32 / 2;
                assert_eq!(m_pop[[3, c]], expected, "w={w}, c={c}");
            }
        }
    }
}
