use ndarray::{Array2, Array3, s};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sym8 {
    R0,
    R90,
    R180,
    R270,
    M0,
    M90,
    M180,
    M270,
}

pub const ALL8: [Sym8; 8] = [
    Sym8::R0,
    Sym8::R90,
    Sym8::R180,
    Sym8::R270,
    Sym8::M0,
    Sym8::M90,
    Sym8::M180,
    Sym8::M270,
];

#[inline]
fn rot90_ccw(a: &Array2<f32>, k: usize) -> Array2<f32> {
    let mut cur = a.clone();

    for _ in 0..(k % 4) {
        let (h, w) = cur.dim();
        let mut next = Array2::<f32>::zeros((w, h));

        for r in 0..h {
            for c in 0..w {
                next[[w - 1 - c, r]] = cur[[r, c]];
            }
        }

        cur = next;
    }

    cur
}

#[inline]
fn flip_h(a: &Array2<f32>) -> Array2<f32> {
    let (h, w) = a.dim();
    let mut out = Array2::<f32>::zeros((h, w));

    for r in 0..h {
        for c in 0..w {
            out[[r, w - 1 - c]] = a[[r, c]];
        }
    }

    out
}

pub fn apply_sym(a: &Array2<f32>, sym: Sym8) -> Array2<f32> {
    match sym {
        Sym8::R0 => a.clone(),
        Sym8::R90 => rot90_ccw(a, 1),
        Sym8::R180 => rot90_ccw(a, 2),
        Sym8::R270 => rot90_ccw(a, 3),
        Sym8::M0 => flip_h(a),
        Sym8::M90 => rot90_ccw(&flip_h(a), 1),
        Sym8::M180 => rot90_ccw(&flip_h(a), 2),
        Sym8::M270 => rot90_ccw(&flip_h(a), 3),
    }
}

pub fn apply_sym_inv(a: &Array2<f32>, sym: Sym8) -> Array2<f32> {
    match sym {
        Sym8::R0 => a.clone(),
        Sym8::R90 => rot90_ccw(a, 3),
        Sym8::R180 => rot90_ccw(a, 2),
        Sym8::R270 => rot90_ccw(a, 1),
        Sym8::M0 => flip_h(a),
        Sym8::M90 => flip_h(&rot90_ccw(a, 3)),
        Sym8::M180 => flip_h(&rot90_ccw(a, 2)),
        Sym8::M270 => flip_h(&rot90_ccw(a, 1)),
    }
}

pub fn apply_sym_batch(frames: &Array3<f32>, sym: Sym8) -> Array3<f32> {
    let (n, _, _) = frames.dim();
    let first = apply_sym(&frames.slice(s![0, .., ..]).to_owned(), sym);
    let (hr, wr) = first.dim();

    let mut out = Array3::<f32>::zeros((n, hr, wr));
    out.slice_mut(s![0, .., ..]).assign(&first);

    for i in 1..n {
        let fi = apply_sym(&frames.slice(s![i, .., ..]).to_owned(), sym);
        out.slice_mut(s![i, .., ..]).assign(&fi);
    }

    out
}

#[inline]
fn sample_bilinear(a: &Array2<f32>, y: f64, x: f64) -> f64 {
    let (h, w) = a.dim();
    if y < -0.5 || x < -0.5 || y > (h as f64 - 0.5) || x > (w as f64 - 0.5) {
        return 0.0;
    }

    let y0 = y.floor() as isize;
    let x0 = x.floor() as isize;
    let fy = y - y0 as f64;
    let fx = x - x0 as f64;

    let get = |r: isize, c: isize| -> f64 {
        if r >= 0 && r < h as isize && c >= 0 && c < w as isize {
            a[[r as usize, c as usize]] as f64
        } else {
            0.0
        }
    };

    let v00 = get(y0, x0);
    let v01 = get(y0, x0 + 1);
    let v10 = get(y0 + 1, x0);
    let v11 = get(y0 + 1, x0 + 1);

    (1.0 - fy) * ((1.0 - fx) * v00 + fx * v01) + fy * ((1.0 - fx) * v10 + fx * v11)
}

pub fn rotate_frame_masked(f: &Array2<f32>, theta_deg: f64) -> (Array2<f32>, f64) {
    let (h, w) = f.dim();
    if (theta_deg % 360.0).abs() < 1e-9 {
        return (f.clone(), (h * w) as f64);
    }

    let (sin_t, cos_t) = theta_deg.to_radians().sin_cos();
    let hr = ((h as f64 * cos_t.abs() + w as f64 * sin_t.abs()).ceil() as usize) + 2;
    let wr = ((h as f64 * sin_t.abs() + w as f64 * cos_t.abs()).ceil() as usize) + 2;

    let cy_in = (h as f64 - 1.0) / 2.0;
    let cx_in = (w as f64 - 1.0) / 2.0;
    let cy_out = (hr as f64 - 1.0) / 2.0;
    let cx_out = (wr as f64 - 1.0) / 2.0;

    let ones = Array2::<f32>::ones((h, w));
    let mut out = Array2::<f32>::zeros((hr, wr));
    let mut w_sum = 0.0f64;

    for r in 0..hr {
        let dy = r as f64 - cy_out;

        for col in 0..wr {
            let dx = col as f64 - cx_out;
            let x_in = cx_in + cos_t * dx - sin_t * dy;
            let y_in = cy_in + sin_t * dx + cos_t * dy;

            if sample_bilinear(&ones, y_in, x_in) >= 0.5 {
                let val = sample_bilinear(f, y_in, x_in);
                out[[r, col]] = if val >= 0.0 { 1.0 } else { -1.0 };
                w_sum += 1.0;
            }
        }
    }

    (out, w_sum)
}

/// [`rotate_frame_masked`] applied to every frame of a batch: the rotated frames
/// (all the same box size) and each frame's weight sum (its number of valid pixels).
pub fn rotate_batch_masked(frames: &Array3<f32>, theta_deg: f64) -> (Array3<f32>, Vec<f64>) {
    let n = frames.dim().0;
    let rotated: Vec<(Array2<f32>, f64)> = (0..n)
        .map(|i| rotate_frame_masked(&frames.slice(s![i, .., ..]).to_owned(), theta_deg))
        .collect();
    let (hr, wr) = rotated[0].0.dim();

    let mut out = Array3::<f32>::zeros((n, hr, wr));
    let mut w_sums = Vec::with_capacity(n);
    for (i, (t, w)) in rotated.into_iter().enumerate() {
        out.slice_mut(s![i, .., ..]).assign(&t);
        w_sums.push(w);
    }
    (out, w_sums)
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
    fn test_sym8_invertible() {
        let x = rand_pm1(48, 64, 50);

        for sym in ALL8 {
            let y = apply_sym(&x, sym);
            let z = apply_sym_inv(&y, sym);
            assert_eq!(x, z, "sym {sym:?} not invertible");
        }
    }

    #[test]
    fn test_rotate_masked_zero_deg_identity() {
        let x = rand_pm1(48, 64, 51);
        let (rot, w_sum) = rotate_frame_masked(&x, 0.0);

        assert_eq!(rot, x);
        assert_eq!(w_sum, (48 * 64) as f64);
    }
}
