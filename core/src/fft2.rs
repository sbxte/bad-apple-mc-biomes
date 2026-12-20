use num_complex::Complex;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};
use rustfft::{Fft, FftPlanner};
use std::sync::Arc;

#[inline]
fn is_235_smooth(mut x: usize) -> bool {
    while x % 2 == 0 {
        x /= 2;
    }
    while x % 3 == 0 {
        x /= 3;
    }
    while x % 5 == 0 {
        x /= 5;
    }

    x == 1
}

#[inline]
pub fn next_fast_len(n: usize) -> usize {
    let mut m = n.max(2);
    if m % 2 != 0 {
        m += 1;
    }

    while !is_235_smooth(m) {
        m += 2;
    }

    m
}

pub struct Fft2dPlan {
    pub fh: usize,
    pub fw: usize,
    pub fw_c: usize,
    r2c: Arc<dyn RealToComplex<f32>>,
    c2r: Arc<dyn ComplexToReal<f32>>,
    col_fwd: Arc<dyn Fft<f32>>,
    col_inv: Arc<dyn Fft<f32>>,
}

impl Fft2dPlan {
    pub fn new(fh: usize, fw: usize) -> Self {
        assert!(fw % 2 == 0, "fw must be even for realfft");

        let mut rplanner = RealFftPlanner::<f32>::new();
        let r2c = rplanner.plan_fft_forward(fw);
        let c2r = rplanner.plan_fft_inverse(fw);

        let mut cplanner = FftPlanner::<f32>::new();
        let col_fwd = cplanner.plan_fft_forward(fh);
        let col_inv = cplanner.plan_fft_inverse(fh);

        Self {
            fh,
            fw,
            fw_c: fw / 2 + 1,
            r2c,
            c2r,
            col_fwd,
            col_inv,
        }
    }

    #[inline]
    fn transform_cols(&self, spec: &mut [Complex<f32>], fft: &Arc<dyn Fft<f32>>) {
        let mut col = vec![Complex::new(0.0f32, 0.0f32); self.fh];
        let mut scratch = vec![Complex::new(0.0f32, 0.0f32); fft.get_inplace_scratch_len()];

        for c in 0..self.fw_c {
            for r in 0..self.fh {
                col[r] = spec[r * self.fw_c + c];
            }

            fft.process_with_scratch(&mut col, &mut scratch);

            for r in 0..self.fh {
                spec[r * self.fw_c + c] = col[r];
            }
        }
    }

    pub fn rfft2_padded(
        &self,
        src: &[f32],
        h: usize,
        w: usize,
        src_stride: usize,
    ) -> Vec<Complex<f32>> {
        let mut row_in = vec![0.0f32; self.fw];
        let mut row_out = vec![Complex::new(0.0f32, 0.0f32); self.fw_c];
        let mut scratch = self.r2c.make_scratch_vec();
        let mut spec = vec![Complex::new(0.0f32, 0.0f32); self.fh * self.fw_c];

        for r in 0..h {
            row_in[..w].copy_from_slice(&src[r * src_stride..r * src_stride + w]);
            row_in[w..].fill(0.0);

            self.r2c
                .process_with_scratch(&mut row_in, &mut row_out, &mut scratch)
                .unwrap();

            spec[r * self.fw_c..(r + 1) * self.fw_c].copy_from_slice(&row_out);
        }

        self.transform_cols(&mut spec, &self.col_fwd);

        spec
    }

    pub fn rfft2_template_conj(&self, src: &[f32], h: usize, w: usize) -> Vec<Complex<f32>> {
        let mut spec = self.rfft2_padded(src, h, w, w);

        for v in &mut spec {
            v.im = -v.im;
        }

        spec
    }

    pub fn irfft2(&self, spec_in: &[Complex<f32>]) -> Vec<f32> {
        let mut spec = spec_in.to_vec();
        self.transform_cols(&mut spec, &self.col_inv);

        let scale = 1.0f32 / (self.fh * self.fw) as f32;
        let mut out = vec![0.0f32; self.fh * self.fw];
        let mut row_in = vec![Complex::new(0.0f32, 0.0f32); self.fw_c];
        let mut row_out = vec![0.0f32; self.fw];
        let mut scratch = self.c2r.make_scratch_vec();

        for r in 0..self.fh {
            row_in.copy_from_slice(&spec[r * self.fw_c..(r + 1) * self.fw_c]);
            // realfft requires DC and Nyquist imaginary components to be exactly zero
            row_in[0].im = 0.0;
            row_in[self.fw_c - 1].im = 0.0;

            self.c2r
                .process_with_scratch(&mut row_in, &mut row_out, &mut scratch)
                .unwrap();

            let dst = &mut out[r * self.fw..(r + 1) * self.fw];
            for (d, &v) in dst.iter_mut().zip(row_out.iter()) {
                *d = v * scale;
            }
        }

        out
    }

    pub fn corr_tile(
        &self,
        sf: &[Complex<f32>],
        tf_conj: &[Complex<f32>],
        vh: usize,
        vw: usize,
    ) -> Vec<f32> {
        let mut prod = vec![Complex::new(0.0f32, 0.0f32); sf.len()];
        for ((p, &a), &b) in prod.iter_mut().zip(sf.iter()).zip(tf_conj.iter()) {
            *p = a * b;
        }

        let full = self.irfft2(&prod);
        let mut out = vec![0.0f32; vh * vw];

        for r in 0..vh {
            out[r * vw..(r + 1) * vw].copy_from_slice(&full[r * self.fw..r * self.fw + vw]);
        }

        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    #[test]
    fn test_next_fast_len() {
        for n in [1, 2, 17, 48, 64, 512, 559, 575, 1000] {
            let m = next_fast_len(n);
            assert!(m >= n && m % 2 == 0 && is_235_smooth(m), "n={n}, m={m}");
        }
    }

    #[test]
    fn test_fft2_roundtrip() {
        let mut rng = StdRng::seed_from_u64(1);
        let x: Vec<f32> = (0..48 * 64)
            .map(|_| if rng.gen_bool(0.5) { 1.0 } else { -1.0 })
            .collect();

        let plan = Fft2dPlan::new(64, 64);
        let spec = plan.rfft2_padded(&x, 48, 64, 64);
        let rec = plan.irfft2(&spec);

        let mut max_err = 0.0f32;
        for r in 0..48 {
            for c in 0..64 {
                max_err = max_err.max((rec[r * 64 + c] - x[r * 64 + c]).abs());
            }
        }

        assert!(max_err < 1e-5, "FFT2 roundtrip max_err={max_err}");
    }
}
