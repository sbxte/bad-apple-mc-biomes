use badapple_core::fft2::{Fft2dPlan, next_fast_len};
use badapple_core::{popcount, rotate};
use criterion::{Criterion, black_box, criterion_group, criterion_main};
use faer::linalg::matmul::matmul;
use faer::{Accum, Mat, Par};
use ndarray::Array2;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

fn rand_pm1(h: usize, w: usize, seed: u64) -> Array2<f32> {
    let mut rng = StdRng::seed_from_u64(seed);
    Array2::from_shape_fn((h, w), |_| if rng.gen_bool(0.5) { 1.0 } else { -1.0 })
}

fn bench_fft2_tile(c: &mut Criterion) {
    let (h, w, tile) = (48, 64, 512);
    let (sh, sw) = (tile + h - 1, tile + w - 1);
    let plan = Fft2dPlan::new(next_fast_len(sh), next_fast_len(sw));

    let s = rand_pm1(sh, sw, 1);
    let f = rand_pm1(h, w, 2);
    let s_slice = s.as_slice().unwrap();
    let f_slice = f.as_slice().unwrap();

    let sf = plan.rfft2_padded(s_slice, sh, sw, sw);
    let tf = plan.rfft2_template_conj(f_slice, h, w);

    c.bench_function("fft2_rfft2_512tile", |b| {
        b.iter(|| plan.rfft2_padded(black_box(s_slice), sh, sw, sw));
    });

    c.bench_function("fft2_corr_512tile", |b| {
        b.iter(|| plan.corr_tile(black_box(&sf), black_box(&tf), tile, tile));
    });
}

fn bench_popcount_tile(c: &mut Criterion) {
    let (h, w, tile) = (48, 64, 512);
    let s = rand_pm1(tile + h - 1, tile + w - 1, 3);
    let f = rand_pm1(h, w, 4);

    c.bench_function("popcount_map_512tile", |b| {
        b.iter(|| popcount::popcount_map(black_box(&s), black_box(&f)));
    });
}

fn bench_svd_combine_gemm(c: &mut Criterion) {
    let npix = 512 * 512;
    let m = 40;

    for k in [20usize, 40] {
        let mt = Mat::<f32>::from_fn(npix, k, |r, c| ((r + c) % 7) as f32 * 0.1);
        let coef = Mat::<f32>::from_fn(k, m, |r, c| ((r * 3 + c) % 5) as f32 * 0.2);
        let mut out = Mat::<f32>::zeros(npix, m);

        c.bench_function(&format!("svd_combine_gemm_512tile_k{k}_m{m}"), |b| {
            b.iter(|| {
                matmul(
                    out.as_mut(),
                    Accum::Replace,
                    black_box(mt.as_ref()),
                    black_box(coef.as_ref()),
                    1.0,
                    Par::rayon(0),
                );
            });
        });
    }
}

fn bench_rescore_and_rotate(c: &mut Criterion) {
    let s = rand_pm1(512, 512, 5);
    let f = rand_pm1(48, 64, 6);
    let coords: Vec<(usize, usize)> = (0..50).map(|i| (i * 7, i * 5)).collect();

    c.bench_function("rescore_exact_dot_50", |b| {
        b.iter(|| {
            popcount::rescore_exact_dot(
                black_box(s.as_slice().unwrap()),
                512,
                black_box(f.as_slice().unwrap()),
                48,
                64,
                black_box(&coords),
            )
        });
    });

    c.bench_function("rotate_frame_masked_25deg", |b| {
        b.iter(|| rotate::rotate_frame_masked(black_box(&f), black_box(25.0)));
    });
}

criterion_group!(
    benches,
    bench_fft2_tile,
    bench_popcount_tile,
    bench_svd_combine_gemm,
    bench_rescore_and_rotate,
);
criterion_main!(benches);
