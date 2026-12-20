use badapple_core::{correlate, popcount, rotate, svd};
use faer::Par;
use ndarray::{Array2, Array3, s};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

fn rand_pm1_2d(h: usize, w: usize, seed: u64) -> Array2<f32> {
    let mut rng = StdRng::seed_from_u64(seed);
    Array2::from_shape_fn((h, w), |_| if rng.gen_bool(0.5) { 1.0 } else { -1.0 })
}

#[test]
fn test_fft_equals_naive_equals_popcount_exact() {
    let s = rand_pm1_2d(128, 128, 10);
    let f = rand_pm1_2d(48, 64, 20);

    let c_naive = correlate::corr_naive(&s, &f);
    let c_fft = correlate::corr_fft_full(&s, &f, 40);
    let m_pop = popcount::popcount_map(&s, &f);

    let hw = (48 * 64) as f64;
    let mut max_dc = 0.0f64;

    for ((y, x), &cn) in c_naive.indexed_iter() {
        let cf = c_fft[[y, x]] as f64;
        max_dc = max_dc.max((cn - cf).abs());

        let m_fft = ((hw - cf.round()) / 2.0).round() as u32;
        assert_eq!(m_pop[[y, x]], m_fft, "mismatch at ({y},{x})");
    }

    assert!(max_dc < 1e-2, "max_dc={max_dc}");
}

#[test]
fn test_weighted_and_masked_identity() {
    let s = rand_pm1_2d(128, 128, 30);
    let f = rand_pm1_2d(48, 64, 40);

    let (tw, w_sum) = rotate::rotate_frame_masked(&f, 25.0);
    let c_naive = correlate::corr_naive(&s, &tw);
    let c_fft = correlate::corr_fft_full(&s, &tw, 40);
    let (hr, wr) = tw.dim();

    let mut max_err = 0.0f64;
    for y in 0..c_naive.dim().0 {
        for x in 0..c_naive.dim().1 {
            max_err = max_err.max((c_naive[[y, x]] - c_fft[[y, x]] as f64).abs());
        }
    }
    assert!(max_err < 1e-2, "masked 25-deg max_err={max_err}");

    let mut direct_mism = 0.0f64;
    for r in 0..hr {
        for c in 0..wr {
            if tw[[r, c]] != 0.0 && s[[5 + r, 7 + c]] != tw[[r, c]] {
                direct_mism += 1.0;
            }
        }
    }

    let from_corr = (w_sum - c_naive[[5, 7]]) / 2.0;
    assert!((direct_mism - from_corr).abs() < 1e-9);
}

#[test]
fn test_svd_full_rank_equals_exact() {
    let s = rand_pm1_2d(128, 128, 60);
    let mut fs = Array3::<f32>::zeros((3, 48, 64));

    for i in 0..3 {
        fs.slice_mut(s![i, .., ..])
            .assign(&rand_pm1_2d(48, 64, 70 + i as u64));
    }

    let ex = correlate::exact_search(&s, &fs, 40, true, None);
    let basis = svd::build_svd_basis(&fs, 3, 0, Par::Seq);
    let (rs, _) = svd::svd_search_and_rescore(
        &s,
        &fs,
        &basis,
        svd::SvdSearch {
            k: 3,
            k_top: 50,
            tile: 40,
            block: 4,
            flip: true,
        },
        Par::Seq,
    );

    assert_eq!(ex.mism_pos, rs.mism_pos);
    assert_eq!(ex.mism_neg, rs.mism_neg);
}
