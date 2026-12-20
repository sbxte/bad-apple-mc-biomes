//! Summary statistics used in the reports.

/// Median (mean of the two middle values for an even count); 0 for an empty input.
pub fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    let n = v.len();
    if n == 0 {
        0.0
    } else if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

/// Percentile `p` (0..=100) by nearest rank: the sorted value at `round(p/100 * (n-1))`.
/// Used by the matcher reports (`eval`, `sweep`, `match-video`).
pub fn percentile_nearest(mut v: Vec<f64>, p: f64) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    let idx = ((p / 100.0) * (v.len() - 1) as f64).round() as usize;
    v[idx]
}

/// Percentile `p` (0..=100) with linear interpolation between neighboring ranks
/// (NumPy's default); 0 for an empty input. Used by the smoothing report.
pub fn percentile_linear(mut v: Vec<f64>, p: f64) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    let n = v.len();
    if n == 0 {
        return 0.0;
    }
    let pos = (p / 100.0) * (n - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - lo as f64;
    v[lo] * (1.0 - frac) + v[hi] * frac
}

/// Peak resident memory of this process in MiB (Linux `VmHWM`), if available.
pub fn peak_rss_mb() -> Option<f64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let rest = status.lines().find_map(|l| l.strip_prefix("VmHWM:"))?;
    let kb: f64 = rest.split_whitespace().next()?.parse().ok()?;
    Some(kb / 1024.0)
}
