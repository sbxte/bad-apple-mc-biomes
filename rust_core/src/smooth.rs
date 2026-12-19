use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};
use std::time::Instant;

/// Map Sym8 label to (base_angle_deg at theta=0, mirror flag, swapped_hw).
/// `rot90_ccw(k)` in `rotate::apply_sym` sends (r, c) to (w-1-c, r), so sampling the inverse
/// in world coordinates uses -90*k degrees (R90 -> 270, R270 -> 90); the `M*` labels mirror first.
#[inline]
pub fn sym_info(sym: &str) -> Result<(f64, i32, bool)> {
    match sym {
        "R0" => Ok((0.0, 0, false)),
        "R90" => Ok((270.0, 0, true)),
        "R180" => Ok((180.0, 0, false)),
        "R270" => Ok((90.0, 0, true)),
        "M0" => Ok((0.0, 1, false)),
        "M90" => Ok((270.0, 1, true)),
        "M180" => Ok((180.0, 1, false)),
        "M270" => Ok((90.0, 1, true)),
        other => bail!("unknown sym8 label: {other}"),
    }
}

/// Convert a match choice (with optional `theta_deg`) to `(cx, cz, angle_deg, mirror)`
/// in world block coordinates for `cubiomes_render`.
/// Convert a match (symmetry, angle, window corner `(y, x)` in map cells) to the
/// `(cx, cz, angle_deg, mirror)` query of `cubiomes_render`: the world-block center of the
/// (rotated) window and the sampling-lattice angle (`-90k - theta`, or `-90k + theta` with a mirror).
pub fn match_to_render_query(
    sym: &str,
    theta_deg: f64,
    y: usize,
    x: usize,
    half_map: f64,
) -> Result<(f64, f64, f64, i32)> {
    let (base_ang, mir, swapped) = sym_info(sym)?;
    let (hr0, wr0) = if (theta_deg % 360.0).abs() < 1e-9 {
        (48.0f64, 64.0f64)
    } else {
        let (s, c) = theta_deg.to_radians().sin_cos();
        let hr = (48.0 * c.abs() + 64.0 * s.abs()).ceil() + 2.0;
        let wr = (48.0 * s.abs() + 64.0 * c.abs()).ceil() + 2.0;
        (hr, wr)
    };

    let (hr, wr) = if swapped { (wr0, hr0) } else { (hr0, wr0) };
    let cx = (x as f64 + (wr - 1.0) / 2.0 - half_map) * 4.0;
    let cz = (y as f64 + (hr - 1.0) / 2.0 - half_map) * 4.0;
    let ang = if mir != 0 {
        (base_ang + theta_deg).rem_euclid(360.0)
    } else {
        (base_ang - theta_deg).rem_euclid(360.0)
    };
    Ok((cx, cz, ang, mir))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PolChoiceIn {
    pub mism_pct: f64,
    #[serde(default)]
    pub theta_deg: f64,
    pub sym: String,
    pub y: usize,
    pub x: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CandChoice {
    pub mism_pct: f64,
    #[serde(default)]
    pub theta_deg: f64,
    pub sym: String,
    pub pol: i32,
    pub y: usize,
    pub x: usize,
}

#[derive(Debug, Clone, Deserialize)]
pub struct MatchEntry {
    pub frame: usize,
    pub pos: PolChoiceIn,
    pub neg: PolChoiceIn,
    #[serde(default)]
    pub cands: Vec<CandChoice>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PathEntry {
    pub frame: usize,
    pub choice: CandChoice,
}

#[derive(Debug, Clone, Copy)]
struct CandFeat {
    cx: f64,
    cy: f64,
    ang: f64,
    mir: i32,
    pol: i32,
    mism: f64,
}

fn cand_feat(c: &CandChoice) -> Result<CandFeat> {
    let (cx_blk, cz_blk, eff_ang, mir) =
        match_to_render_query(&c.sym, c.theta_deg, c.y, c.x, 0.0)?;
    Ok(CandFeat {
        cx: cx_blk / 4.0,
        cy: cz_blk / 4.0,
        ang: eff_ang,
        mir,
        pol: c.pol,
        mism: c.mism_pct,
    })
}

fn extract_cands(entry: &MatchEntry) -> Vec<CandChoice> {
    if !entry.cands.is_empty() {
        return entry.cands.clone();
    }
    vec![
        CandChoice {
            mism_pct: entry.pos.mism_pct,
            theta_deg: entry.pos.theta_deg,
            sym: entry.pos.sym.clone(),
            pol: 1,
            y: entry.pos.y,
            x: entry.pos.x,
        },
        CandChoice {
            mism_pct: entry.neg.mism_pct,
            theta_deg: entry.neg.theta_deg,
            sym: entry.neg.sym.clone(),
            pol: -1,
            y: entry.neg.y,
            x: entry.neg.x,
        },
    ]
}

fn independent_best(entry: &MatchEntry) -> CandChoice {
    if entry.pos.mism_pct <= entry.neg.mism_pct {
        CandChoice {
            mism_pct: entry.pos.mism_pct,
            theta_deg: entry.pos.theta_deg,
            sym: entry.pos.sym.clone(),
            pol: 1,
            y: entry.pos.y,
            x: entry.pos.x,
        }
    } else {
        CandChoice {
            mism_pct: entry.neg.mism_pct,
            theta_deg: entry.neg.theta_deg,
            sym: entry.neg.sym.clone(),
            pol: -1,
            y: entry.neg.y,
            x: entry.neg.x,
        }
    }
}

#[derive(Debug, Clone)]
pub struct SmoothMetrics {
    pub median_pct: f64,
    pub p90_pct: f64,
    pub pol_flips: usize,
    pub pos_jumps_gt24: usize,
    pub rot_jumps_gt15: usize,
    pub mir_flips: usize,
}

fn median_f64(mut v: Vec<f64>) -> f64 {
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

fn percentile_linear(mut v: Vec<f64>, pct: f64) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    let n = v.len();
    if n == 0 {
        return 0.0;
    }
    let pos = (pct / 100.0) * (n - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - lo as f64;
    v[lo] * (1.0 - frac) + v[hi] * frac
}

pub fn compute_metrics(choices: &[CandChoice]) -> Result<SmoothMetrics> {
    let feats: Vec<CandFeat> = choices.iter().map(cand_feat).collect::<Result<_>>()?;
    let misms: Vec<f64> = feats.iter().map(|f| f.mism).collect();

    let mut pol_flips = 0usize;
    let mut pos_jumps_gt24 = 0usize;
    let mut rot_jumps_gt15 = 0usize;
    let mut mir_flips = 0usize;

    for i in 1..feats.len() {
        let a = feats[i - 1];
        let b = feats[i];
        if b.pol != a.pol {
            pol_flips += 1;
        }
        if (b.cx - a.cx).hypot(b.cy - a.cy) > 24.0 {
            pos_jumps_gt24 += 1;
        }
        let mut da = (b.ang - a.ang).abs().rem_euclid(360.0);
        if da > 180.0 {
            da = 360.0 - da;
        }
        if da > 15.0 {
            rot_jumps_gt15 += 1;
        }
        if b.mir != a.mir {
            mir_flips += 1;
        }
    }

    Ok(SmoothMetrics {
        median_pct: median_f64(misms.clone()),
        p90_pct: percentile_linear(misms, 90.0),
        pol_flips,
        pos_jumps_gt24,
        rot_jumps_gt15,
        mir_flips,
    })
}

pub fn viterbi_smooth(
    matches: &[MatchEntry],
    lam_pol: f64,
    lam_pos: f64,
    pos_cap: f64,
    lam_rot: f64,
    lam_mir: f64,
) -> Result<Vec<PathEntry>> {
    ensure!(!matches.is_empty(), "matches list is empty");
    let n = matches.len();
    let cand_lists: Vec<Vec<CandChoice>> = matches.iter().map(extract_cands).collect();
    let feat_lists: Vec<Vec<CandFeat>> = cand_lists
        .iter()
        .map(|cl| cl.iter().map(cand_feat).collect::<Result<Vec<_>>>())
        .collect::<Result<Vec<_>>>()?;

    let mut dp: Vec<f64> = feat_lists[0].iter().map(|f| f.mism).collect();
    let mut backptrs: Vec<Vec<usize>> = Vec::with_capacity(n - 1);

    for i in 1..n {
        let prev = &feat_lists[i - 1];
        let curr = &feat_lists[i];
        let k0 = prev.len();
        let k1 = curr.len();

        let mut next_dp = vec![0.0f64; k1];
        let mut bp = vec![0usize; k1];

        for c1 in 0..k1 {
            let b = curr[c1];
            let mut best_cost = f64::INFINITY;
            let mut best_prev = 0usize;

            for c0 in 0..k0 {
                let a = prev[c0];
                let dist = (a.cx - b.cx).hypot(a.cy - b.cy);
                let c_pos = lam_pos * dist.min(pos_cap) / pos_cap;

                let mut da = (a.ang - b.ang).abs().rem_euclid(360.0);
                if da > 180.0 {
                    da = 360.0 - da;
                }
                let c_rot = lam_rot * (da / 90.0);
                let c_mir = if a.mir != b.mir { lam_mir } else { 0.0 };
                let c_pol = if a.pol != b.pol { lam_pol } else { 0.0 };

                let total = dp[c0] + c_pos + c_rot + c_mir + c_pol;
                if total < best_cost {
                    best_cost = total;
                    best_prev = c0;
                }
            }

            next_dp[c1] = best_cost + b.mism;
            bp[c1] = best_prev;
        }

        dp = next_dp;
        backptrs.push(bp);
    }

    let mut best_last = 0usize;
    let mut best_val = f64::INFINITY;
    for (idx, &v) in dp.iter().enumerate() {
        if v < best_val {
            best_val = v;
            best_last = idx;
        }
    }

    let mut chosen_idx = vec![0usize; n];
    chosen_idx[n - 1] = best_last;
    let mut cur = best_last;
    for i in (0..n - 1).rev() {
        cur = backptrs[i][cur];
        chosen_idx[i] = cur;
    }

    let path = (0..n)
        .map(|i| PathEntry {
            frame: matches[i].frame,
            choice: cand_lists[i][chosen_idx[i]].clone(),
        })
        .collect();
    Ok(path)
}

fn write_atomic_json<T: Serialize>(out_path: &Path, val: &T) -> Result<()> {
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let tmp_path = {
        let mut os = out_path.as_os_str().to_os_string();
        os.push(".tmp");
        PathBuf::from(os)
    };
    std::fs::write(&tmp_path, serde_json::to_string(val)?)?;
    std::fs::rename(&tmp_path, out_path)?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn run_smooth(
    matches_path: PathBuf,
    out_path: PathBuf,
    lam_pol: f64,
    lam_pos: f64,
    pos_cap: f64,
    lam_rot: f64,
    lam_mir: f64,
) -> Result<()> {
    let t0 = Instant::now();
    let raw = std::fs::read_to_string(&matches_path)
        .with_context(|| format!("failed to read {}", matches_path.display()))?;
    let matches: Vec<MatchEntry> = serde_json::from_str(&raw)?;

    let ind_choices: Vec<CandChoice> = matches.iter().map(independent_best).collect();
    let ind_m = compute_metrics(&ind_choices)?;

    let path = viterbi_smooth(&matches, lam_pol, lam_pos, pos_cap, lam_rot, lam_mir)?;
    let sm_choices: Vec<CandChoice> = path.iter().map(|p| p.choice.clone()).collect();
    let sm_m = compute_metrics(&sm_choices)?;

    write_atomic_json(&out_path, &path)?;

    println!(
        "Params: lam_pol={lam_pol}, lam_pos={lam_pos} (cap={pos_cap}), lam_rot={lam_rot}, lam_mir={lam_mir} | N={} ({:.3} s)",
        matches.len(),
        t0.elapsed().as_secs_f64()
    );
    println!(
        "  Independent best: med={:.2}%, p90={:.2}%, pol_flips={}, pos>24={}, rot>15={}, mir_flips={}",
        ind_m.median_pct,
        ind_m.p90_pct,
        ind_m.pol_flips,
        ind_m.pos_jumps_gt24,
        ind_m.rot_jumps_gt15,
        ind_m.mir_flips
    );
    println!(
        "  Smoothed path:    med={:.2}%, p90={:.2}%, pol_flips={}, pos>24={}, rot>15={}, mir_flips={}",
        sm_m.median_pct,
        sm_m.p90_pct,
        sm_m.pol_flips,
        sm_m.pos_jumps_gt24,
        sm_m.rot_jumps_gt15,
        sm_m.mir_flips
    );
    Ok(())
}

/// Merge chunked JSON arrays sorted by `frame`, rejecting duplicates and (unless
/// `allow_partial` is set) rejecting gaps in `0..=max_frame`.
pub fn merge_chunks(chunk_paths: &[PathBuf], allow_partial: bool) -> Result<Vec<Value>> {
    let mut merged: Vec<(u64, Value)> = Vec::new();
    for p in chunk_paths {
        let raw = std::fs::read_to_string(p)
            .with_context(|| format!("failed to read chunk {}", p.display()))?;
        let val: Value = serde_json::from_str(&raw)?;
        let arr = val
            .as_array()
            .with_context(|| format!("{}: expected JSON array", p.display()))?;
        for item in arr {
            let fr = item
                .get("frame")
                .and_then(|v| v.as_u64())
                .with_context(|| format!("{}: entry missing integer 'frame'", p.display()))?;
            merged.push((fr, item.clone()));
        }
    }

    merged.sort_by_key(|(fr, _)| *fr);

    let mut counts: BTreeMap<u64, usize> = BTreeMap::new();
    for &(fr, _) in &merged {
        *counts.entry(fr).or_insert(0) += 1;
    }
    let dups: Vec<u64> = counts
        .iter()
        .filter_map(|(&fr, &cnt)| (cnt > 1).then_some(fr))
        .collect();

    let mut gaps: Vec<u64> = Vec::new();
    if !allow_partial {
        ensure!(!merged.is_empty(), "no matches found across input chunks");
        let max_fr = merged.last().unwrap().0;
        let present: HashSet<u64> = merged.iter().map(|(fr, _)| *fr).collect();
        for fr in 0..=max_fr {
            if !present.contains(&fr) {
                gaps.push(fr);
            }
        }
    }

    let mut errs = Vec::new();
    if !dups.is_empty() {
        let sample: Vec<u64> = dups.iter().copied().take(20).collect();
        let extra = if dups.len() > 20 {
            format!(" ... (+{} more)", dups.len() - 20)
        } else {
            String::new()
        };
        errs.push(format!("duplicate frames ({}): {:?}{}", dups.len(), sample, extra));
    }
    if !gaps.is_empty() {
        let max_fr = merged.last().unwrap().0;
        let sample: Vec<u64> = gaps.iter().copied().take(20).collect();
        let extra = if gaps.len() > 20 {
            format!(" ... (+{} more)", gaps.len() - 20)
        } else {
            String::new()
        };
        errs.push(format!(
            "missing frames / gaps in 0..{} ({}): {:?}{}",
            max_fr,
            gaps.len(),
            sample,
            extra
        ));
    }

    if !errs.is_empty() {
        bail!("{}", errs.join("; "));
    }

    Ok(merged.into_iter().map(|(_, v)| v).collect())
}

pub fn run_merge(out_path: PathBuf, chunks: Vec<PathBuf>, allow_partial: bool) -> Result<()> {
    ensure!(!chunks.is_empty(), "at least one input chunk is required");
    let merged = merge_chunks(&chunks, allow_partial)?;
    write_atomic_json(&out_path, &merged)?;
    println!(
        "Merged {} frames from {} chunk(s) -> {}",
        merged.len(),
        chunks.len(),
        out_path.display()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "badapple_mc_{name}_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn test_merge_contiguous_out_of_order() {
        let dir = temp_dir("merge_ok");
        let c1 = dir.join("c1.json");
        let c2 = dir.join("c2.json");
        std::fs::write(&c1, r#"[{"frame":2},{"frame":0}]"#).unwrap();
        std::fs::write(&c2, r#"[{"frame":1},{"frame":3}]"#).unwrap();

        let res = merge_chunks(&[c2, c1], false).unwrap();
        let frames: Vec<u64> = res.iter().map(|v| v["frame"].as_u64().unwrap()).collect();
        assert_eq!(frames, vec![0, 1, 2, 3]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_merge_rejects_duplicates() {
        let dir = temp_dir("merge_dup");
        let c1 = dir.join("c1.json");
        let c2 = dir.join("c2.json");
        std::fs::write(&c1, r#"[{"frame":0},{"frame":1}]"#).unwrap();
        std::fs::write(&c2, r#"[{"frame":1},{"frame":2}]"#).unwrap();

        for allow_partial in [false, true] {
            let err = merge_chunks(&[c1.clone(), c2.clone()], allow_partial).unwrap_err();
            assert!(err.to_string().contains("duplicate"));
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_merge_rejects_gaps_when_strict_and_allows_partial() {
        let dir = temp_dir("merge_gap");
        let c = dir.join("c_gap.json");
        std::fs::write(&c, r#"[{"frame":0},{"frame":2}]"#).unwrap();

        let err = merge_chunks(&[c.clone()], false).unwrap_err();
        assert!(err.to_string().contains("gaps"));

        let res = merge_chunks(&[c], true).unwrap();
        let frames: Vec<u64> = res.iter().map(|v| v["frame"].as_u64().unwrap()).collect();
        assert_eq!(frames, vec![0, 2]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_match_to_render_query_sym_and_theta() {
        // Unrotated R0 at (0,0) on 2048 map (half_map=1024): cx=(31.5-1024)*4, cz=(23.5-1024)*4
        let (cx, cz, ang, mir) = match_to_render_query("R0", 0.0, 0, 0, 1024.0).unwrap();
        assert!((cx - (31.5 - 1024.0) * 4.0).abs() < 1e-9);
        assert!((cz - (23.5 - 1024.0) * 4.0).abs() < 1e-9);
        assert!((ang - 0.0).abs() < 1e-9);
        assert_eq!(mir, 0);

        // Non-mirrored subtracts theta: R90 (base 270) - 15 = 255
        let (_, _, ang_r, mir_r) = match_to_render_query("R90", 15.0, 10, 20, 1024.0).unwrap();
        assert!((ang_r - 255.0).abs() < 1e-9);
        assert_eq!(mir_r, 0);

        // Mirrored adds theta: M90 (base 270) + 75 = 345
        let (_, _, ang_m, mir_m) = match_to_render_query("M90", 75.0, 10, 20, 1024.0).unwrap();
        assert!((ang_m - 345.0).abs() < 1e-9);
        assert_eq!(mir_m, 1);
    }

    /// Reference values produced by the original Python `match_to_render_query`
    /// (x = 1000, y = 1300, half_map = 1024) for every symmetry at several angles.
    #[test]
    fn test_match_to_render_query_matches_python_reference() {
        let table: &[(&str, f64, f64, f64, f64, i32)] = &[
        ("M0", 0.0, 30.0, 1198.0, 0.0, 1),
        ("M0", 15.0, 56.0, 1232.0, 15.0, 1),
        ("M0", 30.0, 66.0, 1254.0, 30.0, 1),
        ("M0", 45.0, 66.0, 1266.0, 45.0, 1),
        ("M0", 75.0, 32.0, 1256.0, 75.0, 1),
        ("M180", 0.0, 30.0, 1198.0, 180.0, 1),
        ("M180", 15.0, 56.0, 1232.0, 195.0, 1),
        ("M180", 30.0, 66.0, 1254.0, 210.0, 1),
        ("M180", 45.0, 66.0, 1266.0, 225.0, 1),
        ("M180", 75.0, 32.0, 1256.0, 255.0, 1),
        ("M270", 0.0, -2.0, 1230.0, 90.0, 1),
        ("M270", 15.0, 32.0, 1256.0, 105.0, 1),
        ("M270", 30.0, 54.0, 1266.0, 120.0, 1),
        ("M270", 45.0, 66.0, 1266.0, 135.0, 1),
        ("M270", 75.0, 56.0, 1232.0, 165.0, 1),
        ("M90", 0.0, -2.0, 1230.0, 270.0, 1),
        ("M90", 15.0, 32.0, 1256.0, 285.0, 1),
        ("M90", 30.0, 54.0, 1266.0, 300.0, 1),
        ("M90", 45.0, 66.0, 1266.0, 315.0, 1),
        ("M90", 75.0, 56.0, 1232.0, 345.0, 1),
        ("R0", 0.0, 30.0, 1198.0, 0.0, 0),
        ("R0", 15.0, 56.0, 1232.0, 345.0, 0),
        ("R0", 30.0, 66.0, 1254.0, 330.0, 0),
        ("R0", 45.0, 66.0, 1266.0, 315.0, 0),
        ("R0", 75.0, 32.0, 1256.0, 285.0, 0),
        ("R180", 0.0, 30.0, 1198.0, 180.0, 0),
        ("R180", 15.0, 56.0, 1232.0, 165.0, 0),
        ("R180", 30.0, 66.0, 1254.0, 150.0, 0),
        ("R180", 45.0, 66.0, 1266.0, 135.0, 0),
        ("R180", 75.0, 32.0, 1256.0, 105.0, 0),
        ("R270", 0.0, -2.0, 1230.0, 90.0, 0),
        ("R270", 15.0, 32.0, 1256.0, 75.0, 0),
        ("R270", 30.0, 54.0, 1266.0, 60.0, 0),
        ("R270", 45.0, 66.0, 1266.0, 45.0, 0),
        ("R270", 75.0, 56.0, 1232.0, 15.0, 0),
        ("R90", 0.0, -2.0, 1230.0, 270.0, 0),
        ("R90", 15.0, 32.0, 1256.0, 255.0, 0),
        ("R90", 30.0, 54.0, 1266.0, 240.0, 0),
        ("R90", 45.0, 66.0, 1266.0, 225.0, 0),
        ("R90", 75.0, 56.0, 1232.0, 195.0, 0),
        ];
        assert_eq!(table.len(), 40);
        for &(sym, theta, cx0, cz0, ang0, mir0) in table {
            let (cx, cz, ang, mir) = match_to_render_query(sym, theta, 1300, 1000, 1024.0).unwrap();
            assert!((cx - cx0).abs() < 1e-9, "{sym} {theta}: cx {cx} vs {cx0}");
            assert!((cz - cz0).abs() < 1e-9, "{sym} {theta}: cz {cz} vs {cz0}");
            assert!((ang - ang0).abs() < 1e-9, "{sym} {theta}: ang {ang} vs {ang0}");
            assert_eq!(mir, mir0, "{sym} {theta}: mirror");
        }
    }
}
