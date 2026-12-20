//! Temporal smoothing of per-frame matches with Viterbi dynamic programming.
//!
//! [`viterbi_smooth`] picks one candidate per frame jointly over polarity, mirror,
//! rotation and position; [`viterbi_polarity`] only chooses each frame's polarity.

use crate::format::{Cand, FrameMatch, PathEntry};
use crate::stats::{median, percentile_linear};
use crate::world::{BLOCKS_PER_CELL, match_to_render_query};
use anyhow::{Result, ensure};

/// Placement of a candidate in a common frame: window center in map cells, lattice
/// angle in degrees, mirror and polarity.
#[derive(Debug, Clone, Copy)]
struct CandFeat {
    cx: f64,
    cy: f64,
    ang: f64,
    mir: bool,
    pol: i32,
    mism: f64,
}

fn cand_feat(c: &Cand) -> Result<CandFeat> {
    let (cx_blk, cz_blk, ang, mir) = match_to_render_query(&c.sym, c.theta_deg, c.y, c.x, 0.0)?;
    Ok(CandFeat {
        cx: cx_blk / BLOCKS_PER_CELL,
        cy: cz_blk / BLOCKS_PER_CELL,
        ang,
        mir,
        pol: c.pol,
        mism: c.mism_pct,
    })
}

/// Smallest absolute difference between two angles, in degrees (0..=180).
fn angle_dist(a: f64, b: f64) -> f64 {
    let da = (a - b).abs().rem_euclid(360.0);
    if da > 180.0 { 360.0 - da } else { da }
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

/// Mismatch statistics and frame-to-frame jump counts of a chosen sequence.
pub fn compute_metrics(choices: &[Cand]) -> Result<SmoothMetrics> {
    let feats: Vec<CandFeat> = choices.iter().map(cand_feat).collect::<Result<_>>()?;
    let misms: Vec<f64> = feats.iter().map(|f| f.mism).collect();

    let mut m = SmoothMetrics {
        median_pct: median(misms.clone()),
        p90_pct: percentile_linear(misms, 90.0),
        pol_flips: 0,
        pos_jumps_gt24: 0,
        rot_jumps_gt15: 0,
        mir_flips: 0,
    };
    for w in feats.windows(2) {
        let (a, b) = (w[0], w[1]);
        m.pol_flips += (b.pol != a.pol) as usize;
        m.pos_jumps_gt24 += ((b.cx - a.cx).hypot(b.cy - a.cy) > 24.0) as usize;
        m.rot_jumps_gt15 += (angle_dist(b.ang, a.ang) > 15.0) as usize;
        m.mir_flips += (b.mir != a.mir) as usize;
    }
    Ok(m)
}

/// Joint Viterbi over each frame's candidates. A path costs the sum of the chosen
/// mismatches (pp) plus, between consecutive frames, `lam_pos * min(dist, pos_cap) / pos_cap`
/// (dist in map cells), `lam_rot * dangle / 90`, `lam_mir` per mirror flip and
/// `lam_pol` per polarity flip. Returns the minimum-cost path.
pub fn viterbi_smooth(
    matches: &[FrameMatch],
    lam_pol: f64,
    lam_pos: f64,
    pos_cap: f64,
    lam_rot: f64,
    lam_mir: f64,
) -> Result<Vec<PathEntry>> {
    ensure!(!matches.is_empty(), "matches list is empty");
    let n = matches.len();
    let cand_lists: Vec<Vec<Cand>> = matches.iter().map(FrameMatch::candidates).collect();
    let feat_lists: Vec<Vec<CandFeat>> = cand_lists
        .iter()
        .map(|cl| cl.iter().map(cand_feat).collect::<Result<Vec<_>>>())
        .collect::<Result<Vec<_>>>()?;

    let mut dp: Vec<f64> = feat_lists[0].iter().map(|f| f.mism).collect();
    let mut backptrs: Vec<Vec<usize>> = Vec::with_capacity(n - 1);

    for i in 1..n {
        let prev = &feat_lists[i - 1];
        let curr = &feat_lists[i];
        let mut next_dp = vec![0.0f64; curr.len()];
        let mut bp = vec![0usize; curr.len()];

        for (c1, b) in curr.iter().enumerate() {
            let mut best_cost = f64::INFINITY;
            let mut best_prev = 0usize;

            for (c0, a) in prev.iter().enumerate() {
                let dist = (a.cx - b.cx).hypot(a.cy - b.cy);
                let c_pos = lam_pos * dist.min(pos_cap) / pos_cap;
                let c_rot = lam_rot * (angle_dist(a.ang, b.ang) / 90.0);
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

    Ok((0..n)
        .map(|i| PathEntry {
            frame: matches[i].frame,
            choice: cand_lists[i][chosen_idx[i]].clone(),
        })
        .collect())
}

/// Result of [`viterbi_polarity`], with before/after statistics for the report.
#[derive(Debug, Clone)]
pub struct PolarityPath {
    /// +1 or -1 per frame.
    pub pols: Vec<i32>,
    pub raw_flips: usize,
    pub flips: usize,
    pub raw_median_pct: f64,
    pub median_pct: f64,
}

/// Two-state Viterbi over polarity alone: minimize the total mismatch (pp) of
/// `(pos, neg)` per frame plus `switch_penalty` per polarity flip.
pub fn viterbi_polarity(pos_neg_costs: &[(f64, f64)], switch_penalty: f64) -> PolarityPath {
    let n = pos_neg_costs.len();
    let mut dp = vec![[0.0f64; 2]; n];
    let mut back = vec![[0usize; 2]; n];

    dp[0] = [pos_neg_costs[0].0, pos_neg_costs[0].1];
    for i in 1..n {
        let costs = [pos_neg_costs[i].0, pos_neg_costs[i].1];
        for s in 0..2 {
            let stay = dp[i - 1][s];
            let swap = dp[i - 1][1 - s] + switch_penalty;
            if stay <= swap {
                dp[i][s] = stay + costs[s];
                back[i][s] = s;
            } else {
                dp[i][s] = swap + costs[s];
                back[i][s] = 1 - s;
            }
        }
    }

    let mut state = vec![0usize; n];
    state[n - 1] = if dp[n - 1][0] <= dp[n - 1][1] { 0 } else { 1 };
    for i in (0..n - 1).rev() {
        state[i] = back[i + 1][state[i + 1]];
    }

    let raw: Vec<usize> = pos_neg_costs
        .iter()
        .map(|&(p, ng)| (p > ng) as usize)
        .collect();
    let flips = |s: &[usize]| s.windows(2).filter(|w| w[0] != w[1]).count();
    let pick = |i: usize, s: usize| {
        if s == 0 {
            pos_neg_costs[i].0
        } else {
            pos_neg_costs[i].1
        }
    };

    PolarityPath {
        raw_flips: flips(&raw),
        flips: flips(&state),
        raw_median_pct: median((0..n).map(|i| pick(i, raw[i])).collect()),
        median_pct: median((0..n).map(|i| pick(i, state[i])).collect()),
        pols: state.iter().map(|&s| if s == 0 { 1 } else { -1 }).collect(),
    }
}
