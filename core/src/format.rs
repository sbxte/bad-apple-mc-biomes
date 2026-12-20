//! JSON record types written by the matchers and read by `smooth` and `render`.
//!
//! A match position `(y, x)` is the top-left map cell of the (possibly rotated) window;
//! `sym` is a `rotate::Sym8` label such as `"R90"`, and `theta_deg` is the extra
//! in-plane angle of a masked sweep (absent, i.e. 0, for the sym8-only matchers).

use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};

/// Best match of one polarity from the SVD matcher (sym8 only, no extra angle).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Choice {
    pub mism_pct: f64,
    pub sym: String,
    pub y: usize,
    pub x: usize,
}

/// Best match of one polarity, possibly at an extra sweep angle.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RotChoice {
    pub mism_pct: f64,
    #[serde(default)]
    pub theta_deg: f64,
    pub sym: String,
    pub y: usize,
    pub x: usize,
}

impl RotChoice {
    pub fn with_pol(&self, pol: i32) -> Cand {
        Cand {
            mism_pct: self.mism_pct,
            theta_deg: self.theta_deg,
            sym: self.sym.clone(),
            pol,
            y: self.y,
            x: self.x,
        }
    }
}

/// One candidate match: polarity `pol` is +1 (frame as is) or -1 (color-inverted).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Cand {
    pub mism_pct: f64,
    #[serde(default)]
    pub theta_deg: f64,
    pub sym: String,
    pub pol: i32,
    pub y: usize,
    pub x: usize,
}

impl Cand {
    /// Same placement (polarity, symmetry, angle and position), ignoring the score.
    pub fn same_placement(&self, other: &Cand) -> bool {
        self.pol == other.pol
            && self.y == other.y
            && self.x == other.x
            && self.sym == other.sym
            && (self.theta_deg - other.theta_deg).abs() < 1e-9
    }
}

/// Per-frame result: the best match of each polarity, plus (from `sweep-video`) the
/// top candidate pool that `smooth` chooses from.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FrameMatch<C = RotChoice> {
    pub frame: usize,
    pub pos: C,
    pub neg: C,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cands: Vec<Cand>,
}

impl FrameMatch<RotChoice> {
    /// The lower-mismatch polarity, as a candidate (ties go to +1).
    pub fn best(&self) -> Cand {
        if self.pos.mism_pct <= self.neg.mism_pct {
            self.pos.with_pol(1)
        } else {
            self.neg.with_pol(-1)
        }
    }

    /// The candidate pool, or the two per-polarity bests when no pool was stored.
    pub fn candidates(&self) -> Vec<Cand> {
        if self.cands.is_empty() {
            vec![self.pos.with_pol(1), self.neg.with_pol(-1)]
        } else {
            self.cands.clone()
        }
    }
}

/// Best match of one tile `(r, c)` of a frame split into a grid.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TileMatch<C = RotChoice> {
    pub r: usize,
    pub c: usize,
    pub pos: C,
    pub neg: C,
}

/// Per-frame result of the split (mosaic) matcher; `split` is `[rows, cols]`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SplitFrameMatch<C = RotChoice> {
    pub frame: usize,
    pub split: [usize; 2],
    pub tiles: Vec<TileMatch<C>>,
}

/// Best match of a frame over both polarities, from the `sweep` subset study.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SweepBest {
    pub frame: usize,
    pub mism_pct: f64,
    pub theta_deg: f64,
    pub sym: String,
    pub pol: i32,
    pub y: usize,
    pub x: usize,
}

/// One frame of a smoothed path: the candidate chosen for it.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PathEntry {
    pub frame: usize,
    pub choice: Cand,
}

/// Read a JSON file into `T`.
pub fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T> {
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("failed to read {}", path.display()))?;
    serde_json::from_str(&raw).with_context(|| format!("failed to parse {}", path.display()))
}

/// Merge chunked JSON arrays sorted by `frame`, rejecting duplicates and (unless
/// `allow_partial` is set) rejecting gaps in `0..=max_frame`.
pub fn merge_chunks(chunk_paths: &[PathBuf], allow_partial: bool) -> Result<Vec<Value>> {
    let mut merged: Vec<(u64, Value)> = Vec::new();
    for p in chunk_paths {
        let val: Value = read_json(p)?;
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
        gaps.extend((0..=max_fr).filter(|fr| !present.contains(fr)));
    }

    let sample = |v: &[u64]| {
        let head: Vec<u64> = v.iter().copied().take(20).collect();
        let extra = if v.len() > 20 {
            format!(" ... (+{} more)", v.len() - 20)
        } else {
            String::new()
        };
        format!("{head:?}{extra}")
    };
    let mut errs = Vec::new();
    if !dups.is_empty() {
        errs.push(format!(
            "duplicate frames ({}): {}",
            dups.len(),
            sample(&dups)
        ));
    }
    if !gaps.is_empty() {
        let max_fr = merged.last().unwrap().0;
        errs.push(format!(
            "missing frames / gaps in 0..{max_fr} ({}): {}",
            gaps.len(),
            sample(&gaps)
        ));
    }
    if !errs.is_empty() {
        bail!("{}", errs.join("; "));
    }

    Ok(merged.into_iter().map(|(_, v)| v).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("badapple_mc_{name}_{}", std::process::id()));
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

        let err = merge_chunks(std::slice::from_ref(&c), false).unwrap_err();
        assert!(err.to_string().contains("gaps"));

        let res = merge_chunks(&[c], true).unwrap();
        let frames: Vec<u64> = res.iter().map(|v| v["frame"].as_u64().unwrap()).collect();
        assert_eq!(frames, vec![0, 2]);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
