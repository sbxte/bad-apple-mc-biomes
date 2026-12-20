//! The vanilla Minecraft world, through the `cubiomes` generator: biome maps for
//! matching, true-sample rendering of a rotated window, and the conversion from a
//! match on the map to world block coordinates.

use anyhow::{Result, bail, ensure};
use cubiomes::enums::{Dimension, MCVersion};
use cubiomes::generator::{Cache, Generator, GeneratorFlags, Range, Scale};
use ndarray::Array2;
use rayon::prelude::*;

/// Sea level in blocks (used for block-scale queries).
pub const SEA_LEVEL_BLOCK_Y: i32 = 60;
/// Sea level in 1:4 vertical units (used for every map scale of 1:4 and coarser).
pub const SEA_LEVEL_QUAD_Y: i32 = 15;
/// Blocks per map cell at the 1:4 scale the matcher's maps use.
pub const BLOCKS_PER_CELL: f64 = 4.0;

/// Overworld of one seed in the newest Minecraft version cubiomes supports (1.21).
pub struct World {
    generator: Generator,
}

/// One true-sample rendering request: an `out_w x out_h` pixel lattice centered on
/// block `(cx, cz)`, `scale` blocks per pixel, rotated by `angle_deg`, and mirrored
/// along its width axis first when `mirror` is set.
#[derive(Debug, Clone, Copy)]
pub struct SampleQuery {
    pub cx: f64,
    pub cz: f64,
    pub angle_deg: f64,
    pub scale: f64,
    pub mirror: bool,
}

impl World {
    pub fn new(seed: i64) -> Self {
        Self {
            generator: Generator::new(
                MCVersion::MC_NEWEST,
                seed,
                Dimension::DIM_OVERWORLD,
                GeneratorFlags::empty(),
            ),
        }
    }

    /// Biome ID at block `(x, z)` at sea level, with block-level border jitter
    /// (0 if cubiomes reports no biome).
    #[inline]
    pub fn biome_at_block(&self, x: i32, z: i32) -> u8 {
        match self.generator.get_biome_at(x, SEA_LEVEL_BLOCK_Y, z) {
            Ok(id) => id as i32 as u8,
            Err(_) => 0,
        }
    }

    /// Biome IDs of the `size_x x size_z` cell grid whose top-left cell is `(x0, z0)`,
    /// at `scale` blocks per cell (4, 16 or 64) and sea level. Rows are z, columns x.
    pub fn gen_map(
        &self,
        x0: i32,
        z0: i32,
        size_x: u32,
        size_z: u32,
        scale: u32,
    ) -> Result<Array2<u8>> {
        let scale = match scale {
            4 => Scale::Quad,
            16 => Scale::Chunk,
            64 => Scale::QuadChunk,
            other => bail!("unsupported map scale 1:{other} (use 4, 16 or 64)"),
        };
        ensure!(size_x > 0 && size_z > 0, "map size must be positive");

        const STRIP: u32 = 128;
        let strips: Vec<u32> = (0..size_z).step_by(STRIP as usize).collect();
        let rows: Vec<Vec<u8>> = strips
            .par_iter()
            .map(|&dz| -> Result<Vec<u8>> {
                let sz = STRIP.min(size_z - dz);
                let range = Range {
                    scale,
                    x: x0,
                    z: z0 + dz as i32,
                    size_x,
                    size_z: sz,
                    y: SEA_LEVEL_QUAD_Y,
                    size_y: 1,
                };
                let cache = Cache::new(&self.generator, range)
                    .map_err(|e| anyhow::anyhow!("cubiomes genBiomes failed: {e:?}"))?;
                let n = (size_x * sz) as usize;
                Ok(cache.as_vec()[..n].iter().map(|&id| id as u8).collect())
            })
            .collect::<Result<_>>()?;

        Ok(Array2::from_shape_vec(
            (size_z as usize, size_x as usize),
            rows.concat(),
        )?)
    }

    /// Render one query into `out` (`out_w * out_h` biome IDs, row-major).
    /// Pixel `(u, v)` samples block `round(center + scale * R(angle) * (u, v))`,
    /// with `(u, v)` measured from the lattice center.
    pub fn sample_rotated(&self, q: &SampleQuery, out_w: usize, out_h: usize, out: &mut [u8]) {
        assert_eq!(out.len(), out_w * out_h, "output buffer has the wrong size");
        let rad = q.angle_deg * (std::f64::consts::PI / 180.0);
        let (ca, sa) = (rad.cos(), rad.sin());
        let half_x = (out_w as f64 - 1.0) * 0.5;
        let half_z = (out_h as f64 - 1.0) * 0.5;

        out.par_chunks_mut(out_w).enumerate().for_each(|(v, row)| {
            let dv = (v as f64 - half_z) * q.scale;
            for (u, px) in row.iter_mut().enumerate() {
                let mut du = (u as f64 - half_x) * q.scale;
                if q.mirror {
                    du = -du;
                }
                let wx = (q.cx + ca * du - sa * dv).round() as i32;
                let wz = (q.cz + sa * du + ca * dv).round() as i32;
                *px = self.biome_at_block(wx, wz);
            }
        });
    }
}

/// Map a Sym8 label to `(base_angle_deg at theta = 0, mirror, swapped_hw)`.
/// `rot90_ccw(k)` in `rotate::apply_sym` sends (r, c) to (w-1-c, r), so sampling the inverse
/// in world coordinates uses -90k degrees (R90 -> 270, R270 -> 90); the `M*` labels mirror first.
#[inline]
pub fn sym_info(sym: &str) -> Result<(f64, bool, bool)> {
    match sym {
        "R0" => Ok((0.0, false, false)),
        "R90" => Ok((270.0, false, true)),
        "R180" => Ok((180.0, false, false)),
        "R270" => Ok((90.0, false, true)),
        "M0" => Ok((0.0, true, false)),
        "M90" => Ok((270.0, true, true)),
        "M180" => Ok((180.0, true, false)),
        "M270" => Ok((90.0, true, true)),
        other => bail!("unknown sym8 label: {other}"),
    }
}

/// Convert a match (symmetry, extra angle, window corner `(y, x)` in map cells) to the
/// rendering query that reproduces it: the world-block center of the (rotated) window
/// and the sampling-lattice angle (`-90k - theta`, or `-90k + theta` with a mirror).
/// `half_map` is half the map width in cells (cell `half_map` sits at block 0).
pub fn match_to_render_query(
    sym: &str,
    theta_deg: f64,
    y: usize,
    x: usize,
    half_map: f64,
) -> Result<(f64, f64, f64, bool)> {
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
    let cx = (x as f64 + (wr - 1.0) / 2.0 - half_map) * BLOCKS_PER_CELL;
    let cz = (y as f64 + (hr - 1.0) / 2.0 - half_map) * BLOCKS_PER_CELL;
    let ang = if mir {
        (base_ang + theta_deg).rem_euclid(360.0)
    } else {
        (base_ang - theta_deg).rem_euclid(360.0)
    };
    Ok((cx, cz, ang, mir))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_match_to_render_query_sym_and_theta() {
        // Unrotated R0 at (0,0) on 2048 map (half_map=1024): cx=(31.5-1024)*4, cz=(23.5-1024)*4
        let (cx, cz, ang, mir) = match_to_render_query("R0", 0.0, 0, 0, 1024.0).unwrap();
        assert!((cx - (31.5 - 1024.0) * 4.0).abs() < 1e-9);
        assert!((cz - (23.5 - 1024.0) * 4.0).abs() < 1e-9);
        assert!((ang - 0.0).abs() < 1e-9);
        assert!(!mir);

        // Non-mirrored subtracts theta: R90 (base 270) - 15 = 255
        let (_, _, ang_r, mir_r) = match_to_render_query("R90", 15.0, 10, 20, 1024.0).unwrap();
        assert!((ang_r - 255.0).abs() < 1e-9);
        assert!(!mir_r);

        // Mirrored adds theta: M90 (base 270) + 75 = 345
        let (_, _, ang_m, mir_m) = match_to_render_query("M90", 75.0, 10, 20, 1024.0).unwrap();
        assert!((ang_m - 345.0).abs() < 1e-9);
        assert!(mir_m);
    }

    /// Reference values produced by the original Python `match_to_render_query`
    /// (x = 1000, y = 1300, half_map = 1024) for every symmetry at several angles.
    #[test]
    fn test_match_to_render_query_matches_python_reference() {
        let table: &[(&str, f64, f64, f64, f64, bool)] = &[
            ("M0", 0.0, 30.0, 1198.0, 0.0, true),
            ("M0", 15.0, 56.0, 1232.0, 15.0, true),
            ("M0", 30.0, 66.0, 1254.0, 30.0, true),
            ("M0", 45.0, 66.0, 1266.0, 45.0, true),
            ("M0", 75.0, 32.0, 1256.0, 75.0, true),
            ("M180", 0.0, 30.0, 1198.0, 180.0, true),
            ("M180", 15.0, 56.0, 1232.0, 195.0, true),
            ("M180", 30.0, 66.0, 1254.0, 210.0, true),
            ("M180", 45.0, 66.0, 1266.0, 225.0, true),
            ("M180", 75.0, 32.0, 1256.0, 255.0, true),
            ("M270", 0.0, -2.0, 1230.0, 90.0, true),
            ("M270", 15.0, 32.0, 1256.0, 105.0, true),
            ("M270", 30.0, 54.0, 1266.0, 120.0, true),
            ("M270", 45.0, 66.0, 1266.0, 135.0, true),
            ("M270", 75.0, 56.0, 1232.0, 165.0, true),
            ("M90", 0.0, -2.0, 1230.0, 270.0, true),
            ("M90", 15.0, 32.0, 1256.0, 285.0, true),
            ("M90", 30.0, 54.0, 1266.0, 300.0, true),
            ("M90", 45.0, 66.0, 1266.0, 315.0, true),
            ("M90", 75.0, 56.0, 1232.0, 345.0, true),
            ("R0", 0.0, 30.0, 1198.0, 0.0, false),
            ("R0", 15.0, 56.0, 1232.0, 345.0, false),
            ("R0", 30.0, 66.0, 1254.0, 330.0, false),
            ("R0", 45.0, 66.0, 1266.0, 315.0, false),
            ("R0", 75.0, 32.0, 1256.0, 285.0, false),
            ("R180", 0.0, 30.0, 1198.0, 180.0, false),
            ("R180", 15.0, 56.0, 1232.0, 165.0, false),
            ("R180", 30.0, 66.0, 1254.0, 150.0, false),
            ("R180", 45.0, 66.0, 1266.0, 135.0, false),
            ("R180", 75.0, 32.0, 1256.0, 105.0, false),
            ("R270", 0.0, -2.0, 1230.0, 90.0, false),
            ("R270", 15.0, 32.0, 1256.0, 75.0, false),
            ("R270", 30.0, 54.0, 1266.0, 60.0, false),
            ("R270", 45.0, 66.0, 1266.0, 45.0, false),
            ("R270", 75.0, 56.0, 1232.0, 15.0, false),
            ("R90", 0.0, -2.0, 1230.0, 270.0, false),
            ("R90", 15.0, 32.0, 1256.0, 255.0, false),
            ("R90", 30.0, 54.0, 1266.0, 240.0, false),
            ("R90", 45.0, 66.0, 1266.0, 225.0, false),
            ("R90", 75.0, 56.0, 1232.0, 195.0, false),
        ];
        assert_eq!(table.len(), 40);
        for &(sym, theta, cx0, cz0, ang0, mir0) in table {
            let (cx, cz, ang, mir) = match_to_render_query(sym, theta, 1300, 1000, 1024.0).unwrap();
            assert!((cx - cx0).abs() < 1e-9, "{sym} {theta}: cx {cx} vs {cx0}");
            assert!((cz - cz0).abs() < 1e-9, "{sym} {theta}: cz {cz} vs {cz0}");
            assert!(
                (ang - ang0).abs() < 1e-9,
                "{sym} {theta}: ang {ang} vs {ang0}"
            );
            assert_eq!(mir, mir0, "{sym} {theta}: mirror");
        }
    }
}
