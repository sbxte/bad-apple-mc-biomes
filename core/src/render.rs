//! Video frame compositor: an RGB24 canvas with three side-by-side panels (the
//! original frame, the matched region as black and white, and the same region in
//! biome colors) above a status bar.

use crate::biomes::{color_lut, ocean_mask};
use ab_glyph::{Font, FontRef, PxScale, ScaleFont, point};
use anyhow::{Context, Result};
use ndarray::ArrayView2;

static FONT_BYTES: &[u8] = include_bytes!("../assets/DejaVuSansMono.ttf");

const BAR_H: usize = 24;
const BAR_BG: [u8; 3] = [20, 20, 24];
const BAR_FG: [u8; 3] = [230, 230, 235];
const GRID_RGB: [u8; 3] = [160, 160, 160];

pub struct Compositor {
    font: FontRef<'static>,
    colors: [[u8; 3]; 256],
    ocean: [bool; 256],
    panel_scale: usize,
    /// Panel width and height in pixels (64 x 48 frame pixels, each `panel_scale` wide).
    pub pw: usize,
    pub ph: usize,
    pub vid_w: usize,
    pub vid_h: usize,
}

impl Compositor {
    pub fn new(panel_scale: usize) -> Result<Self> {
        let pw = 64 * panel_scale;
        let ph = 48 * panel_scale;
        Ok(Self {
            font: FontRef::try_from_slice(FONT_BYTES).context("failed to load embedded font")?,
            colors: color_lut(),
            ocean: ocean_mask(),
            panel_scale,
            pw,
            ph,
            vid_w: 3 * pw,
            vid_h: ph + BAR_H,
        })
    }

    pub fn blank(&self) -> Vec<u8> {
        vec![0u8; self.vid_h * self.vid_w * 3]
    }

    #[inline]
    fn put(&self, canvas: &mut [u8], x: usize, y: usize, rgb: [u8; 3]) {
        let off = (y * self.vid_w + x) * 3;
        canvas[off..off + 3].copy_from_slice(&rgb);
    }

    /// Left panel: the grayscale frame thresholded at 128 and upscaled.
    pub fn draw_frame(&self, canvas: &mut [u8], frame: ArrayView2<'_, u8>) {
        let s = self.panel_scale;
        for ((r, c), &g) in frame.indexed_iter() {
            let v = if g >= 128 { 255u8 } else { 0u8 };
            for dy in 0..s {
                for dx in 0..s {
                    self.put(canvas, c * s + dx, r * s + dy, [v, v, v]);
                }
            }
        }
    }

    /// Middle and right panels: a `w x h` block of biome IDs placed at `(x0, y0)` within
    /// the panel, as land/ocean (inverted when `pol < 0`) and in biome colors.
    #[allow(clippy::too_many_arguments)]
    pub fn draw_ids(
        &self,
        canvas: &mut [u8],
        ids: &[u8],
        x0: usize,
        y0: usize,
        w: usize,
        h: usize,
        pol: i32,
    ) {
        for dy in 0..h {
            for dx in 0..w {
                let id = ids[dy * w + dx] as usize;
                let land = self.ocean[id] == (pol < 0);
                let bv = if land { 255u8 } else { 0u8 };
                self.put(canvas, self.pw + x0 + dx, y0 + dy, [bv, bv, bv]);
                self.put(canvas, 2 * self.pw + x0 + dx, y0 + dy, self.colors[id]);
            }
        }
    }

    /// Gray tile boundaries over the middle and right panels for an `rows x cols` split.
    pub fn draw_grid(&self, canvas: &mut [u8], rows: usize, cols: usize) {
        let (tile_ph, tile_pw) = (self.ph / rows, self.pw / cols);
        for r in 1..rows {
            for x in self.pw..3 * self.pw {
                self.put(canvas, x, r * tile_ph, GRID_RGB);
            }
        }
        for c in 1..cols {
            for y in 0..self.ph {
                for panel_x in [self.pw, 2 * self.pw] {
                    self.put(canvas, panel_x + c * tile_pw, y, GRID_RGB);
                }
            }
        }
    }

    /// Fill the status bar and write `label` into it.
    pub fn draw_status(&self, canvas: &mut [u8], label: &str) {
        for y in self.ph..self.vid_h {
            for x in 0..self.vid_w {
                self.put(canvas, x, y, BAR_BG);
            }
        }
        self.draw_text(canvas, label, 8.0, (self.ph + 5) as f32, 12.0, BAR_FG);
    }

    /// Anti-aliased text with its top-left corner at `(start_x, start_y)`.
    fn draw_text(
        &self,
        canvas: &mut [u8],
        text: &str,
        start_x: f32,
        start_y: f32,
        px_size: f32,
        fg: [u8; 3],
    ) {
        let scale = PxScale::from(px_size);
        let scaled = self.font.as_scaled(scale);
        let baseline = start_y + scaled.ascent();
        let mut caret_x = start_x;
        let mut prev_id = None;

        for ch in text.chars() {
            let gid = self.font.glyph_id(ch);
            if let Some(prev) = prev_id {
                caret_x += scaled.kern(prev, gid);
            }
            prev_id = Some(gid);

            let glyph = gid.with_scale_and_position(scale, point(caret_x, baseline));
            if let Some(outlined) = self.font.outline_glyph(glyph) {
                let bb = outlined.px_bounds();
                outlined.draw(|gx, gy, cov| {
                    let px = bb.min.x as i32 + gx as i32;
                    let py = bb.min.y as i32 + gy as i32;
                    if px >= 0
                        && py >= 0
                        && (px as usize) < self.vid_w
                        && (py as usize) < self.vid_h
                    {
                        let a = cov.clamp(0.0, 1.0);
                        let off = (py as usize * self.vid_w + px as usize) * 3;
                        for c in 0..3 {
                            let bg_v = canvas[off + c] as f32;
                            canvas[off + c] = (bg_v * (1.0 - a) + fg[c] as f32 * a).round() as u8;
                        }
                    }
                });
            }
            caret_x += scaled.h_advance(gid);
        }
    }
}
