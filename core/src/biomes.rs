//! Biome-ID tables: which IDs count as ocean, deep ocean or river for the
//! two-color splits, and the RGB colors used in the rendered video.

/// Every ocean biome (ocean, deep, frozen, cold, lukewarm and warm variants).
pub const OCEANIC_IDS: [u8; 10] = [0, 10, 24, 44, 45, 46, 47, 48, 49, 50];
pub const DEEP_OCEAN_IDS: [u8; 5] = [24, 47, 48, 49, 50];
pub const RIVER_IDS: [u8; 2] = [7, 11];

/// Colors for the biomes that appear in the seed-1 maps; any other ID is drawn gray.
pub const BIOME_COLORS: &[(u8, [u8; 3])] = &[
    (0, [0, 0, 112]),
    (1, [141, 179, 96]),
    (2, [250, 148, 24]),
    (3, [96, 96, 96]),
    (4, [5, 102, 33]),
    (5, [11, 102, 89]),
    (6, [7, 249, 178]),
    (7, [0, 0, 255]),
    (10, [112, 112, 214]),
    (11, [160, 160, 255]),
    (12, [255, 255, 255]),
    (14, [255, 0, 255]),
    (16, [250, 222, 85]),
    (21, [83, 123, 9]),
    (23, [98, 139, 23]),
    (24, [0, 0, 48]),
    (25, [162, 162, 132]),
    (26, [250, 240, 192]),
    (27, [48, 116, 68]),
    (29, [64, 81, 26]),
    (30, [49, 85, 74]),
    (32, [89, 102, 81]),
    (35, [189, 178, 95]),
    (36, [167, 157, 100]),
    (37, [217, 69, 21]),
    (38, [176, 151, 101]),
    (44, [0, 0, 172]),
    (45, [0, 0, 144]),
    (46, [32, 32, 112]),
    (48, [0, 0, 64]),
    (49, [32, 32, 56]),
    (50, [64, 64, 144]),
    (129, [181, 219, 136]),
    (132, [45, 142, 73]),
    (140, [180, 220, 220]),
    (149, [123, 163, 49]),
    (155, [88, 156, 108]),
    (160, [129, 142, 121]),
    (177, [140, 164, 96]),
    (178, [223, 236, 229]),
    (179, [218, 237, 235]),
    (180, [192, 216, 224]),
    (181, [234, 245, 245]),
    (182, [160, 160, 160]),
    (185, [247, 185, 204]),
];

/// RGB color for every biome ID (gray for IDs not in [`BIOME_COLORS`]).
pub fn color_lut() -> [[u8; 3]; 256] {
    let mut lut = [[120u8, 120, 120]; 256];
    for &(id, col) in BIOME_COLORS {
        lut[id as usize] = col;
    }
    lut
}

/// `true` for every ocean biome ID.
pub fn ocean_mask() -> [bool; 256] {
    let mut mask = [false; 256];
    for id in OCEANIC_IDS {
        mask[id as usize] = true;
    }
    mask
}
