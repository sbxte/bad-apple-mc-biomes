# Local patch of cubiomes-sys 0.1.3

This is the crates.io release of `cubiomes-sys` 0.1.3 (MIT, by Ville Kujala,
https://github.com/villevilli/cubiomes-rs), used through `[patch.crates-io]` in the
workspace `Cargo.toml`. The bundled cubiomes C source in `cubiomes/` is unchanged.

Changes:

1. `Cargo.toml`: build dependency `bindgen` raised from 0.71 to 0.73. Version 0.71
   emits empty placeholder structs under clang >= 23, so the crate fails to compile.
2. `src/lib.rs`: allow `suspicious_runtime_symbol_definitions`. Under clang 23,
   bindgen 0.73 types `size_t` in a few libc declarations (`malloc`, `realloc`, ...)
   as an opaque 8-byte array. Those declarations are unused; every cubiomes function
   keeps `usize`.

The crate's own `Cargo.lock` was removed (the workspace lock file applies).
