//! Raw ffi bindings to the cubiomes library.
//!
//! This crate also contains module [enums] for building enums for conviniance
#![allow(non_upper_case_globals)]
#![allow(non_camel_case_types)]
#![allow(non_snake_case)]
#![allow(improper_ctypes)]
// Local patch: bindgen 0.73 under clang 23 types size_t in libc declarations as an opaque array.
#![allow(suspicious_runtime_symbol_definitions)]
#![allow(clippy::all)]
#![allow(rustdoc::all)]

pub use num_traits;

#[macro_use]
extern crate num_derive;

include!(concat!(env!("OUT_DIR"), "/bindings.rs"));

pub mod enums;
