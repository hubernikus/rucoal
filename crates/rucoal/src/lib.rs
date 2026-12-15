//! Rust port of [coal](https://github.com/coal-library/coal), a collision detection
//! and distance computation library.
//!
//! All lengths are in metres.

pub mod broadphase;
pub mod bv;
pub mod bvh;
pub mod collision;
pub mod math;
pub mod mesh_loader;
pub mod narrowphase;
pub mod shape;
pub mod traversal;

use std::fmt;

/// Error for invalid arguments, where coal throws `std::invalid_argument`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    /// An argument is out of its valid range; the message is coal's.
    InvalidArgument(&'static str),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidArgument(msg) => f.write_str(msg),
        }
    }
}

impl std::error::Error for Error {}
