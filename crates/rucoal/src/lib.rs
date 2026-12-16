//! RUst COllision Avoidance Library (RUCOAL): collision detection and distance computation.
//!
//! All lengths are in metres.

/// Implements `Serialize` and `Deserialize` for `$ty`, which derives them with
/// `serde(remote = "Self")`. Deserializing rejects a value `$check` finds inconsistent,
/// such as an index past the end of the array it indexes, so loaded data never makes a
/// later query read out of bounds.
#[cfg(feature = "serde")]
macro_rules! serde_checked {
    ($ty:ident $(<$g:ident $(: $bound:path)?>)?, $check:ident) => {
        impl$(<$g: serde::Serialize>)? serde::Serialize for $ty$(<$g>)? {
            fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
                Self::serialize(self, s)
            }
        }

        impl<'de $(, $g: serde::Deserialize<'de> $(+ $bound)?)?> serde::Deserialize<'de>
            for $ty$(<$g>)?
        {
            fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
                let value = Self::deserialize(d)?;
                value.$check().map_err(serde::de::Error::custom)?;
                Ok(value)
            }
        }
    };
}

pub mod broadphase;
pub mod bv;
pub mod bvh;
pub mod collision;
pub mod hfield;
pub mod math;
pub mod mesh_loader;
pub mod narrowphase;
pub mod octomap;
pub mod octree;
pub mod shape;
pub mod traversal;

use std::fmt;

use collision::NodeType;

/// Error of a query or a geometry operation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    /// An argument is out of its valid range; the message says which and why.
    InvalidArgument(&'static str),
    /// No query of kind `query` (`"Collision"` or `"Distance"`) exists between the two
    /// node types; an invalid argument like [`Error::InvalidArgument`].
    UnsupportedPair {
        /// `"Collision"` or `"Distance"`.
        query: &'static str,
        /// Node type of the first geometry.
        node_type1: NodeType,
        /// Node type of the second geometry.
        node_type2: NodeType,
    },
    /// No contact patch query exists between the two node types; an invalid argument like
    /// [`Error::InvalidArgument`].
    UnsupportedContactPatchPair {
        /// Start of the message: `"Contact patch computation"`, or `"Computing contact
        /// patches"` for a shape before a mesh or height field.
        lead: &'static str,
        /// Node type of the first geometry.
        node_type1: NodeType,
        /// Node type of the second geometry.
        node_type2: NodeType,
    },
    /// The operation is not available for this data or state, such as a bounding volume
    /// other than an axis-aligned box around a shape with a swept-sphere radius, or the
    /// bounding-volume GJK guess before the local boxes are computed.
    Runtime(&'static str),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidArgument(msg) | Self::Runtime(msg) => f.write_str(msg),
            Self::UnsupportedPair {
                query,
                node_type1,
                node_type2,
            } => write!(
                f,
                "{query} function between node type {} and node type {} is not yet supported.",
                node_type1.name(),
                node_type2.name()
            ),
            Self::UnsupportedContactPatchPair {
                lead,
                node_type1,
                node_type2,
            } => write!(
                f,
                "{lead} between node type {} and node type {} is not yet supported.",
                node_type1.name(),
                node_type2.name()
            ),
        }
    }
}

impl std::error::Error for Error {}

// Compiles and runs the README examples as doc tests.
#[cfg(doctest)]
#[doc = include_str!("../../../README.md")]
struct ReadmeDoctests;
