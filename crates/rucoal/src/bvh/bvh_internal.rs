//! Build states, error codes and model types of a BVH model.

use std::fmt;

/// Stage of building a BVH model.
///
/// `Empty -> Begun -> Processed`, then either `ReplaceBegun -> Processed` or
/// `UpdateBegun -> Updated`, and so on.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum BvhBuildState {
    /// Just constructed.
    #[default]
    Empty,
    /// Adding vertices and triangles, after `begin_model`.
    Begun,
    /// Hierarchy built, ready for queries.
    Processed,
    /// Updating vertices, after `begin_update_model`.
    UpdateBegun,
    /// Hierarchy refitted to updated vertices; the previous frame is kept.
    Updated,
    /// Replacing vertices, after `begin_replace_model`.
    ReplaceBegun,
}

/// Failure of a BVH model build step; each has the reference's integer code.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BvhError {
    /// Memory for vertices or triangles could not be allocated (-1).
    ModelOutOfMemory,
    /// The build steps were called in the wrong order (-2).
    BuildOutOfSequence,
    /// The model has neither vertices nor triangles (-3).
    BuildEmptyModel,
    /// The model has no previous frame to replace or update (-4).
    BuildEmptyPreviousFrame,
    /// The model type is not supported (-5).
    UnsupportedFunction,
    /// The model update failed (-6).
    UnupdatedModel,
    /// The data is not valid, such as a different vertex count on replace (-7).
    IncorrectData,
    /// Unknown failure (-8).
    Unknown,
}

impl BvhError {
    /// The integer code; success is 0.
    #[must_use]
    pub const fn code(self) -> i32 {
        match self {
            Self::ModelOutOfMemory => -1,
            Self::BuildOutOfSequence => -2,
            Self::BuildEmptyModel => -3,
            Self::BuildEmptyPreviousFrame => -4,
            Self::UnsupportedFunction => -5,
            Self::UnupdatedModel => -6,
            Self::IncorrectData => -7,
            Self::Unknown => -8,
        }
    }
}

impl fmt::Display for BvhError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "BVH error {self:?} ({})", self.code())
    }
}

impl std::error::Error for BvhError {}

/// Result of a BVH model build step.
pub type BvhResult = Result<(), BvhError>;

/// Integer code of a build step result: 0 on success, else [`BvhError::code`].
#[must_use]
pub const fn return_code(result: BvhResult) -> i32 {
    match result {
        Ok(()) => 0,
        Err(e) => e.code(),
    }
}

/// Kind of primitives a BVH model holds.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum BvhModelType {
    /// Neither triangles nor vertices.
    #[default]
    Unknown,
    /// Triangle mesh.
    Triangles,
    /// Point cloud, a mesh without triangles.
    PointCloud,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn codes() {
        assert_eq!(return_code(Ok(())), 0);
        assert_eq!(return_code(Err(BvhError::BuildOutOfSequence)), -2);
        assert_eq!(BvhError::Unknown.code(), -8);
        assert!(BvhError::IncorrectData.to_string().contains("-7"));
    }
}
