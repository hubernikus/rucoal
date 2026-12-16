//! Mesh loading from STL and OBJ files.
//!
//! [`load_polyhedron_from_resource`] reads a file into a [`TriangleAndVertices`]: vertices in
//! metres after scaling, and triangles indexing them. [`MeshLoader`] builds a BVH model of
//! both vectors as one sub-model.
//!
//! Files read exactly as the reference loader reads them, down to the order of vertices and
//! triangles and the rounding of every number: every face corner first becomes its own vertex,
//! polygons are split into triangles, degenerate faces, lines and points are dropped, corners
//! at the same position are joined in order of first use, and the triangles of meshes with more
//! than 12 vertices are reordered for vertex cache locality. Other file formats fail.

mod earcut;
mod fast_atof;
mod obj;
mod post_process;
mod stl;

use std::collections::BTreeMap;
use std::fmt;
use std::path::Path;
use std::sync::Arc;
use std::time::SystemTime;

use crate::bvh::AnyBvhModel;
use crate::collision::NodeType;
use crate::math::{Triangle, Vec3s};
use crate::octree::OcTree;
use post_process::{Node, Vec3f};

/// Error of mesh loading, raised as `ValueError` in Python.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    /// The file cannot be read or holds no triangles; the message names the file.
    InvalidArgument(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidArgument(msg) => f.write_str(msg),
        }
    }
}

impl std::error::Error for Error {}

/// Vertices and triangles of a loaded mesh.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TriangleAndVertices {
    /// Vertex positions in metres, scaled.
    pub vertices: Vec<Vec3s>,
    /// Triangles as indices into `vertices`.
    pub triangles: Vec<Triangle>,
}

/// Reads the scene of an STL or OBJ file, picked by its extension, and post-processes it.
fn read_scene(path: &Path) -> Result<Vec<Node>, String> {
    let name = path.display();
    if !path.exists() {
        return Err(format!("Unable to open file \"{name}\"."));
    }
    let extension = path.extension().map(|e| e.to_string_lossy().to_lowercase());
    let mut nodes = match extension.as_deref() {
        Some("stl") => stl::read(
            &name.to_string(),
            std::fs::read(path).map_err(|_| format!("Failed to open STL file {name}."))?,
        )?,
        Some("obj") => {
            obj::read(&std::fs::read(path).map_err(|_| format!("Failed to open file {name}."))?)?
        }
        _ => {
            return Err(format!(
                "No suitable reader found for the file format of file \"{name}\"."
            ));
        }
    };
    if nodes.iter().any(|n| !n.is_empty()) {
        post_process::process(&mut nodes)?;
    }
    Ok(nodes)
}

/// Applies the identity node transform in single precision like the reference loader, so
/// `-0` becomes `+0` and an infinite coordinate turns the others into NaN.
fn transform(p: Vec3f) -> Vec3f {
    let [x, y, z] = p;
    [
        1.0 * x + 0.0 * y + 0.0 * z + 0.0,
        0.0 * x + 1.0 * y + 0.0 * z + 0.0,
        0.0 * x + 0.0 * y + 1.0 * z + 0.0,
    ]
}

/// Appends the meshes of `nodes`, scaled per axis, to `tv`.
///
/// All meshes of one node index from the node's first vertex, as in the reference loader, so
/// the triangles of a node's later meshes point into its first one.
fn build_mesh(scale: &Vec3s, nodes: &[Node], tv: &mut TriangleAndVertices) {
    let mut offset = tv.vertices.len();
    for node in nodes {
        let mut count = 0;
        for mesh in node {
            tv.vertices.extend(mesh.vertices.iter().map(|&p| {
                let [x, y, z] = transform(p);
                Vec3s::new(
                    f64::from(x) * scale.x,
                    f64::from(y) * scale.y,
                    f64::from(z) * scale.z,
                )
            }));
            tv.triangles.extend(
                mesh.faces
                    .iter()
                    .map(|f| Triangle::new(offset + f[0], offset + f[1], offset + f[2])),
            );
            count += mesh.vertices.len();
        }
        offset += count;
    }
}

/// Loads the triangles of the STL or OBJ file at `path`, with vertices multiplied by `scale`
/// per axis.
///
/// # Errors
///
/// [`Error::InvalidArgument`] if the file is missing, has another format, cannot be parsed,
/// or holds no triangles.
pub fn load_polyhedron_from_resource(
    path: impl AsRef<Path>,
    scale: &Vec3s,
) -> Result<TriangleAndVertices, Error> {
    let path = path.as_ref();
    let nodes = read_scene(path).map_err(|e| {
        Error::InvalidArgument(format!(
            "Could not load resource {}\n{e}\nHint: the mesh directory may be wrong.",
            path.display()
        ))
    })?;
    if nodes.iter().all(Vec::is_empty) {
        return Err(Error::InvalidArgument(format!(
            "No meshes found in file {}",
            path.display()
        )));
    }
    let mut tv = TriangleAndVertices::default();
    build_mesh(scale, &nodes, &mut tv);
    Ok(tv)
}

/// Loads meshes for BVH models of one bounding volume type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MeshLoader {
    bv_type: NodeType,
}

impl Default for MeshLoader {
    fn default() -> Self {
        Self::new(NodeType::BvObbrss)
    }
}

impl MeshLoader {
    /// Loader for BVH models with `bv_type` bounding volumes.
    #[must_use]
    pub const fn new(bv_type: NodeType) -> Self {
        Self { bv_type }
    }

    /// Bounding volume type of the models it loads.
    #[must_use]
    pub const fn bv_type(&self) -> NodeType {
        self.bv_type
    }

    /// Loads the mesh at `path`, scaled per axis, into a built BVH model.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArgument`] if the bounding volume type is not one of a BVH model, or
    /// as [`load_polyhedron_from_resource`].
    pub fn load(&self, path: impl AsRef<Path>, scale: &Vec3s) -> Result<AnyBvhModel, Error> {
        let mut model = AnyBvhModel::new(self.bv_type)
            .ok_or_else(|| Error::InvalidArgument("Unhandled bouding volume type.".to_owned()))?;
        let tv = load_polyhedron_from_resource(path, scale)?;
        // Build steps only fail out of order, which cannot happen on a fresh model.
        let _ = model.begin_model(0, 0);
        let _ = model.base_mut().add_sub_model(&tv.vertices, &tv.triangles);
        let _ = model.end_model();
        Ok(model)
    }

    /// Loads the octree of the `.bt` file at `path`.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidArgument`] if the file cannot be read or is no valid octree file.
    pub fn load_octree(&self, path: impl AsRef<Path>) -> Result<OcTree, Error> {
        let path = path.as_ref();
        let fail = |e: &dyn fmt::Display| {
            Error::InvalidArgument(format!("Cannot load octree {}: {e}", path.display()))
        };
        let bytes = std::fs::read(path).map_err(|e| fail(&e))?;
        let tree = crate::octomap::OcTree::read_binary(&bytes).map_err(|e| fail(&e))?;
        Ok(OcTree::from_tree(Arc::new(tree)))
    }
}

/// Cache key: the scale, compared per axis first, then the file name.
#[derive(Clone, Debug)]
struct Key {
    scale: [f64; 3],
    filename: String,
}

impl Ord for Key {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.scale
            .iter()
            .zip(&other.scale)
            .map(|(a, b)| a.total_cmp(b))
            .find(|o| o.is_ne())
            .unwrap_or_else(|| self.filename.cmp(&other.filename))
    }
}

impl PartialOrd for Key {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for Key {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}

impl Eq for Key {}

/// Cached model and the modification time of its file when it was loaded.
#[derive(Clone, Debug)]
struct Value {
    model: Arc<AnyBvhModel>,
    mtime: Option<SystemTime>,
}

/// Mesh loader that returns the cached model while its file is unchanged.
#[derive(Clone, Debug, Default)]
pub struct CachedMeshLoader {
    loader: MeshLoader,
    cache: BTreeMap<Key, Value>,
}

impl CachedMeshLoader {
    /// Caching loader for BVH models with `bv_type` bounding volumes.
    #[must_use]
    pub const fn new(bv_type: NodeType) -> Self {
        Self {
            loader: MeshLoader::new(bv_type),
            cache: BTreeMap::new(),
        }
    }

    /// Bounding volume type of the models it loads.
    #[must_use]
    pub const fn bv_type(&self) -> NodeType {
        self.loader.bv_type
    }

    /// Loads the mesh at `path`, scaled per axis, into a BVH model, or returns the cached
    /// model if the file has the modification time it had when cached.
    ///
    /// # Errors
    ///
    /// As [`MeshLoader::load`].
    pub fn load(
        &mut self,
        path: impl AsRef<Path>,
        scale: &Vec3s,
    ) -> Result<Arc<AnyBvhModel>, Error> {
        let path = path.as_ref();
        let key = Key {
            scale: [scale.x, scale.y, scale.z],
            filename: path.to_string_lossy().into_owned(),
        };
        // A file that cannot be stat'ed is loaded again, so it fails like an uncached one.
        let mtime = std::fs::metadata(path).and_then(|m| m.modified()).ok();
        if let Some(cached) = self.cache.get(&key)
            && mtime.is_some()
            && cached.mtime == mtime
        {
            return Ok(Arc::clone(&cached.model));
        }
        let model = Arc::new(self.loader.load(path, scale)?);
        self.cache.insert(
            key,
            Value {
                model: Arc::clone(&model),
                mtime,
            },
        );
        Ok(model)
    }
}
