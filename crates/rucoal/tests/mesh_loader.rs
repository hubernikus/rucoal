//! Mesh loading of tiny STL and OBJ files against the meshes that `data/gen_mesh_loader.py`
//! records from the reference loader: exact vertex bits, triangle order and error messages.

use std::path::PathBuf;

use rucoal::collision::NodeType;
use rucoal::math::Vec3s;
use rucoal::mesh_loader::{CachedMeshLoader, Error, MeshLoader, load_polyhedron_from_resource};

include!("data/mesh_loader_ref.rs");

/// Fresh directory for the files of one test.
fn test_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("rucoal_{name}_{}", std::process::id()));
    std::fs::create_dir_all(&dir).ok();
    dir
}

#[test]
fn meshes_match_reference() {
    let dir = test_dir("mesh_loader_ref");
    let dir_name = dir.to_string_lossy();
    for (name, data, scale, want) in MESH_LOADER_REF {
        let path = dir.join(name);
        std::fs::write(&path, data).ok();
        let got = load_polyhedron_from_resource(&path, &Vec3s::from(*scale));
        match (got, want) {
            (Ok(tv), Ok((vertices, triangles))) => {
                let bits: Vec<[u64; 3]> = tv
                    .vertices
                    .iter()
                    .map(|v| [v.x.to_bits(), v.y.to_bits(), v.z.to_bits()])
                    .collect();
                assert_eq!(bits, *vertices, "{name}");
                let tris: Vec<[usize; 3]> =
                    tv.triangles.iter().map(|t| [t[0], t[1], t[2]]).collect();
                assert_eq!(tris, *triangles, "{name}");
            }
            (Err(Error::InvalidArgument(got)), Err(want)) => {
                assert_eq!(got, want.replace("{dir}", &dir_name), "{name}");
            }
            (got, _) => assert!(want.is_ok() == got.is_ok(), "{name}: got {got:?}"),
        }
    }
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn other_formats_and_bv_types_fail() {
    let dir = test_dir("mesh_loader_errors");
    let ply = dir.join("x.ply");
    std::fs::write(&ply, "ply\n").ok();
    let ply_name = ply.to_string_lossy();
    assert_eq!(
        load_polyhedron_from_resource(&ply, &Vec3s::repeat(1.0)),
        Err(Error::InvalidArgument(format!(
            "Could not load resource {ply_name}\nNo suitable reader found for the file format of \
             file \"{ply_name}\".\nHint: the mesh directory may be wrong."
        )))
    );
    assert_eq!(
        MeshLoader::new(NodeType::GeomBox).load(&ply, &Vec3s::repeat(1.0)),
        Err(Error::InvalidArgument(
            "Unhandled bouding volume type.".to_owned()
        ))
    );
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn cache_reloads_changed_files_only() {
    let dir = test_dir("mesh_loader_cache");
    let path = dir.join("t.obj");
    std::fs::write(&path, "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n").ok();
    let one = Vec3s::repeat(1.0);
    let mut loader = CachedMeshLoader::default();
    assert_eq!(loader.bv_type(), NodeType::BvObbrss);
    let first = loader.load(&path, &one);
    assert!(first.is_ok());
    let again = loader.load(&path, &one);
    assert!(matches!((&first, &again), (Ok(a), Ok(b)) if std::sync::Arc::ptr_eq(a, b)));
    let scaled = loader.load(&path, &Vec3s::repeat(2.0));
    assert!(matches!((&first, &scaled), (Ok(a), Ok(b)) if !std::sync::Arc::ptr_eq(a, b)));

    std::fs::write(&path, "v 0 0 0\nv 2 0 0\nv 0 2 0\nf 1 2 3\n").ok();
    let modified = std::time::SystemTime::now() + std::time::Duration::from_secs(10);
    std::fs::File::options()
        .write(true)
        .open(&path)
        .and_then(|f| f.set_modified(modified))
        .ok();
    let changed = loader.load(&path, &one);
    assert_eq!(changed.map(|m| m.base().vertices()[1].x), Ok(2.0));
    std::fs::remove_dir_all(&dir).ok();
}

#[cfg(unix)]
#[test]
fn non_utf8_paths_load() {
    use std::os::unix::ffi::OsStrExt;
    let dir = test_dir("mesh_loader_non_utf8");
    let path = dir.join(std::ffi::OsStr::from_bytes(b"t\xff.obj"));
    std::fs::write(&path, "v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n").ok();
    let tv = load_polyhedron_from_resource(&path, &Vec3s::repeat(1.0));
    assert_eq!(tv.map(|tv| tv.triangles.len()), Ok(1));
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn load_builds_a_model_of_the_bv_type() {
    let dir = test_dir("mesh_loader_model");
    let path = dir.join("t.obj");
    std::fs::write(
        &path,
        "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\nf 1 2 3\nf 1 2 4\n",
    )
    .ok();
    for bv in [NodeType::BvAabb, NodeType::BvObbrss, NodeType::BvKdop24] {
        let model = MeshLoader::new(bv).load(&path, &Vec3s::new(1.0, 2.0, 3.0));
        assert!(matches!(&model, Ok(m) if m.node_type() == bv && m.get_num_bvs() == 3));
        let top = model.map(|m| m.base().vertices()[3]);
        assert_eq!(top, Ok(Vec3s::new(0.0, 0.0, 3.0)));
    }
    std::fs::remove_dir_all(&dir).ok();
}
