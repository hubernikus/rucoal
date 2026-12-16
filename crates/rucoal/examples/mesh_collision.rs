//! Collision between two triangle meshes with bounding volume hierarchies: contacts and
//! contact patches.
#![expect(clippy::print_stdout, reason = "an example prints its results")]

use std::error::Error;

use rucoal::bv::obbrss::Obbrss;
use rucoal::bvh::BvhModel;
use rucoal::collision::{
    CollisionRequest, CollisionRequestFlag, CollisionResult, ContactPatchRequest,
    ContactPatchResult, collide, compute_contact_patch,
};
use rucoal::math::{Transform3s, Triangle, Vec3s};

/// Mesh of `vertices` and `triangles`, with its hierarchy built.
fn mesh(vertices: &[Vec3s], triangles: &[Triangle]) -> Result<BvhModel<Obbrss>, Box<dyn Error>> {
    let mut m = BvhModel::<Obbrss>::new();
    m.begin_model(triangles.len(), vertices.len())?;
    m.base.add_sub_model(vertices, triangles)?;
    m.end_model()?;
    Ok(m)
}

/// Square grid of `n` x `n` cells, `size` metres wide, in the plane z = 0.
fn grid(n: u32, size: f64) -> (Vec<Vec3s>, Vec<Triangle>) {
    let step = size / f64::from(n);
    let vertices = (0..=n)
        .flat_map(|i| (0..=n).map(move |j| (i, j)))
        .map(|(i, j)| {
            Vec3s::new(
                f64::from(i) * step - size / 2.0,
                f64::from(j) * step - size / 2.0,
                0.0,
            )
        })
        .collect();
    let id = |i: u32, j: u32| (i * (n + 1) + j) as usize;
    let triangles = (0..n)
        .flat_map(|i| (0..n).map(move |j| (i, j)))
        .flat_map(|(i, j)| {
            [
                Triangle::new(id(i, j), id(i + 1, j), id(i + 1, j + 1)),
                Triangle::new(id(i, j), id(i + 1, j + 1), id(i, j + 1)),
            ]
        })
        .collect();
    (vertices, triangles)
}

/// Closed cube of edge `edge`, centred at the origin.
fn cube(edge: f64) -> (Vec<Vec3s>, Vec<Triangle>) {
    let h = edge / 2.0;
    let vertices = (0..8)
        .map(|i| {
            let s = |bit: i32| if i & bit == 0 { -h } else { h };
            Vec3s::new(s(1), s(2), s(4))
        })
        .collect();
    let faces = [
        (0, 2, 3, 1),
        (4, 5, 7, 6),
        (0, 1, 5, 4),
        (2, 6, 7, 3),
        (0, 4, 6, 2),
        (1, 3, 7, 5),
    ];
    let triangles = faces
        .iter()
        .flat_map(|&(a, b, c, d)| [Triangle::new(a, b, c), Triangle::new(a, c, d)])
        .collect();
    (vertices, triangles)
}

fn main() -> Result<(), Box<dyn Error>> {
    let (v, t) = grid(10, 2.0);
    let ground = mesh(&v, &t)?;
    let (v, t) = cube(0.5);
    let block = mesh(&v, &t)?;
    println!(
        "ground: {} triangles, block: {} triangles",
        ground.base.num_tris(),
        block.base.num_tris()
    );

    // The block sinks 1 cm into the ground.
    let ground_tf = Transform3s::identity();
    let block_tf = Transform3s::from_translation(Vec3s::new(0.1, 0.05, 0.24));
    let mut request = CollisionRequest::with_flag(CollisionRequestFlag::CONTACT, 4);
    let mut result = CollisionResult::default();
    let n = collide(
        &ground,
        &ground_tf,
        &block,
        &block_tf,
        &mut request,
        &mut result,
    )?;
    println!("{n} contacts");
    for c in result.contacts() {
        println!(
            "  triangles {} and {}: depth {:.4} m at {:.3?}",
            c.b1, c.b2, c.penetration_depth, c.pos
        );
    }

    // One planar patch per contact.
    let patch_request = ContactPatchRequest::new(n, 12, 1e-3);
    let mut patches = ContactPatchResult::new(&patch_request);
    compute_contact_patch(
        &ground,
        &ground_tf,
        &block,
        &block_tf,
        &result,
        &patch_request,
        &mut patches,
    )?;
    for p in patches.contact_patches() {
        println!(
            "patch of {} points, normal {:.3?}",
            p.points().len(),
            p.get_normal()
        );
    }
    Ok(())
}
