//! Python bindings of rucoal, imported as `rucoal._rucoal`.

use pyo3::prelude::*;

/// Native module behind the `rucoal` Python package.
#[pymodule]
mod _rucoal {
    use nalgebra::Isometry3;
    use pyo3::prelude::*;

    /// Signed distance in metres between two spheres given by centre and radius.
    #[pyfunction]
    fn sphere_sphere_distance(c1: [f64; 3], r1: f64, c2: [f64; 3], r2: f64) -> f64 {
        rucoal::sphere_sphere_distance(
            &rucoal::Sphere { radius: r1 },
            &Isometry3::translation(c1[0], c1[1], c1[2]),
            &rucoal::Sphere { radius: r2 },
            &Isometry3::translation(c2[0], c2[1], c2[2]),
        )
    }
}
