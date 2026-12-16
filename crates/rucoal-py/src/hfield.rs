//! Bindings of `rucoal::hfield`: the `HeightFieldAABB` and `HeightFieldOBBRSS` classes.
//!
//! The local box lives in the `CollisionGeometry` base, which queries read; the classes
//! copy it into and out of their height field where they compute or copy it.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyTuple;
use rucoal::bv::aabb::Aabb;
use rucoal::bv::obbrss::Obbrss;
use rucoal::collision::CollisionGeometry;
use rucoal::hfield::{HeightField, HeightFieldBv};
use rucoal::math::MatrixXs;

use crate::math::{list3, rows3};
use crate::shape::{PyCollisionGeometry, PyNodeType, PyObjectType};
use crate::{Reduced, from_state, no_overload, py_error, reduce};

/// Matrix of a list of equally long rows, such as a 2D array.
fn matrix(rows: &[Vec<f64>]) -> PyResult<MatrixXs> {
    let ncols = rows.first().map_or(0, Vec::len);
    if rows.iter().any(|r| r.len() != ncols) {
        return Err(PyValueError::new_err("heights rows differ in length"));
    }
    Ok(MatrixXs::from_fn(rows.len(), ncols, |i, j| rows[i][j]))
}

/// Rows of `m`.
fn rows(m: &MatrixXs) -> Vec<Vec<f64>> {
    m.row_iter().map(|r| r.iter().copied().collect()).collect()
}

/// `hf` with the local box of `geometry`, as the class holds it.
fn with_box<BV: HeightFieldBv>(
    hf: &HeightField<BV>,
    geometry: &CollisionGeometry,
) -> HeightField<BV> {
    let mut hf = hf.clone();
    hf.base = *geometry;
    hf
}

/// Height field of `()`, a copy of `(other)` or `(x_dim, y_dim, heights[, min_height])`,
/// with the geometry data of its `CollisionGeometry` base.
fn new_height_field<BV: HeightFieldBv>(
    class: &str,
    args: &Bound<'_, PyTuple>,
    copy: impl FnOnce(&Bound<'_, PyAny>) -> Option<HeightField<BV>>,
) -> PyResult<HeightField<BV>> {
    match args.len() {
        0 => return Ok(HeightField::default()),
        1 => {
            if let Some(hf) = copy(&args.get_item(0)?) {
                return Ok(hf);
            }
        }
        3 | 4 => {
            let x_dim: f64 = args.get_item(0)?.extract()?;
            let y_dim: f64 = args.get_item(1)?.extract()?;
            let heights: Vec<Vec<f64>> = args.get_item(2)?.extract()?;
            let min_height: f64 = match args.len() {
                4 => args.get_item(3)?.extract()?,
                _ => 0.0,
            };
            return HeightField::new(x_dim, y_dim, &matrix(&heights)?, min_height)
                .map_err(py_error);
        }
        _ => {}
    }
    Err(no_overload(class, args))
}

/// Defines a Python height field class over volume `$bv`.
macro_rules! height_field_class {
    ($py:ident, $bv:ty, $name:literal) => {
        #[doc = concat!("Python `", $name, "`.")]
        #[pyclass(name = $name, module = "rucoal", extends = PyCollisionGeometry)]
        pub(crate) struct $py(pub(crate) HeightField<$bv>);

        impl $py {
            /// Copy of the height field with the box of the `CollisionGeometry` base.
            fn snapshot(slf: &PyRef<'_, Self>) -> HeightField<$bv> {
                with_box(&slf.0, &slf.as_super().0)
            }

            fn init(hf: HeightField<$bv>) -> PyClassInitializer<Self> {
                PyClassInitializer::from(PyCollisionGeometry(hf.base)).add_subclass(Self(hf))
            }
        }

        #[pymethods]
        impl $py {
            #[new]
            #[pyo3(signature = (*args))]
            fn new(args: &Bound<'_, PyTuple>) -> PyResult<PyClassInitializer<Self>> {
                let hf = new_height_field($name, args, |a| {
                    a.cast::<Self>().ok().map(|o| Self::snapshot(&o.borrow()))
                })?;
                Ok(Self::init(hf))
            }

            #[pyo3(name = "getXDim")]
            fn get_x_dim(&self) -> f64 {
                self.0.x_dim()
            }

            #[pyo3(name = "getYDim")]
            fn get_y_dim(&self) -> f64 {
                self.0.y_dim()
            }

            #[pyo3(name = "getMinHeight")]
            fn get_min_height(&self) -> f64 {
                self.0.min_height()
            }

            #[pyo3(name = "getMaxHeight")]
            fn get_max_height(&self) -> f64 {
                self.0.max_height()
            }

            #[pyo3(name = "getNodeType")]
            fn get_node_type(&self) -> PyNodeType {
                self.0.node_type().into()
            }

            #[pyo3(name = "getObjectType")]
            fn get_object_type(&self) -> PyObjectType {
                self.0.object_type().into()
            }

            #[pyo3(name = "updateHeights")]
            fn update_heights(&mut self, new_heights: Vec<Vec<f64>>) -> PyResult<()> {
                self.0
                    .update_heights(&matrix(&new_heights)?)
                    .map_err(py_error)
            }

            #[pyo3(name = "clone")]
            fn py_clone<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, Self>> {
                Bound::new(slf.py(), Self::init(Self::snapshot(&slf.borrow())))
            }

            #[pyo3(name = "getXGrid")]
            fn get_x_grid(&self) -> Vec<f64> {
                self.0.x_grid().iter().copied().collect()
            }

            #[pyo3(name = "getYGrid")]
            fn get_y_grid(&self) -> Vec<f64> {
                self.0.y_grid().iter().copied().collect()
            }

            #[pyo3(name = "getHeights")]
            fn get_heights(&self) -> Vec<Vec<f64>> {
                rows(self.0.heights())
            }

            /// Sets the local box of the `CollisionGeometry` base from the grid corners and
            /// the height range.
            #[pyo3(name = "computeLocalAABB")]
            fn compute_local_aabb(mut slf: PyRefMut<'_, Self>) {
                slf.0.compute_local_aabb();
                let computed = slf.0.base;
                let mut base = slf.into_super();
                base.0.aabb_local = computed.aabb_local;
                base.0.aabb_center = computed.aabb_center;
                base.0.aabb_radius = computed.aabb_radius;
            }

            #[pyo3(name = "computeVolume")]
            fn compute_volume(&self) -> f64 {
                self.0.compute_volume()
            }

            #[pyo3(name = "computeCOM")]
            fn compute_com(&self) -> [f64; 3] {
                list3(&self.0.compute_com())
            }

            #[pyo3(name = "computeMomentofInertia")]
            fn compute_moment_of_inertia(&self) -> [[f64; 3]; 3] {
                rows3(&self.0.compute_moment_of_inertia())
            }

            /// Zero, as the inertia about the origin, the centre of mass.
            #[pyo3(name = "computeMomentofInertiaRelatedToCOM")]
            fn compute_moment_of_inertia_related_to_com(&self) -> [[f64; 3]; 3] {
                rows3(&self.0.compute_moment_of_inertia())
            }

            /// Same geometry data, grid, heights and hierarchy.
            fn __eq__(slf: &Bound<'_, Self>, other: &Bound<'_, PyAny>) -> bool {
                other
                    .cast::<Self>()
                    .is_ok_and(|o| Self::snapshot(&o.borrow()) == Self::snapshot(&slf.borrow()))
            }

            fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Reduced<'py>> {
                reduce(slf.as_any(), &Self::snapshot(&slf.borrow()))
            }

            fn __setstate__(slf: &Bound<'_, Self>, state: &[u8]) -> PyResult<()> {
                let hf: HeightField<$bv> = from_state(slf.as_any(), state)?;
                let mut this = slf.borrow_mut();
                this.as_super().0 = hf.base;
                this.0 = hf;
                Ok(())
            }
        }
    };
}

height_field_class!(PyHeightFieldAabb, Aabb, "HeightFieldAABB");
height_field_class!(PyHeightFieldObbrss, Obbrss, "HeightFieldOBBRSS");

/// Adds the height field classes to the module.
pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyHeightFieldObbrss>()?;
    m.add_class::<PyHeightFieldAabb>()
}
