"""Mesh loader bindings: the constructors, until BVHModel makes load available."""

import pytest

import rucoal


def test_mesh_loader_takes_a_node_type() -> None:
    """Both loaders build with the default bounding volume type or a given one."""
    for cls in (rucoal.MeshLoader, rucoal.CachedMeshLoader):
        cls()
        cls(rucoal.NODE_TYPE.BV_AABB)
        cls(node_type=rucoal.NODE_TYPE.BV_KDOP24)


def test_cached_mesh_loader_is_a_mesh_loader() -> None:
    """The caching loader derives from the plain one, and both can be subclassed."""
    assert isinstance(rucoal.CachedMeshLoader(), rucoal.MeshLoader)

    class Loader(rucoal.CachedMeshLoader):
        pass

    assert isinstance(Loader(), rucoal.MeshLoader)


def test_mesh_loader_rejects_other_arguments() -> None:
    """The node type must be a NODE_TYPE."""
    with pytest.raises(TypeError):
        rucoal.MeshLoader(3)  # ty: ignore[invalid-argument-type] -- the error under test
