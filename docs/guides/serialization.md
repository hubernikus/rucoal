# Serialization

## Python

Transforms, shapes, AABBs, BVH models, height fields and enums pickle,
so they can be stored or sent to worker processes.
Pickled data is checked when loaded:
a corrupt or inconsistent state raises instead of building an invalid geometry.

```python
import pickle

import rucoal

capsule = pickle.loads(pickle.dumps(rucoal.Capsule(0.1, 0.5)))
assert capsule.halfLength == 0.25
```

Query requests and results do not pickle.
An octree saves to the `.bt` binary format with `tobytes`.

## Rust

With the `serde` feature, transforms, shapes, BVH models, height fields,
bounding volumes other than k-DOPs, requests and results
derive `Serialize` and `Deserialize`,
for any serde format.

```toml
[dependencies]
rucoal = { version = "0.0", features = ["serde"] }
```
