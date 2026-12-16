// Writes bvh_reference.rs: BVH model inputs and the reference library's hierarchies.
// The Python API exposes no bounding volume nodes, so this links the C++ library of the
// pip package. Run once in the dev container (g++ is in the image; Eigen headers go to /tmp):
//   ./dev.sh bash -c 'pip install -q --no-deps --target /tmp/eigen cmeel-eigen==3.4.1 &&
//     P=$(python -c "import cmeel; print(cmeel.__path__[0])").prefix &&
//     g++ -O0 -std=c++17 crates/rucoal/tests/data/gen_bvh_reference.cpp -I$P/include
//       -I/tmp/eigen/cmeel.prefix/include/eigen3 -L$P/lib -lcoal -Wl,-rpath,$P/lib
//       -o /tmp/gen_bvh_reference &&
//     /tmp/gen_bvh_reference > crates/rucoal/tests/data/bvh_reference.rs'
// The output is deterministic; the tests only read the committed file.
#include <coal/BV/AABB.h>
#include <coal/BV/BV.h>
#include <coal/BV/OBB.h>
#include <coal/BV/OBBRSS.h>
#include <coal/BV/RSS.h>
#include <coal/BV/kDOP.h>
#include <coal/BV/kIOS.h>
#include <coal/BVH/BVH_model.h>
#include <coal/BVH/BVH_utility.h>
#include <coal/internal/BV_splitter.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <memory>
#include <random>
#include <set>
#include <string>
#include <vector>

using namespace coal;

static std::mt19937_64 rng(20261216);
static double uni(double a, double b) {
  return std::uniform_real_distribution<double>(a, b)(rng);
}
static Vec3s vec(double s) { return Vec3s(uni(-s, s), uni(-s, s), uni(-s, s)); }
static Matrix3s rot() {
  Eigen::Quaterniond q(uni(-1, 1), uni(-1, 1), uni(-1, 1), uni(-1, 1));
  return q.normalized().toRotationMatrix();
}

struct Row {
  std::vector<double> v;
  void d(double x) { v.push_back(x); }
  void v3(const Vec3s& x) { for (int i = 0; i < 3; ++i) d(x[i]); }
  void m3(const Matrix3s& m) {
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) d(m(i, j));
  }
  void bv(const AABB& a) { v3(a.min_); v3(a.max_); }
  void bv(const OBB& o) { m3(o.axes); v3(o.To); v3(o.extent); }
  void bv(const RSS& r) { m3(r.axes); v3(r.Tr); d(r.length[0]); d(r.length[1]); d(r.radius); }
  void bv(const OBBRSS& b) { bv(b.obb); bv(b.rss); }
  void bv(const kIOS& k) {
    // Spheres past num_spheres are uninitialized.
    d(k.num_spheres);
    for (size_t i = 0; i < k.num_spheres; ++i) {
      v3(k.spheres[i].o);
      d(k.spheres[i].r);
    }
    bv(k.obb);
  }
  template <short N>
  void bv(const KDOP<N>& k) { for (short i = 0; i < N; ++i) d(k.dist(i)); }
};

static void emit(const char* name, const std::vector<Row>& rows) {
  std::printf("pub(crate) const %s: &[&[f64]] = &[\n", name);
  for (const Row& r : rows) {
    std::printf("    &[");
    for (size_t i = 0; i < r.v.size(); ++i) {
      // Shortest representation that parses back to the same double.
      char buf[32] = {};
      std::to_chars(buf, buf + sizeof buf - 1, r.v[i]);
      // Integral values need a decimal point to be f64 literals.
      bool integral = std::string(buf).find_first_of(".e") == std::string::npos;
      std::printf("%s%s%s", i ? ", " : "", buf, integral ? ".0" : "");
    }
    std::printf("],\n");
  }
  std::printf("];\n");
}

struct Mesh {
  std::vector<Vec3s> vertices, replaced, updated;
  std::vector<Triangle> triangles;
};

// Exposes the primitive order, which the model keeps protected.
template <typename BV>
struct Model : BVHModel<BV> {
  using BVHModel<BV>::primitive_indices;
};

template <typename BV>
static void nodes(Row& r, const Model<BV>& m) {
  r.d(m.getNumBVs());
  for (unsigned int i = 0; i < m.getNumBVs(); ++i) {
    const BVNode<BV>& n = m.getBV(i);
    r.d(n.first_child);
    r.d(n.first_primitive);
    r.d(n.num_primitives);
    r.bv(n.bv);
  }
  unsigned int n = m.getModelType() == BVH_MODEL_TRIANGLES ? m.num_tris : m.num_vertices;
  r.d(n);
  for (unsigned int i = 0; i < n; ++i) r.d((*m.primitive_indices)[i]);
}

static const SplitMethodType SPLITS[] = {SPLIT_METHOD_MEAN, SPLIT_METHOD_MEDIAN,
                                         SPLIT_METHOD_BV_CENTER};

template <typename BV>
static void build(Model<BV>& m, const Mesh& mesh, int split) {
  m.bv_splitter.reset(new BVSplitter<BV>(SPLITS[split]));
  m.beginModel();
  if (mesh.triangles.empty())
    m.addSubModel(mesh.vertices);
  else
    m.addSubModel(mesh.vertices, mesh.triangles);
  m.endModel();
}

// Row: mesh, bv, split, stage, nodes. Stages: 0 built, 1 parent relative, 2 and 3 replaced
// and refitted bottom-up and top-down, 4 updated and refitted bottom-up, 5 updated and
// rebuilt. Every mesh is built with the mean split; the first mesh and the point cloud are
// also built with the other splits and go through the later stages. The 18- and 24-DOPs
// share the 16-DOP's code and only build the first mesh. The cube, whose coplanar
// triangles give degenerate covariances, is only built with the oriented volumes.
template <typename BV>
static void hierarchies(std::vector<Row>& rows, const std::vector<Mesh>& meshes, int bv) {
  const bool oriented = bv >= 1 && bv <= 4;
  for (size_t k = 0; k < meshes.size(); ++k) {
    if ((bv >= 6 && k > 0) || (k == 2 && !oriented)) continue;
    const bool all = k <= 1 && bv <= 5;
    for (int split = 0; split < (all ? 3 : 1); ++split)
      for (int stage = 0; stage < (all && split == 0 ? 6 : 1); ++stage) {
        Model<BV> m;
        build(m, meshes[k], split);
        if (stage == 1) m.makeParentRelative();
        if (stage == 2 || stage == 3) {
          m.beginReplaceModel();
          m.replaceSubModel(meshes[k].replaced);
          m.endReplaceModel(true, stage == 2);
        }
        if (stage >= 4) {
          m.beginUpdateModel();
          m.updateSubModel(meshes[k].updated);
          m.endUpdateModel(stage == 4, true);
        }
        Row r;
        r.d(k); r.d(bv); r.d(split); r.d(stage);
        nodes(r, m);
        rows.push_back(r);
      }
  }
}

// Random triangles on distinct vertex triples: triangles on the same vertices give leaf
// spheres equal up to rounding, which kIOS merges double or keep depending on the last bit.
static Mesh blob(int nv, int nt) {
  Mesh m;
  Matrix3s R = rot();
  Vec3s scale(3, 1, 0.5);
  for (int i = 0; i < nv; ++i) m.vertices.push_back(R * vec(1).cwiseProduct(scale));
  std::set<std::array<int, 3> > used;
  while ((int)m.triangles.size() < nt) {
    std::uniform_int_distribution<int> pick(0, nv - 1);
    int a = pick(rng), b, c;
    do b = pick(rng); while (b == a);
    do c = pick(rng); while (c == a || c == b);
    std::array<int, 3> key = {a, b, c};
    std::sort(key.begin(), key.end());
    if (used.insert(key).second) m.triangles.push_back(Triangle(a, b, c));
  }
  return m;
}

// Closed, outward-facing cube surface of 2x2 vertices per face, bent by a smooth field
// (equal on the vertices faces share), rotated and moved.
static Mesh cube() {
  Mesh m;
  Matrix3s R = rot();
  Vec3s t = vec(2);
  for (int axis = 0; axis < 3; ++axis)
    for (int sign = -1; sign <= 1; sign += 2) {
      int u = (axis + 1) % 3, w = (axis + 2) % 3;
      if (sign < 0) std::swap(u, w);
      unsigned int base = m.vertices.size();
      for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j) {
          Vec3s p = Vec3s::Zero();
          p[axis] = sign;
          p[u] = 2 * i - 1;
          p[w] = 2 * j - 1;
          p += 0.1 * Vec3s(std::sin(2 * p[1] + p[2]), std::sin(p[0] - p[2]), std::sin(3 * p[0]));
          m.vertices.push_back(R * p.cwiseProduct(Vec3s(1.5, 1, 0.7)) + t);
        }
      m.triangles.push_back(Triangle(base, base + 2, base + 3));
      m.triangles.push_back(Triangle(base, base + 3, base + 1));
    }
  return m;
}

static Mesh cloud(int n) {
  Mesh m;
  for (int i = 0; i < n; ++i) m.vertices.push_back(vec(1).cwiseProduct(Vec3s(2, 1, 1.5)));
  return m;
}

int main() {
  std::vector<Mesh> meshes = {blob(5, 4), cloud(4), cube(), blob(3, 1), blob(5, 2)};
  for (Mesh& m : meshes)
    for (const Vec3s& p : m.vertices) {
      m.replaced.push_back(p + vec(0.05));
      m.updated.push_back(p + vec(0.05));
    }

  std::printf("// Generated by gen_bvh_reference.cpp from the reference library 3.0.3; do not edit.\n");
  std::printf("// Matrices are row-major. Row layouts are listed above each table in gen_bvh_reference.cpp.\n\n");

  // Mesh: number of vertices and triangles, vertices, triangles, replaced vertices,
  // updated vertices.
  std::vector<Row> rows;
  for (const Mesh& m : meshes) {
    Row r;
    r.d(m.vertices.size());
    r.d(m.triangles.size());
    for (const Vec3s& p : m.vertices) r.v3(p);
    for (const Triangle& t : m.triangles)
      for (int i = 0; i < 3; ++i) r.d(t[i]);
    for (const Vec3s& p : m.replaced) r.v3(p);
    for (const Vec3s& p : m.updated) r.v3(p);
    rows.push_back(r);
  }
  emit("MESHES", rows);

  // Hierarchy: mesh, bv (AABB, OBB, RSS, kIOS, OBBRSS, KDOP16, KDOP18, KDOP24), split
  // (mean, median, center), stage, number of nodes, per node first child, first primitive,
  // number of primitives and bounding volume, number of primitives, primitive indices.
  rows.clear();
  hierarchies<AABB>(rows, meshes, 0);
  hierarchies<OBB>(rows, meshes, 1);
  hierarchies<RSS>(rows, meshes, 2);
  hierarchies<kIOS>(rows, meshes, 3);
  hierarchies<OBBRSS>(rows, meshes, 4);
  hierarchies<KDOP<16> >(rows, meshes, 5);
  hierarchies<KDOP<18> >(rows, meshes, 6);
  hierarchies<KDOP<24> >(rows, meshes, 7);
  emit("HIERARCHIES", rows);

  // Mass: mesh, local AABB, its center and radius, volume, COM, inertia, inertia at COM.
  rows.clear();
  for (size_t k = 0; k < meshes.size(); ++k) {
    Model<OBBRSS> m;
    build(m, meshes[k], 0);
    m.computeLocalAABB();
    Row r;
    r.d(k);
    r.bv(m.aabb_local);
    r.v3(m.aabb_center);
    r.d(m.aabb_radius);
    r.d(m.computeVolume());
    r.v3(m.computeCOM());
    r.m3(m.computeMomentofInertia());
    r.m3(m.computeMomentofInertiaRelatedToCOM());
    rows.push_back(r);
  }
  emit("MASS", rows);

  // Extract: mesh, pose rotation and translation, AABB, found, then if found number of
  // vertices and triangles, vertices, triangles, number of nodes.
  rows.clear();
  for (int k = 0; k < 12; ++k) {
    size_t mesh = k % 2 ? 2 : 0;
    Model<OBBRSS> m;
    build(m, meshes[mesh], 0);
    Transform3s pose(rot(), vec(1));
    Vec3s c = vec(2), h(uni(0.1, 1.5), uni(0.1, 1.5), uni(0.1, 1.5));
    AABB box(c - h, c + h);
    std::unique_ptr<BVHModel<OBBRSS> > e(BVHExtract(m, pose, box));
    Row r;
    r.d(mesh);
    r.m3(pose.getRotation());
    r.v3(pose.getTranslation());
    r.bv(box);
    r.d(e != nullptr);
    if (e) {
      r.d(e->num_vertices);
      r.d(e->num_tris);
      for (unsigned int i = 0; i < e->num_vertices; ++i) r.v3((*e->vertices)[i]);
      for (unsigned int i = 0; i < e->num_tris; ++i)
        for (int j = 0; j < 3; ++j) r.d((*e->tri_indices)[i][j]);
      r.d(e->getNumBVs());
    }
    rows.push_back(r);
  }
  emit("EXTRACT", rows);
}
