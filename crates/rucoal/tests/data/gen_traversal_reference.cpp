// Writes traversal_reference.rs: mesh-mesh and mesh-shape collision and distance results of
// the reference library for every bounding volume type it supports per query. Run once in
// the dev container like gen_bvh_reference.cpp:
//   ./dev.sh bash -c 'pip install -q --no-deps --target /tmp/eigen cmeel-eigen==3.4.1 &&
//     P=$(python -c "import cmeel; print(cmeel.__path__[0])").prefix &&
//     g++ -O0 -std=c++17 crates/rucoal/tests/data/gen_traversal_reference.cpp -I$P/include
//       -I/tmp/eigen/cmeel.prefix/include/eigen3 -L$P/lib -lcoal -Wl,-rpath,$P/lib
//       -o /tmp/gen_traversal_reference &&
//     /tmp/gen_traversal_reference > crates/rucoal/tests/data/traversal_reference.rs'
// The shapes are fixed here and in traversal_reference.rs; keep both in sync.
#include <coal/BV/BV.h>
#include <coal/BVH/BVH_model.h>
#include <coal/collision.h>
#include <coal/distance.h>
#include <coal/shape/convex.h>
#include <coal/shape/geometric_shapes.h>
#include <coal/shape/geometric_shapes_utility.h>

#include <cmath>
#include <cstdio>
#include <memory>
#include <random>
#include <stdexcept>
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
  void tf(const Transform3s& t) {
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) d(t.getRotation()(i, j));
    v3(t.getTranslation());
  }
};

// Inputs keep every digit; results are compared to a tolerance and keep 12.
static void emit(const char* name, const std::vector<Row>& rows, int digits = 17) {
  std::printf("pub(crate) const %s: &[&[f64]] = &[\n", name);
  for (const Row& r : rows) {
    std::printf("    &[");
    for (size_t i = 0; i < r.v.size(); ++i) {
      char buf[32];
      if (std::isnan(r.v[i]))
        std::snprintf(buf, sizeof buf, "f64::NAN");
      else
        std::snprintf(buf, sizeof buf, "%.*g", digits, r.v[i]);
      bool integral = std::string(buf).find_first_of(".eN") == std::string::npos;
      std::printf("%s%s%s", i ? ", " : "", buf, integral ? ".0" : "");
    }
    std::printf("],\n");
  }
  std::printf("];\n");
}

struct Mesh {
  std::vector<Vec3s> vertices;
  std::vector<Triangle> triangles;
};

// Icosahedron with jittered vertices, stretched and rotated.
static Mesh ico() {
  const double g = (1 + std::sqrt(5.0)) / 2;
  const double p[12][3] = {{-1, g, 0}, {1, g, 0}, {-1, -g, 0}, {1, -g, 0},
                           {0, -1, g}, {0, 1, g}, {0, -1, -g}, {0, 1, -g},
                           {g, 0, -1}, {g, 0, 1}, {-g, 0, -1}, {-g, 0, 1}};
  const int t[20][3] = {{0, 11, 5}, {0, 5, 1},  {0, 1, 7},   {0, 7, 10}, {0, 10, 11},
                        {1, 5, 9},  {5, 11, 4}, {11, 10, 2}, {10, 7, 6}, {7, 1, 8},
                        {3, 9, 4},  {3, 4, 2},  {3, 2, 6},   {3, 6, 8},  {3, 8, 9},
                        {4, 9, 5},  {2, 4, 11}, {6, 2, 10},  {8, 6, 7},  {9, 8, 1}};
  Mesh m;
  Matrix3s R = rot();
  for (auto& q : p)
    m.vertices.push_back(R * (0.4 * Vec3s(q[0], q[1], q[2]) + vec(0.05))
                                 .cwiseProduct(Vec3s(1.4, 1, 0.8)));
  for (auto& q : t) m.triangles.push_back(Triangle(q[0], q[1], q[2]));
  return m;
}

// Closed cube surface of 2x2 vertices per face, bent by a smooth field.
static Mesh cube() {
  Mesh m;
  Matrix3s R = rot();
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
          m.vertices.push_back(R * p.cwiseProduct(Vec3s(0.7, 0.5, 0.4)));
        }
      m.triangles.push_back(Triangle(base, base + 2, base + 3));
      m.triangles.push_back(Triangle(base, base + 3, base + 1));
    }
  return m;
}

static std::vector<std::shared_ptr<CollisionGeometry> > shapes() {
  auto pts = std::make_shared<std::vector<Vec3s> >(std::vector<Vec3s>{
      Vec3s(0.5, 0, 0), Vec3s(-0.5, 0, 0), Vec3s(0, 0.4, 0), Vec3s(0, -0.4, 0),
      Vec3s(0, 0, 0.6), Vec3s(0, 0, -0.6)});
  auto tris = std::make_shared<std::vector<Triangle> >(std::vector<Triangle>{
      Triangle(0, 2, 4), Triangle(2, 1, 4), Triangle(1, 3, 4), Triangle(3, 0, 4),
      Triangle(2, 0, 5), Triangle(1, 2, 5), Triangle(3, 1, 5), Triangle(0, 3, 5)});
  Vec3s n = Vec3s(0.2, 0.3, 1).normalized();
  return {std::make_shared<Box>(1.0, 0.6, 0.8),
          std::make_shared<Sphere>(0.5),
          std::make_shared<Capsule>(0.3, 1.0),
          std::make_shared<Cone>(0.4, 0.9),
          std::make_shared<Cylinder>(0.35, 0.8),
          std::make_shared<Convex<Triangle> >(pts, 6, tris, 8),
          std::make_shared<Halfspace>(n, -0.3),
          std::make_shared<Plane>(n, 0.1),
          std::make_shared<Ellipsoid>(0.5, 0.3, 0.4)};
}

template <typename BV>
static std::shared_ptr<CollisionGeometry> model(const Mesh& mesh) {
  auto m = std::make_shared<BVHModel<BV> >();
  m->beginModel();
  m->addSubModel(mesh.vertices, mesh.triangles);
  m->endModel();
  return m;
}

struct Case {
  int shape;  // -1 for the second mesh
  Transform3s tf1, tf2;
  double security_margin;
  int num_max_contacts;
};

// Collide: bv, case, number of contacts, distance lower bound, then per contact b1, b2, penetration depth, normal, nearest points.
// Distance: bv, case, minimum distance, b1, b2, nearest points, normal.
template <typename BV>
static void queries(std::vector<Row>& collide_rows, std::vector<Row>& distance_rows,
                    int bv, const std::vector<Mesh>& meshes, const std::vector<Case>& cases) {
  auto m1 = model<BV>(meshes[0]);
  auto m2 = model<BV>(meshes[1]);
  auto s = shapes();
  for (size_t k = 0; k < cases.size(); ++k) {
    const Case& c = cases[k];
    const CollisionGeometry* o2 = c.shape < 0 ? m2.get() : s[c.shape].get();
    CollisionRequest creq(CONTACT | DISTANCE_LOWER_BOUND, c.num_max_contacts);
    creq.security_margin = c.security_margin;
    CollisionResult cres;
    try {
      coal::collide(m1.get(), c.tf1, o2, c.tf2, creq, cres);
      Row r;
      r.d(bv); r.d(k); r.d(cres.numContacts()); r.d(cres.distance_lower_bound);
      for (size_t i = 0; i < cres.numContacts(); ++i) {
        const Contact& ct = cres.getContact(i);
        r.d(ct.b1); r.d(ct.b2); r.d(ct.penetration_depth); r.v3(ct.normal);
        r.v3(ct.nearest_points[0]); r.v3(ct.nearest_points[1]);
      }
      collide_rows.push_back(r);
    } catch (const std::invalid_argument&) {
    }
    DistanceRequest dreq;
    DistanceResult dres;
    try {
      coal::distance(m1.get(), c.tf1, o2, c.tf2, dreq, dres);
      Row r;
      r.d(bv); r.d(k); r.d(dres.min_distance); r.d(dres.b1); r.d(dres.b2);
      r.v3(dres.nearest_points[0]); r.v3(dres.nearest_points[1]);
      // The mesh-mesh normal is left uninitialized.
      r.v3(c.shape < 0 ? Vec3s::Constant(NAN) : dres.normal);
      distance_rows.push_back(r);
    } catch (const std::invalid_argument&) {
    }
  }
}

template <typename BV>
static void kdop(Row& r, const BV& bv, int n) {
  for (int i = 0; i < n; ++i) r.d(bv.dist(i));
}

// Bounding volumes of a half-space (0) or plane (1) at the identity: shape, raw normal, offset,
// AABB min and max, then the distances of the 16-, 18- and 24-DOP.
template <typename S>
static Row shape_bvs(int kind, const Vec3s& n, double d) {
  S s(n, d);
  Transform3s id;
  Row r;
  r.d(kind); r.v3(n); r.d(d);
  AABB aabb;
  computeBV(s, id, aabb);
  r.v3(aabb.min_); r.v3(aabb.max_);
  KDOP<16> k16; computeBV(s, id, k16); kdop(r, k16, 16);
  KDOP<18> k18; computeBV(s, id, k18); kdop(r, k18, 18);
  KDOP<24> k24; computeBV(s, id, k24); kdop(r, k24, 24);
  return r;
}

int main() {
  std::vector<Mesh> meshes = {ico(), cube()};
  std::vector<Case> cases;
  const double margins[] = {0, 0.05, -0.02, 0, 0.1, 0};
  const int contacts[] = {1, 3, 2, 2, 1, 3};
  for (int k = 0; k < 6; ++k)
    cases.push_back({-1, Transform3s(rot(), vec(0.2)), Transform3s(rot(), vec(1.1)),
                     margins[k], contacts[k]});
  for (int shape = 0; shape < 9; ++shape)
    for (int k = 0; k < 2; ++k)
      cases.push_back({shape, Transform3s(rot(), vec(0.2)), Transform3s(rot(), vec(1.0)),
                       k ? 0.05 : 0.0, k ? 2 : 1});

  std::printf("// Generated by gen_traversal_reference.cpp from the reference library 3.0.3; do not edit.\n");
  std::printf("// Matrices are row-major. Row layouts are listed in gen_traversal_reference.cpp.\n\n");

  // Mesh: number of vertices and triangles, vertices, triangles.
  std::vector<Row> rows;
  for (const Mesh& m : meshes) {
    Row r;
    r.d(m.vertices.size());
    r.d(m.triangles.size());
    for (const Vec3s& p : m.vertices) r.v3(p);
    for (const Triangle& t : m.triangles)
      for (int i = 0; i < 3; ++i) r.d(t[i]);
    rows.push_back(r);
  }
  emit("MESHES", rows);

  // Case: shape (-1 for the second mesh), tf1, tf2, security margin, max contacts.
  rows.clear();
  for (const Case& c : cases) {
    Row r;
    r.d(c.shape); r.tf(c.tf1); r.tf(c.tf2); r.d(c.security_margin); r.d(c.num_max_contacts);
    rows.push_back(r);
  }
  emit("CASES", rows);

  // Bounding volumes: AABB, OBB, RSS, kIOS, OBBRSS, KDOP16, KDOP18, KDOP24.
  std::vector<Row> collide_rows, distance_rows;
  queries<AABB>(collide_rows, distance_rows, 0, meshes, cases);
  queries<OBB>(collide_rows, distance_rows, 1, meshes, cases);
  queries<RSS>(collide_rows, distance_rows, 2, meshes, cases);
  queries<kIOS>(collide_rows, distance_rows, 3, meshes, cases);
  queries<OBBRSS>(collide_rows, distance_rows, 4, meshes, cases);
  queries<KDOP<16> >(collide_rows, distance_rows, 5, meshes, cases);
  queries<KDOP<18> >(collide_rows, distance_rows, 6, meshes, cases);
  queries<KDOP<24> >(collide_rows, distance_rows, 7, meshes, cases);
  emit("COLLIDE", collide_rows, 12);
  emit("DISTANCE", distance_rows, 12);

  // Normals along every polytope direction, both signs, and one in none of them.
  const double dirs[][3] = {{1, 0, 0},  {0, 1, 0},  {0, 0, 1},  {1, 1, 0},   {1, 0, 1},
                            {0, 1, 1},  {1, -1, 0}, {1, 0, -1}, {0, 1, -1},  {1, -1, -1},
                            {1, -1, 1}, {1, 1, -1}, {0.2, 0.3, 1}};
  rows.clear();
  for (int kind = 0; kind < 2; ++kind)
    for (auto& q : dirs)
      for (double sign : {1.0, -1.0}) {
        Vec3s n = sign * Vec3s(q[0], q[1], q[2]);
        rows.push_back(kind ? shape_bvs<Plane>(kind, n, 0.3) : shape_bvs<Halfspace>(kind, n, 0.3));
      }
  emit("SHAPE_BVS", rows);
}
