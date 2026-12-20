// Transformations, camera and projections, and the matrix
// stack and scene graph (FCG 12.2).
#include <random>

#include "cg/transform.h"
#include "check.h"

using namespace cg;

static std::mt19937 rng(7);
static double rnd(double a = -1, double b = 1) { return std::uniform_real_distribution<double>(a, b)(rng); }
static Vec3 rnd3() { return {rnd(), rnd(), rnd()}; }

static bool is_rotation(const Mat4& r) {
  Mat3 a = upper_left(r);
  return check::dist(transpose(a) * a, Mat3::identity()) < 1e-12 && std::fabs(determinant(a) - 1) < 1e-12;
}

static void inverses() {
  for (int k = 0; k < 20; ++k) {
    Mat4 m;
    for (double& x : m.m) x = rnd();
    CHECK_CLOSE(m * inverse(m), Mat4::identity(), 1e-9);
  }
}

static void transforms_2d() {
  // M = T R S has a closed form.
  double x = 3, y = -2, a = 0.7, s = 1.5;
  Mat3 m = trs2({x, y}, a, s);
  Mat3 expected = Mat3::from_rows({s * std::cos(a), -s * std::sin(a), x}, {s * std::sin(a), s * std::cos(a), y}, {0, 0, 1});
  CHECK_CLOSE(m, expected, 1e-14);
  // Composition applies the right factor first, (A B) p = A (B p).
  Mat3 ta = translate2({1, 2}), rb = rotate2(0.3);
  Vec2 p(0.4, -1.2);
  CHECK_CLOSE(transform_point2(ta * rb, p), transform_point2(ta, transform_point2(rb, p)), 1e-14);
  // Positions are translated, directions are not.
  CHECK_CLOSE(transform_direction2(ta, p), p, 0.0);
  // Reflections are orthogonal with determinant -1.
  CHECK_NEAR(determinant(reflect2_x()), -1, 0);
  CHECK_NEAR(determinant(reflect2_y()), -1, 0);
}

static void svd() {
  std::vector<Mat2> cases = {Mat2::from_rows(1, 1, 0, 1),     // a shear
                             Mat2::from_rows(2, 0, 0, 0.5),   // scale
                             Mat2::from_rows(0, -1, 1, 0),    // rotation
                             Mat2::from_rows(1, 0, 0, -1)};   // reflection
  for (int k = 0; k < 50; ++k) cases.push_back(Mat2::from_rows(rnd(), rnd(), rnd(), rnd()));
  for (const Mat2& a : cases) {
    Svd2 s = svd2(a);
    Mat2 b = compose(s);
    double err = 0;
    for (int i = 0; i < 4; ++i) err = std::max(err, std::fabs(a.m[i] - b.m[i]));
    CHECK_NEAR(err, 0, 1e-12);
    CHECK(s.s1 >= std::fabs(s.s2) - 1e-12);
    CHECK_NEAR(s.s1 * s.s2, determinant(a), 1e-12);
  }
}

static double mat2_dist(const Mat2& a, const Mat2& b) {
  double d = 0;
  for (int i = 0; i < 4; ++i) d = std::max(d, std::fabs(a.m[i] - b.m[i]));
  return d;
}

static void book_decompositions() {
  // FCG 6.1.6. The shear [1 1; 0 1] is rotate(31.7) scale(1.618, 0.618) rotate(-58.3), and the
  // symmetric [2 1; 1 1] is rotate(31.7) scale(2.618, 0.382) rotate(-31.7). The singular values
  // are the golden ratio g and 1 / g, squared in the second case, and tan(31.7) = 1 / g.
  double g = (1 + std::sqrt(5.0)) / 2, a = std::atan(1 / g);
  Svd2 s = svd2(Mat2::from_rows(1, 1, 0, 1));
  CHECK_NEAR(s.phi, a, 1e-12);
  CHECK_NEAR(s.theta, a - kPi / 2, 1e-12);
  CHECK_NEAR(s.s1, g, 1e-12);
  CHECK_NEAR(s.s2, 1 / g, 1e-12);
  s = svd2(Mat2::from_rows(2, 1, 1, 1));
  CHECK_NEAR(s.phi, a, 1e-12);
  CHECK_NEAR(s.theta, -a, 1e-12);
  CHECK_NEAR(s.s1, g * g, 1e-12);
  CHECK_NEAR(s.s2, 1 / (g * g), 1e-12);
  // FCG 6.1.5. Scaling by 1.5 along the diagonal is rotate(-45) scale(1.5, 1) rotate(45).
  Mat2 rsr = rotation2x2(-kPi / 4) * Mat2::from_rows(1.5, 0, 0, 1) * rotation2x2(kPi / 4);
  CHECK_NEAR(mat2_dist(rsr, Mat2::from_rows(1.25, -0.25, -0.25, 1.25)), 0, 1e-15);
  // Paeth (FCG 6.1.6). Three shears give a rotation.
  for (double phi : {0.3, 0.7, 2.5, -1.2}) {
    double t = (std::cos(phi) - 1) / std::sin(phi);
    Mat2 h = Mat2::from_rows(1, t, 0, 1), v = Mat2::from_rows(1, 0, std::sin(phi), 1);
    CHECK_NEAR(mat2_dist(h * v * h, rotation2x2(phi)), 0, 1e-14);
  }
}

static void rotations_3d() {
  for (int k = 0; k < 20; ++k) {
    Vec3 axis = normalize(rnd3());
    double angle = rnd(-3, 3);
    Mat4 a = rotate_axis(axis, angle), b = rotate_rodrigues(axis, angle);
    CHECK_CLOSE(a, b, 1e-12);
    CHECK(is_rotation(a));
    CHECK_CLOSE(transform_point(a, axis), axis, 1e-12);  // the axis stays fixed
  }
  CHECK_CLOSE(rotate_axis({0, 0, 1}, 0.4), rotate_z(0.4), 1e-12);
  CHECK_CLOSE(rotate_axis({1, 0, 0}, 0.4), rotate_x(0.4), 1e-12);
  CHECK_CLOSE(rotate_axis({0, 1, 0}, 0.4), rotate_y(0.4), 1e-12);
  CHECK_CLOSE(euler(0.1, 0.2, 0.3), rotate_z(0.1) * rotate_y(0.2) * rotate_x(0.3), 0.0);
  // Rotation about an axis through a point keeps the point fixed.
  Vec3 c(1, 2, 3);
  CHECK_CLOSE(transform_point(rotate_about_point({0, 1, 0}, 1.0, c), c), c, 1e-12);
  // Change of frame and back.
  Vec3 u = normalize(Vec3(1, 1, 0)), v = normalize(Vec3(-1, 1, 0)), w(0, 0, 1), e(4, 5, 6);
  CHECK_CLOSE(frame_to_world(u, v, w, e) * world_to_frame(u, v, w, e), Mat4::identity(), 1e-12);
  CHECK_CLOSE(transform_point(frame_to_world(u, v, w, e), Vec3(0.0)), e, 0.0);
  // Orthonormal basis completion is right-handed.
  for (int k = 0; k < 20; ++k) {
    Vec3 n = normalize(rnd3()), t, b;
    orthonormal_basis(n, t, b);
    CHECK_NEAR(dot(t, b), 0, 1e-12);
    CHECK_NEAR(dot(t, n), 0, 1e-12);
    CHECK_NEAR(length(t), 1, 1e-12);
    CHECK_CLOSE(cross(t, b), n, 1e-12);
  }
}

static void camera() {
  // Camera at the origin looking down -Z: V is the identity.
  CHECK_CLOSE(look_at({0, 0, 0}, {0, 0, -1}, {0, 1, 0}), Mat4::identity(), 1e-15);
  Vec3 eye(3, 2, 5), center(0.5, -1, 0);
  Mat4 v = look_at(eye, center, {0, 1, 0});
  CHECK(is_rotation(v));
  CHECK_CLOSE(transform_point(v, eye), Vec3(0.0), 1e-12);
  Vec3 c = transform_point(v, center);
  CHECK_NEAR(c.x, 0, 1e-12);
  CHECK_NEAR(c.y, 0, 1e-12);
  CHECK_NEAR(c.z, -length(center - eye), 1e-12);
}

static void projections() {
  double l = -2, r = 1, b = -1, t = 3, n = -1, f = -10;
  Mat4 o = orthographic(l, r, b, t, n, f);
  CHECK_CLOSE(transform_point(o, {l, b, n}), Vec3(-1, -1, 1), 1e-14);
  CHECK_CLOSE(transform_point(o, {r, t, f}), Vec3(1, 1, -1), 1e-14);
  // The perspective matrix is -orthographic * projective, the same projective map.
  Mat4 p = perspective(l, r, b, t, n, f), course = o * projective(n, f);
  for (int k = 0; k < 20; ++k) {
    Vec3 q(rnd(-3, 3), rnd(-3, 3), rnd(-12, -0.5));
    Vec4 a = p * Vec4(q, 1), c = course * Vec4(q, 1);
    CHECK_CLOSE(a.xyz() / a.w, c.xyz() / c.w, 1e-12);
    CHECK(a.w > 0);  // in front of the camera
  }
  // The near rectangle maps to z = +1 and the corners of the far plane to the far face.
  Vec4 a = p * Vec4(l, b, n, 1);
  CHECK_CLOSE(a.xyz() / a.w, Vec3(-1, -1, 1), 1e-12);
  Vec4 z = p * Vec4(r * f / n, t * f / n, f, 1);
  CHECK_CLOSE(z.xyz() / z.w, Vec3(1, 1, -1), 1e-12);
  // Larger depth is closer.
  Vec4 near_pt = p * Vec4(0, 0, -2, 1), far_pt = p * Vec4(0, 0, -5, 1);
  CHECK(near_pt.z / near_pt.w > far_pt.z / far_pt.w);
  // Viewport: NDC corners go to the outer edges of the corner pixels, and y is flipped.
  Mat4 vp = viewport(640, 480);
  CHECK_CLOSE(transform_point(vp, {-1, 1, 0.3}), Vec3(-0.5, -0.5, 0.3), 1e-12);
  CHECK_CLOSE(transform_point(vp, {1, -1, 0}), Vec3(639.5, 479.5, 0), 1e-12);
}

static void normals() {
  // After a non-uniform scale the normal matrix keeps normals perpendicular to the surface.
  Mat4 mv = look_at({1, 2, 3}, {0, 0, 0}, {0, 1, 0}) * scale({3, 0.5, 1}) * rotate_z(0.4);
  Mat3 nm = normal_matrix(mv);
  Vec3 n = normalize(Vec3(1, 1, 0)), tangent(1, -1, 0.3);
  tangent = tangent - n * dot(tangent, n);
  CHECK_NEAR(dot(nm * n, transform_direction(mv, tangent)), 0, 1e-12);
  CHECK(std::fabs(dot(upper_left(mv) * n, transform_direction(mv, tangent))) > 1e-3);
}

static void reflection_refraction() {
  Vec3 d = normalize(Vec3(1, -1, 0)), n(0, 1, 0);
  CHECK_CLOSE(reflect(d, n), normalize(Vec3(1, 1, 0)), 1e-15);
  Vec3 t;
  CHECK(refract(d, n, 1 / 1.5, t));
  double sin_i = std::sqrt(1 - dot(d, n) * dot(d, n)), sin_t = std::sqrt(1 - dot(t, n) * dot(t, n));
  CHECK_NEAR(1.0 * sin_i, 1.5 * sin_t, 1e-12);  // Snell's law
  CHECK(!refract(normalize(Vec3(1, -0.2, 0)), n, 1.5, t));  // total internal reflection
}

static void scene_graph() {
  // Hinged pendulum of FCG 12.2, the upper piece with M3 = translate(p) rotate(theta) and the
  // lower one with Md = M3 translate(b) rotate(phi), its hinge at b in the frame of the upper one.
  double theta = 0.4, phi = -0.9, length = 1.3;
  Vec2 p{0.5, 2}, b{0, -1};
  SceneGraph<Mat3> g;
  int upper = g.add(translate2(p) * rotate2(theta));
  int lower = g.add(translate2(b) * rotate2(phi), upper);
  auto world = g.world();
  Mat3 m3 = translate2(p) * rotate2(theta);
  CHECK_CLOSE(world[size_t(upper)], m3, 1e-15);
  CHECK_CLOSE(world[size_t(lower)], m3 * translate2(b) * rotate2(phi), 1e-15);
  // The end of the lower piece, (0, -length) in its frame, by plain trigonometry, the lower hinge at
  // p + R(theta) b and the piece turned by theta + phi.
  auto turn = [](double a, Vec2 v) { return Vec2{std::cos(a) * v.x - std::sin(a) * v.y, std::sin(a) * v.x + std::cos(a) * v.y}; };
  Vec2 hinge = p + turn(theta, b), tip = hinge + turn(theta + phi, {0, -length});
  CHECK_CLOSE(transform_point2(world[size_t(lower)], {0, -length}), tip, 1e-14);

  // The ferry, the car on its deck and two wheels, M0, M0 M1, M0 M1 M2 and M0 M1 M3.
  Mat4 m[4] = {translate({3, 0, 1}) * rotate_y(0.3), translate({0, 0.5, -0.2}) * rotate_y(-1.1),
               translate({0.4, -0.2, 0.3}) * rotate_z(0.8), translate({-0.4, -0.2, 0.3}) * rotate_z(0.8)};
  SceneGraph<Mat4> ferry;
  int hull = ferry.add(m[0]);
  int car = ferry.add(m[1], hull);
  int left = ferry.add(m[2], car), right = ferry.add(m[3], car);
  auto w = ferry.world();
  CHECK_CLOSE(w[size_t(car)], m[0] * m[1], 1e-15);
  CHECK_CLOSE(w[size_t(left)], m[0] * m[1] * m[2], 1e-15);
  CHECK_CLOSE(w[size_t(right)], m[0] * m[1] * m[3], 1e-15);
  // push and pop work on the right of the product.
  MatrixStack<Mat4> stack;
  stack.push(m[0]), stack.push(m[1]), stack.push(m[2]);
  CHECK(stack.depth() == 3);
  CHECK_CLOSE(stack.top(), m[0] * m[1] * m[2], 1e-15);
  stack.pop();
  CHECK_CLOSE(stack.top(), m[0] * m[1], 1e-15);
  stack.pop(), stack.pop(), stack.pop();  // the identity at the bottom stays
  CHECK(stack.depth() == 0);
  CHECK_CLOSE(stack.top(), Mat4::identity(), 0);
}

int main() {
  inverses();
  transforms_2d();
  svd();
  book_decompositions();
  rotations_3d();
  camera();
  projections();
  normals();
  reflection_refraction();
  scene_graph();
  return check::summary("math");
}
