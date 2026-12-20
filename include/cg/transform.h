// Affine transformations in 2D and 3D with homogeneous coordinates, the camera transformation,
// the projections and the viewport transformation (FCG chapters 6 and 7), and the matrix stack and
// scene graph of FCG 12.2.
//
// Conventions of FCG: the camera looks down -Z, the near and far planes are the negative
// z coordinates n > f, and the canonical volume is [-1, 1]^3 with the near plane at z = +1, so a
// larger depth is closer to the camera.
#pragma once

#include <vector>

#include "cg/math.h"

namespace cg {

// 2D, as 3x3 matrices acting on (x, y, 1).
Mat3 translate2(Vec2 t);
Mat3 rotate2(double angle);
Mat3 scale2(Vec2 s);
// x' = x + kx y and y' = y + ky x.
Mat3 shear2(double kx, double ky);
Mat3 reflect2_x();  // across the x axis, y -> -y
Mat3 reflect2_y();  // across the y axis, x -> -x
// Scale, then rotate, then translate, M = T R S.
Mat3 trs2(Vec2 position, double rotation, double scale);
Vec2 transform_point2(const Mat3& m, Vec2 p);
Vec2 transform_direction2(const Mat3& m, Vec2 d);

// Singular value decomposition of a 2x2 matrix as two rotations around a scale,
// A = R(phi) diag(s1, s2) R(theta), with s1 >= |s2|. A negative s2 means that A has a
// reflection. Any linear map of the plane, a shear in particular, is a rotation, a non-uniform
// scale and another rotation.
struct Svd2 {
  double phi = 0, s1 = 1, s2 = 1, theta = 0;
};
Svd2 svd2(const Mat2& a);
Mat2 rotation2x2(double angle);
Mat2 compose(const Svd2& s);

// 3D, as 4x4 matrices acting on (x, y, z, 1).
Mat4 translate(Vec3 t);
Mat4 scale(Vec3 s);
Mat4 rotate_x(double angle);
Mat4 rotate_y(double angle);
Mat4 rotate_z(double angle);
// Rotation about a unit axis through the origin. A basis u, v, w with w = axis is rotated onto
// x, y, z, the rotation about z is applied and the basis is rotated back, R = B^T Rz B.
Mat4 rotate_axis(Vec3 axis, double angle);
// The same rotation with Rodrigues' formula, R = cos I + sin [a]x + (1 - cos) a a^T.
Mat4 rotate_rodrigues(Vec3 axis, double angle);
// Euler angles, R = Rz(roll) Ry(yaw) Rx(pitch).
Mat4 euler(double roll, double yaw, double pitch);
// Rotation about an axis through the point c, T(c) R T(-c).
Mat4 rotate_about_point(Vec3 axis, double angle, Vec3 c);
// Change of frame. frame_to_world takes coordinates in the frame (u, v, w, origin e) to world
// coordinates, and world_to_frame is its inverse, the transpose of the rotation then -e.
Mat4 frame_to_world(Vec3 u, Vec3 v, Vec3 w, Vec3 e);
Mat4 world_to_frame(Vec3 u, Vec3 v, Vec3 w, Vec3 e);

// Camera (view) transformation V = R T, with T the translation by -eye and R the matrix whose
// rows are the camera basis, -w = normalize(center - eye), u = normalize(-w x up), v = u x -w.
Mat4 look_at(Vec3 eye, Vec3 center, Vec3 up);
// Maps the box [l, r] x [b, t] x [f, n] of camera space onto the canonical volume.
Mat4 orthographic(double l, double r, double b, double t, double n, double f);
// Projective transformation of FCG chapter 7, which squeezes the frustum into a box. Its last row
// is (0, 0, 1, 0), so w' = z.
Mat4 projective(double n, double f);
// orthographic(l, r, b, t, n, f) * projective(n, f) times -1. Both represent the same projective
// map and give the same normalized device coordinates, but the product of FCG leaves w = z < 0
// in front of the camera, and a GPU clips to the points with w > 0.
Mat4 perspective(double l, double r, double b, double t, double n, double f);
// Symmetric frustum from the vertical field of view and the aspect ratio width / height,
// with n and f the (negative) z coordinates of the near and far planes.
Mat4 perspective_fov(double fovy, double aspect, double n, double f);
// From normalized device coordinates to pixels. The y axis is flipped because rows grow
// downwards, and z is kept for the depth buffer, x_s = (w/2) x + (w-1)/2, y_s = -(h/2) y + (h-1)/2.
Mat4 viewport(int width, int height);
// Normals are transformed by the inverse transpose of the linear part of the model-view matrix,
// so that they stay perpendicular to the transformed surface.
Mat3 normal_matrix(const Mat4& model_view);

// Matrix stack (FCG 12.2). push(A) multiplies the active matrix by A on the right and pop() undoes
// the last push, so push(M0), push(M1), push(M2) leave M = M0 M1 M2 and a pop leaves M0 M1. M is
// Mat3 for 2D and Mat4 for 3D.
template <class M>
class MatrixStack {
 public:
  MatrixStack() : stack_{M::identity()} {}
  void push(const M& m) { stack_.push_back(stack_.back() * m); }
  void pop() {
    if (stack_.size() > 1) stack_.pop_back();
  }
  const M& top() const { return stack_.back(); }
  size_t depth() const { return stack_.size() - 1; }

 private:
  std::vector<M> stack_;
};

// Scene graph (FCG 12.2). Each node keeps its transform relative to its parent, and an object is
// drawn with the product of the matrices on the path from the root down to its node. world() gets
// all of them with the book's traversal, push(M_local), use the active matrix, visit the children
// and pop().
template <class M>
struct SceneGraph {
  std::vector<M> local;
  std::vector<int> parent;  // -1 for a root

  int add(const M& m, int parent_node = -1) {
    local.push_back(m);
    parent.push_back(parent_node);
    return int(local.size()) - 1;
  }

  std::vector<M> world() const {
    std::vector<std::vector<int>> children(local.size());
    for (size_t i = 0; i < local.size(); ++i)
      if (parent[i] >= 0) children[size_t(parent[i])].push_back(int(i));
    std::vector<M> out(local.size(), M::identity());
    MatrixStack<M> stack;
    auto traverse = [&](auto&& self, int node) -> void {
      stack.push(local[size_t(node)]);
      out[size_t(node)] = stack.top();
      for (int c : children[size_t(node)]) self(self, c);
      stack.pop();
    };
    for (size_t i = 0; i < local.size(); ++i)
      if (parent[i] < 0) traverse(traverse, int(i));
    return out;
  }
};

}  // namespace cg
