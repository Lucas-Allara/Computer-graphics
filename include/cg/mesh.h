// Indexed meshes, file formats and primitives (FCG 12.1).
#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "cg/math.h"

namespace cg {

// Triangle mesh as the GPU wants it, one array per vertex attribute and a list of index triples.
// normals and uvs are either empty or as long as positions.
struct Mesh {
  std::vector<Vec3> positions;
  std::vector<Vec3> normals;
  std::vector<Vec2> uvs;
  std::vector<std::array<uint32_t, 3>> triangles;
};

// Polygon mesh, a list of vertices and a list of faces with any number of vertices each.
struct PolyMesh {
  std::vector<Vec3> positions;
  std::vector<std::vector<uint32_t>> faces;
};

// OBJ keeps separate indices for positions, texture coordinates and normals, so every distinct
// combination becomes a vertex of the Mesh. Polygons are split into fans, and v is replaced by
// 1 - v because OBJ puts the origin of the texture at the bottom left.
Mesh load_obj(const std::string& path);
PolyMesh load_obj_polygons(const std::string& path);
void save_obj(const Mesh& mesh, const std::string& path);
void save_obj(const PolyMesh& mesh, const std::string& path);
PolyMesh load_off(const std::string& path);
void save_off(const PolyMesh& mesh, const std::string& path);
// STL stores three positions per triangle and no indices, so loading welds the positions that
// agree up to a millionth of the size of the model.
// Both the ASCII and the binary variants are read, and the binary one is written.
Mesh load_stl(const std::string& path);
void save_stl(const Mesh& mesh, const std::string& path);

// The triangles as one flat array of indices, the element buffer of drawElements.
std::vector<uint32_t> index_buffer(const Mesh& mesh);

PolyMesh to_poly(const Mesh& mesh);
// Merges vertices whose positions agree up to eps, such as the copies along the seam of a
// parametrization, and drops the faces that collapse.
PolyMesh weld(const Mesh& mesh, double eps = 1e-9);
// Quads and other polygons to triangles, as fans from the first vertex of each face.
Mesh triangulate(const PolyMesh& mesh);

Vec3 face_normal(const Mesh& mesh, size_t triangle);
// Normal of each vertex as the sum of the cross products of its triangles, which weights every
// triangle by its area.
void compute_vertex_normals(Mesh& mesh);
// Gives every triangle its own three vertices with the normal of the face, for flat shading.
Mesh unweld(const Mesh& mesh);
// Line drawing of FCG 10.3.1, as pairs of vertex indices for Lines. An edge shared by two
// triangles with normals n0 and n1 is a silhouette seen from eye when (e.n0)(e.n1) <= 0, with e
// the vector from the edge to the eye, and a crease when n0.n1 <= crease_cos. Vertices are
// matched by index, so the mesh has to share them between neighboring triangles. eye is given in
// the coordinates of the mesh.
std::vector<uint32_t> feature_edges(const Mesh& mesh, Vec3 eye, double crease_cos);
// Translates and scales the mesh so that its bounding box is centered at the origin and its
// longest side measures 2.
void normalize_to_unit_box(std::vector<Vec3>& positions);

// Grid of (nu + 1) x (nv + 1) vertices from a parametrization over [0, 1]^2 that gives the
// position and the normal at (u, v), with texture coordinates (u, v) and each triangle turned to
// agree with the normals. Triangles that collapse, as at the poles of a sphere, are dropped.
Mesh grid_mesh(int nu, int nv, const std::function<void(double, double, Vec3&, Vec3&)>& f);

// Primitives with normals and texture coordinates.
Mesh make_cube();
Mesh make_uv_sphere(int slices, int stacks);
Mesh make_torus(double major_radius, double minor_radius, int segments, int sides);
Mesh make_plane(double half_size, int cells);

// Triangle strips and fans (FCG 12.1.3). grid_strip gives the strip of a grid of
// (cols + 1) x (rows + 1) vertices, one row after the other, joined by degenerate triangles.
std::vector<uint32_t> grid_strip(int cols, int rows);
// Triangles of a strip or a fan. As in FCG and OpenGL, the strip gives (0, 1, 2), (2, 1, 3),
// (2, 3, 4), ..., with the odd triangles reordered to keep their orientation. CGPP 14.5 uses the
// opposite winding for the same sequence, (0, 2, 1), (1, 2, 3), ... Degenerate triangles of a
// strip are dropped.
std::vector<std::array<uint32_t, 3>> strip_to_triangles(const std::vector<uint32_t>& strip);
std::vector<std::array<uint32_t, 3>> fan_to_triangles(const std::vector<uint32_t>& fan);

}  // namespace cg
