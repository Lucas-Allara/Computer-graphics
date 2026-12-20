// Marching cubes (Lorensen and Cline 1987). Each cell of the grid compares the field at its
// eight corners with the level, which gives one of 2^8 = 256 cases. A table lists for every case
// the edges where the surface crosses and how to join those crossings into triangles.
#pragma once

#include "cg/implicit.h"
#include "cg/mesh.h"

namespace cg {

// Corners of a cell, 0 = (0,0,0), 1 = (1,0,0), 2 = (1,1,0), 3 = (0,1,0), 4 = (0,0,1),
// 5 = (1,0,1), 6 = (1,1,1), 7 = (0,1,1), and its twelve edges as pairs of corners, each from the
// lower to the higher coordinate.
extern const int kCubeCorners[8][3];
extern const int kCubeEdges[12][2];

// Case of a cell, with bit i set when the value at corner i is below the level.
int cube_case(const double values[8], double level);
// Triangles of a case as triples of edge indices, ending in -1.
const int* case_triangles(int c);
// Where the field crosses the level on the edge p0 -> p1, by linear interpolation,
// t = (level - v0) / (v1 - v0).
Vec3 interpolate_edge(Vec3 p0, Vec3 p1, double v0, double v1, double level);

struct MarchingCubesResult {
  Mesh mesh;
  int active_cells = 0;  // cells whose case is neither 0 nor 255
};

// The crossing on an edge is computed once and shared by the four cells around it, so the mesh is
// welded without searching for equal positions. Triangles that collapse because the field equals
// the level at a corner are dropped. inside_below states which side is the inside, true for an SDF
// (negative inside) and false for a field of blobs, and the triangles face the outside.
MarchingCubesResult marching_cubes(const Grid& grid, double level, bool inside_below);

}  // namespace cg
