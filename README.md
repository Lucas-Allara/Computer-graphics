# Computer graphics in C++

A rendering engine in C++ and Vulkan, with a rasterizer, a ray tracer and a path tracer on the GPU, and the library of graphics algorithms it is built on.

Lucas Allara · Computer Graphics, Universidad Torcuato Di Tella · December 2026

[The engine](#the-engine) &nbsp;·&nbsp; [The library](#the-library)

<p align="center">
  <img src="figures/readme/hero.jpg" width="100%" alt="Six images of the engine, Spot between a chrome sphere and a marble torus in the raster, the shapes scene with silhouette and crease lines, a cube whose faces were given three materials, a glass sphere and a tinted glass block in the ray tracer, the first scene with depth of field and a glossy sphere, and a Cornell box path traced">
</p>

## About

The repository implements the topics of the Computer Graphics course at Universidad Torcuato Di Tella as a single rendering engine. A scene of meshes, lights and materials is drawn by one of three renderers, which can be switched at any moment. The first is a rasterizer on the graphics pipeline of Vulkan, the second a Whitted ray tracer with distribution effects and the third a path tracer, both in compute shaders. Every parameter of the scene and of the renderers sits in a panel next to the image, and the image follows each change.

Under the engine there is a C++17 library with one header per topic, from transformations and textures to curves, implicit surfaces, meshes and path tracing. The engine builds its meshes with it, from Bezier and NURBS surfaces, profiles swept by curves, marching cubes over distance fields and Catmull-Clark subdivision. The tracers traverse the bounding volume hierarchy that the library builds, copied into GPU buffers, and the shaders follow the shading and reflection models of the library. The library keeps its own ray tracer and path tracer on the CPU, and nine test programs check it.

The library follows the conventions of *Fundamentals of Computer Graphics* (Marschner and Shirley, fourth edition), with the camera looking down −z, and most of its headers cite the chapters of the book they follow.

## The engine

The panel on the left holds the scene, the renderer and its settings, the lights, the objects, the materials, the camera and the output, and the scene is drawn on the right. The raster draws a new image after each change, and the tracers start over and add samples until they reach their limit.

| renderer | content |
|:--|:--|
| raster | flat, Gouraud or Phong interpolation, Lambert, Phong, Blinn-Phong, toon and cool-to-warm shading, a shadow map with percentage-closer filtering, the painter's algorithm in place of the depth buffer, wireframe and silhouette and crease lines, and views of the normals, the texture coordinates, the depth and the texture level |
| ray tracer | Whitted ray tracing with shadow rays, mirrors, and glass with the Fresnel term and Beer's law, plus glossy reflection, soft shadows, depth of field and motion blur by sampling, and a view of the boxes and triangles tested per pixel |
| path tracer | uniform or cosine sampling of the hemisphere, light sampling of the emissive triangles and spheres, the latter by area or by the cone they subtend, the coupled and Ashikhmin-Shirley models, glass, and accumulation up to a sample limit |

The objects are models read from OBJ, OFF or STL files under `assets/`, primitives, a Bezier patch, a NURBS torus, a seashell, metaballs and CSG trees meshed by marching cubes, and surfaces of revolution and extrusions. The profile of a swept surface is drawn in the panel, where its control points can be dragged. It can be a Bezier curve, a B-spline, a NURBS curve, a cardinal spline or a natural cubic. A ctrl+click grows a region of faces from the face under the cursor, over the half-edge structure of the mesh, across the edges whose two faces differ by less than an angle limit. The panel then gives that region its own material.

Materials combine a color and a shading model with a procedural texture, which is a checkerboard, a grid or marble from solid noise, under planar, spherical or cylindrical mapping. They also take a bump map and the mirror, gloss, transparency, emission and BRDF that the tracers use. Textures are filtered as nearest, bilinear, trilinear or anisotropic, and the tracers choose the level of the mipmap from the width of a ray cone. Four scenes come with the engine. `showcase` has Spot, a chrome sphere and a marble torus, `shapes` one object of each kind, `optics` glass and polished metal under a sun with a penumbra, and `Cornell box` a room open towards the camera and lit only by its ceiling panel.

<p align="center">
  <img src="figures/readme/viewer.jpg" width="100%" alt="The window of the engine with the panel on the left, showing the scene, the samples, the ray tracer, the textures, the lights, the objects, the materials and the camera, and the optics scene in the ray tracer on the right">
</p>
<p align="center"><sub>The optics scene in the ray tracer, with the panel on the left.</sub></p>

| input | action |
|:--|:--|
| left drag | orbit |
| right drag or wheel | zoom |
| middle drag | pan |
| <kbd>Ctrl</kbd> + click | select the region of faces around the face under the cursor |
| drag on a point of a profile | move that control point of the swept surface |
| <kbd>Q</kbd> or <kbd>Esc</kbd> | quit |

```bash
./build/cg_engine                                            # showcase in the raster
./build/cg_engine --scene optics --set renderer=ray-tracer
./build/cg_engine --scene "Cornell box" --set renderer=path-tracer --set samples.limit=4096
./build/cg_engine --scene shapes --set vase.curve=NURBS --set raster.lines=wireframe
./build/cg_engine --scene optics --set renderer=ray-tracer --set trace.view=cost --out cost.png --size 1600x900
SDL_VIDEODRIVER=offscreen ./build/cg_engine --scene showcase --shot window.png
```

`--set NAME=VALUE` changes a parameter of the panel before the first frame. The name joins the section and the label with a dot and replaces spaces with dashes, as in `raster.shadow-filter` or `Spot.texture`, and the scene and the camera take the label alone, as in `renderer` or `distance`. Colors and vectors take `x,y,z` or one number for the three. `--pick X,Y` selects as a ctrl+click at those fractions of the width and height of the image, `--assign` gives the selection its material and `--deselect` clears it. `--out FILE` renders the scene alone without a window, at the size of `--size`. `--shot FILE` writes the whole window once the tracer has reached its limit, also without a display under `SDL_VIDEODRIVER=offscreen`. `--ui-scale S` enlarges the panel on dense screens and `--validation` turns on the validation layer of Vulkan.

## Building

| part | needs |
|:--|:--|
| the library and the tests | CMake 3.16 and a C++17 compiler, with OpenMP when it is found |
| the engine | Vulkan 1.3, glslc and SDL2 |
| the images of this page | Python 3 with pillow and pypdfium2, and the Montserrat fonts |

```bash
cmake -S . -B build && cmake --build build -j
ctest --test-dir build          # 9 tests, about 3 s
```

stb and Dear ImGui are in `third_party/`, so the configuration downloads nothing. The shaders are compiled to SPIR-V with glslc and embedded in the binary. Without Vulkan, glslc or SDL2, CMake builds the library and the tests alone. The engine runs from the root of the repository, where it finds Spot, and was developed on Linux.

## The library

| header | content |
|:--|:--|
| `cg/math.h`, `cg/transform.h` | vectors and column-major matrices, 2D and 3D transformations, the SVD of 2 × 2 matrices, the camera and the projections, the matrix stack and the scene graph |
| `cg/image.h` | images, PNG files, sRGB, MSE and PSNR |
| `cg/shading.h` | Phong, Blinn-Phong, toon and Gooch shading, lights and the sky as an environment map |
| `cg/texture.h` | mipmaps, nearest, bilinear, trilinear and anisotropic filtering, wrap modes, planar, spherical and cylindrical mapping, cubemaps, bump and displacement maps and solid noise |
| `cg/mesh.h`, `cg/halfedge.h` | OBJ, OFF and STL files, primitives, strips and fans, silhouettes and creases, and the half-edge, triangle-neighbor and winged-edge structures with orientation, topology and region growing |
| `cg/curves.h` | Bezier curves, curvature, continuity, rational curves, B-splines, NURBS, basis matrices, Hermite, cardinal and natural cubics, Lagrange interpolation and arc length |
| `cg/implicit.h`, `cg/marching_cubes.h`, `cg/surfaces.h` | distance fields, CSG, smooth blending, metaball kernels, R-functions, twist and bend, marching cubes, tessellation, Bezier and NURBS surfaces and Catmull-Clark subdivision |
| `cg/raytrace.h`, `cg/spatial.h` | intersections, sphere tracing, the BVH, CSG, instancing and the Whitted ray tracer with distribution ray tracing, the uniform grid, the kd-tree and the BSP tree for visibility |
| `cg/pathtrace.h`, `cg/brdf.h`, `cg/scenes.h` | hemisphere sampling, path tracing with light sampling, spherical and nondiffuse luminaires, particle tracing, tone mapping, Schlick's Fresnel term, the coupled and Ashikhmin-Shirley models, and the scenes of the tests |

## Reproducing the figures

The images of this page come from the engine. `scripts/readme_figures.py` renders the six scenes with `--out` and the window with `--shot` under `SDL_VIDEODRIVER=offscreen`, so it needs no display. It takes Montserrat from where `kpsewhich` finds it or from the TinyTeX tree in the home directory, and it writes `figures/readme/` in about a minute.

```bash
python -m venv .venv
.venv/bin/pip install pillow pypdfium2
.venv/bin/python scripts/readme_figures.py
```

## Repository layout

```
Computer-graphics/
├── engine/       the window, the Vulkan context, the scene, the panel and the three renderers
├── shaders/      GLSL of the raster, the ray tracer, the path tracer and the display pass
├── include/cg/   the library, one header per topic
├── src/          the implementation of each header
├── tests/        tests of each module, some with the numerical examples of the book
├── scripts/      the images of this page
├── assets/       Spot, the model of the scenes
├── figures/      readme/, with the images of this page, and the logo of the university
└── third_party/  stb_image, stb_image_write, Dear ImGui with its SDL2 and Vulkan backends and the license of three.js
```

## Credits and license

The code of this repository is under the MIT license ([`LICENSE`](LICENSE)), and [`CITATION.cff`](CITATION.cff) describes it. The topics are those of the course, whose activities are in [LIA-DiTella/computacion-grafica-2c-2026](https://github.com/LIA-DiTella/computacion-grafica-2c-2026). The table of marching cubes is the one of Cory Gene Bloyd and Paul Bourke as published in three.js (MIT, [`third_party/LICENSE-three.txt`](third_party/LICENSE-three.txt)).

Spot is by Keenan Crane, who released it under CC0 ([`assets/spot/LICENSE.txt`](assets/spot/LICENSE.txt)). stb_image and stb_image_write are by Sean Barrett, in the public domain or under the MIT license, and Dear ImGui is by Omar Cornut under the MIT license ([`third_party/imgui/LICENSE.txt`](third_party/imgui/LICENSE.txt)). The license of the repository does not cover the logo of the university in `figures/`.
