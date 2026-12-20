cmake_minimum_required(VERSION 3.16)
project(computer_graphics CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(OpenMP)

# The library: geometry, meshes, curves and surfaces, and the CPU reference of the ray and path
# tracers, which the tests check.
add_library(cg
  src/image.cpp
  src/transform.cpp
  src/texture.cpp
  src/shading.cpp
  src/mesh.cpp
  src/halfedge.cpp
  src/spatial.cpp
  src/brdf.cpp
  src/implicit.cpp
  src/marching_cubes.cpp
  src/surfaces.cpp
  src/raytrace.cpp
  src/pathtrace.cpp
  src/scenes.cpp)
target_include_directories(cg PUBLIC include)
target_include_directories(cg SYSTEM PRIVATE third_party/stb)
target_compile_options(cg PRIVATE -Wall -Wextra)
if(OpenMP_CXX_FOUND)
  target_link_libraries(cg PUBLIC OpenMP::OpenMP_CXX)
endif()

enable_testing()
foreach(t math texture curves mesh surfaces raytrace pathtrace spatial brdf)
  add_executable(test_${t} tests/test_${t}.cpp)
  target_link_libraries(test_${t} PRIVATE cg)
  target_compile_options(test_${t} PRIVATE -Wall -Wextra)
  add_test(NAME ${t} COMMAND test_${t} WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
endforeach()

# The engine needs Vulkan, glslc and SDL2; without them the library and the tests are built alone.
# The shaders are compiled to SPIR-V and embedded in the binary.
find_package(Vulkan QUIET)
find_program(GLSLC glslc)
find_package(SDL2 QUIET)
if(Vulkan_FOUND AND GLSLC AND SDL2_FOUND)
  file(GLOB CG_GLSL ${CMAKE_SOURCE_DIR}/shaders/*.glsl)
  set(CG_SPV)
  foreach(sh raster.vert raster.frag shadow.vert background.vert background.frag lines.vert lines.frag display.comp
          whitted.comp path.comp)
    string(REPLACE "." "_" name ${sh})
    set(out ${CMAKE_BINARY_DIR}/shaders/${name}.inc)
    add_custom_command(OUTPUT ${out}
      COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_BINARY_DIR}/shaders
      COMMAND ${GLSLC} -O --target-env=vulkan1.3 -mfmt=c ${CMAKE_SOURCE_DIR}/shaders/${sh} -o ${out}
      DEPENDS ${CMAKE_SOURCE_DIR}/shaders/${sh} ${CG_GLSL}
      COMMENT "Compiling shaders/${sh}")
    list(APPEND CG_SPV ${out})
  endforeach()

  add_library(imgui STATIC
    third_party/imgui/imgui.cpp
    third_party/imgui/imgui_draw.cpp
    third_party/imgui/imgui_tables.cpp
    third_party/imgui/imgui_widgets.cpp
    third_party/imgui/backends/imgui_impl_sdl2.cpp
    third_party/imgui/backends/imgui_impl_vulkan.cpp)
  target_include_directories(imgui SYSTEM PUBLIC third_party/imgui third_party/imgui/backends)
  target_link_libraries(imgui PUBLIC SDL2::SDL2 Vulkan::Vulkan)

  add_executable(cg_engine
    engine/main.cpp
    engine/app.cpp
    engine/engine.cpp
    engine/gpu.cpp
    engine/params.cpp
    engine/raster.cpp
    engine/resources.cpp
    engine/scene.cpp
    engine/shapes.cpp
    engine/tracer.cpp
    ${CG_SPV})
  target_include_directories(cg_engine PRIVATE engine ${CMAKE_BINARY_DIR}/shaders)
  target_link_libraries(cg_engine PRIVATE cg imgui)
  # Vulkan structures are initialized as T x{sType}, which leaves the other fields zero on purpose.
  target_compile_options(cg_engine PRIVATE -Wall -Wextra -Wno-missing-field-initializers)
else()
  message(STATUS "Vulkan, glslc or SDL2 not found: the engine is not built")
endif()
