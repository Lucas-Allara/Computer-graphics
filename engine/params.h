// Named values of the engine, so that the panel and --set edit the same fields. A parameter
// points at its field; the panel draws a widget for it and --set NAME=VALUE parses VALUE into it.
#pragma once

#include <functional>
#include <string>
#include <vector>

#include "cg/math.h"

namespace engine {

struct Param {
  enum Kind { Choice, Number, Integer, Angle, Toggle, Color, Vector };
  Kind kind;
  const char* label;
  void* value;
  std::vector<const char*> names;  // of a choice
  double lo = 0, hi = 1;           // of a number, an integer or an angle in degrees
  bool log = false;
  const char* format = "%.2f";
  float speed = 0.02f;    // of a vector dragged with the mouse
  bool geometry = false;  // changes the mesh of an object
};

Param choice(const char* label, int& v, std::vector<const char*> names);
Param number(const char* label, double& v, double lo, double hi, bool log = false, const char* format = "%.2f");
Param integer(const char* label, int& v, int lo, int hi);
Param angle(const char* label, double& radians, double lo_degrees, double hi_degrees);
Param toggle(const char* label, bool& v);
Param color(const char* label, cg::Vec3& v);
Param vector(const char* label, cg::Vec3& v, float speed = 0.02f);

// A group of parameters under a title. The name of a parameter for --set is its label after the
// prefix and a dot, when there is a prefix, with dashes for spaces, as in Spot.texture=marble. Sections of a
// group, such as the materials, fold under tree nodes below the title of the group.
struct Section {
  std::string title;
  std::string prefix;
  std::vector<Param> params;
  std::string group;
  // Called after a change, with whether any changed parameter has the geometry flag.
  std::function<void(bool geometry)> changed;
  // A widget drawn after the parameters, true when it changed the geometry.
  std::function<bool()> extra;
  bool shown = true;    // in the panel; --set reaches it either way
  bool restart = true;  // whether a change drops the samples that the tracers added up
};

// The widget of the parameter; true when it changed.
bool edit(const Param& p);
// A choice takes a name with dashes for spaces or an index, a toggle true or false, an angle
// degrees, and colors and vectors three numbers separated by commas, or one for all three.
bool assign(const Param& p, const std::string& value);
std::string param_name(const Section& s, const Param& p);

}  // namespace engine
