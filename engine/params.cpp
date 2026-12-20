#include "params.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "imgui.h"

namespace engine {

Param choice(const char* label, int& v, std::vector<const char*> names) {
  Param p{Param::Choice, label, &v};
  p.names = std::move(names);
  return p;
}

Param number(const char* label, double& v, double lo, double hi, bool log, const char* format) {
  Param p{Param::Number, label, &v};
  p.lo = lo, p.hi = hi, p.log = log, p.format = format;
  return p;
}

Param integer(const char* label, int& v, int lo, int hi) {
  Param p{Param::Integer, label, &v};
  p.lo = lo, p.hi = hi;
  return p;
}

Param angle(const char* label, double& radians, double lo_degrees, double hi_degrees) {
  Param p{Param::Angle, label, &radians};
  p.lo = lo_degrees, p.hi = hi_degrees;
  return p;
}

Param toggle(const char* label, bool& v) { return {Param::Toggle, label, &v}; }
Param color(const char* label, cg::Vec3& v) { return {Param::Color, label, &v}; }
Param vector(const char* label, cg::Vec3& v, float speed) {
  Param p{Param::Vector, label, &v};
  p.speed = speed;
  return p;
}

bool edit(const Param& p) {
  switch (p.kind) {
    case Param::Choice:
      return ImGui::Combo(p.label, static_cast<int*>(p.value), p.names.data(), int(p.names.size()));
    case Param::Number:
      return ImGui::SliderScalar(p.label, ImGuiDataType_Double, p.value, &p.lo, &p.hi, p.format,
                                 p.log ? ImGuiSliderFlags_Logarithmic : 0);
    case Param::Integer:
      return ImGui::SliderInt(p.label, static_cast<int*>(p.value), int(p.lo), int(p.hi));
    case Param::Angle: {
      double& r = *static_cast<double*>(p.value);
      double d = cg::degrees(r);
      if (!ImGui::SliderScalar(p.label, ImGuiDataType_Double, &d, &p.lo, &p.hi, "%.0f deg")) return false;
      r = cg::radians(d);
      return true;
    }
    case Param::Toggle:
      return ImGui::Checkbox(p.label, static_cast<bool*>(p.value));
    case Param::Color:
    case Param::Vector: {
      cg::Vec3& v = *static_cast<cg::Vec3*>(p.value);
      float f[3] = {float(v.x), float(v.y), float(v.z)};
      bool changed = p.kind == Param::Color ? ImGui::ColorEdit3(p.label, f, ImGuiColorEditFlags_Float)
                                            : ImGui::DragFloat3(p.label, f, p.speed);
      if (changed) v = cg::Vec3(f[0], f[1], f[2]);
      return changed;
    }
  }
  return false;
}

namespace {

std::string dashed(const char* s) {
  std::string r = s;
  for (char& c : r)
    if (c == ' ') c = '-';
  return r;
}

bool parse_number(const std::string& s, double& out) {
  char* end = nullptr;
  out = std::strtod(s.c_str(), &end);
  return !s.empty() && *end == '\0';
}

}  // namespace

bool assign(const Param& p, const std::string& value) {
  double x;
  switch (p.kind) {
    case Param::Choice: {
      for (size_t i = 0; i < p.names.size(); ++i)
        if (dashed(p.names[i]) == value) return *static_cast<int*>(p.value) = int(i), true;
      if (!parse_number(value, x) || x < 0 || x >= double(p.names.size())) return false;
      *static_cast<int*>(p.value) = int(x);
      return true;
    }
    case Param::Number:
    case Param::Angle:
      if (!parse_number(value, x)) return false;
      *static_cast<double*>(p.value) = p.kind == Param::Angle ? cg::radians(x) : x;
      return true;
    case Param::Integer:
      if (!parse_number(value, x)) return false;
      *static_cast<int*>(p.value) = int(x);
      return true;
    case Param::Toggle:
      if (value != "true" && value != "false") return false;
      *static_cast<bool*>(p.value) = value == "true";
      return true;
    case Param::Color:
    case Param::Vector: {
      cg::Vec3 v;
      const int n = std::sscanf(value.c_str(), "%lf,%lf,%lf", &v.x, &v.y, &v.z);
      if (n == 1) v = cg::Vec3(v.x);
      if (n != 1 && n != 3) return false;
      *static_cast<cg::Vec3*>(p.value) = v;
      return true;
    }
  }
  return false;
}

std::string param_name(const Section& s, const Param& p) {
  return s.prefix.empty() ? dashed(p.label) : dashed(s.prefix.c_str()) + "." + dashed(p.label);
}

}  // namespace engine
