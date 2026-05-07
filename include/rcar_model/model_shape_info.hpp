#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace rcar_model
{

// Role of an input slot. Only IMAGE triggers the NCHW/NHWC heuristic.
enum class InputRole
{
  IMAGE = 0,
  TEXT,
  STATE,
  EMBEDDING,
  GENERIC,
};

struct ModelShapeInfo
{
  std::vector<int64_t> input_shape;
  std::vector<std::vector<int64_t>> output_shapes;
  std::string input_dtype;
  std::vector<std::string> output_dtypes;
  bool input_nchw = true;

  InputRole role = InputRole::IMAGE;

  struct Quant
  {
    float scale = 1.f;
    int zero_point = 0;
    bool present = false;
  };

  Quant input_quant;
  std::vector<Quant> output_quant;

  int input_channels() const
  {
    if (input_shape.size() < 4) return 0;
    return input_nchw ? static_cast<int>(input_shape[1]) : static_cast<int>(input_shape[3]);
  }

  int input_height() const
  {
    if (input_shape.size() < 4) return 0;
    return input_nchw ? static_cast<int>(input_shape[2]) : static_cast<int>(input_shape[1]);
  }

  int input_width() const
  {
    if (input_shape.size() < 4) return 0;
    return input_nchw ? static_cast<int>(input_shape[3]) : static_cast<int>(input_shape[2]);
  }
};

}  // namespace rcar_model
