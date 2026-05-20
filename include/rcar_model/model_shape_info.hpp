// ********************************************************************************************************************
// Copyright [2026] Renesas Electronics Corporation and/or its licensors. All Rights Reserved.
//
// The contents of this file (the "contents") are proprietary and confidential to Renesas Electronics Corporation
// and/or its licensors ("Renesas") and subject to statutory and contractual protections.
//
// Unless otherwise expressly agreed in writing between Renesas and you: 1) you may not use, copy, modify, distribute,
// display, or perform the contents; 2) you may not use any name or mark of Renesas for advertising or publicity
// purposes or in connection with your use of the contents; 3) RENESAS MAKES NO WARRANTY OR REPRESENTATIONS ABOUT THE
// SUITABILITY OF THE CONTENTS FOR ANY PURPOSE; THE CONTENTS ARE PROVIDED "AS IS" WITHOUT ANY EXPRESS OR IMPLIED
// WARRANTY, INCLUDING THE IMPLIED WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE, AND
// NON-INFRINGEMENT; AND 4) RENESAS SHALL NOT BE LIABLE FOR ANY DIRECT, INDIRECT, SPECIAL, OR CONSEQUENTIAL DAMAGES,
// INCLUDING DAMAGES RESULTING FROM LOSS OF USE, DATA, OR PROJECTS, WHETHER IN AN ACTION OF CONTRACT OR TORT, ARISING
// OUT OF OR IN CONNECTION WITH THE USE OR PERFORMANCE OF THE CONTENTS. Third-party contents included in this file may
// be subject to different terms.
// ********************************************************************************************************************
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
