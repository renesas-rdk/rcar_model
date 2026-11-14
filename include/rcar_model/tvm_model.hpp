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

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace rcar_model
{

// Minimal synchronous loader for a HyCo/TVM GraphExecutor module packed into a
// single self-contained .so (graph + params in __tvm_dev_mblob): LoadFromFile
// -> GetFunction("default")(dev) -> set_input / run / get_output. This is the
// loading pattern documented for the ACT model libraries in
// act_work_dir/so_libs/README.md.
//
// Use this for fixed model cascades driven from an application control loop
// (e.g. an ACT policy), where the streaming graph_runner / BaseModel API is a
// poor fit. The whole TVM dependency is hidden behind a PIMPL, so consumers
// only need to find_package(rcar_model) -- no TVM headers and no direct
// libtvm_runtime linkage (it is pulled in transitively by librcar_model.so).
//
// All I/O is float32: the compiled .so keep their input QuantizeLinear and
// output DequantizeLinear in-graph, so the caller feeds and reads float tensors.
class TvmModel
{
public:
  explicit TvmModel(const std::string & so_path);
  ~TvmModel();

  TvmModel(const TvmModel &) = delete;
  TvmModel & operator=(const TvmModel &) = delete;
  TvmModel(TvmModel &&) noexcept;
  TvmModel & operator=(TvmModel &&) noexcept;

  int num_inputs() const;
  int num_outputs() const;

  // Slot index of the graph input called `name` (a real input, not a baked
  // parameter), or -1 if the executor has no such input.
  int input_index(const std::string & name) const;

  std::vector<int64_t> input_shape(int idx) const;
  std::vector<int64_t> output_shape(int idx) const;
  std::size_t input_numel(int idx) const;
  std::size_t output_numel(int idx) const;

  // Copy `count` float32 values into runtime input slot `idx`. The slot must be
  // a float32 tensor whose element count equals `count`.
  void set_input_float(int idx, const float * src, std::size_t count);

  // Copy `count` float32 values out of output slot `idx` into `dst`.
  void get_output_float(int idx, float * dst, std::size_t count) const;

  void run();

  const std::string & path() const;

private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace rcar_model
