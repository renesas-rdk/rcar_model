// ********************************************************************************************************************
// Copyright (C) 2026 Renesas Electronics Corporation and/or its licensors.
// SPDX-License-Identifier: AGPL-3.0-or-later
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
