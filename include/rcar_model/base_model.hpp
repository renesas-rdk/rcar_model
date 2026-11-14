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

#include <memory>
#include <opencv2/core.hpp>
#include <string>
#include <tuple>
#include <vector>

#include "rcar_model/model_input.hpp"
#include "rcar_model/model_result.hpp"
#include "rcar_model/model_shape_info.hpp"

namespace rcar_model
{

class BaseModel
{
public:
  BaseModel();
  virtual ~BaseModel();

  BaseModel(const BaseModel &) = delete;
  BaseModel & operator=(const BaseModel &) = delete;
  BaseModel(BaseModel &&) = delete;
  BaseModel & operator=(BaseModel &&) = delete;

  // The no-argument form returns slot 0, for single-input models. The indexed
  // form is for multi-input models that also override num_inputs().
  const ModelShapeInfo & get_shape_info() const;
  const ModelShapeInfo & get_shape_info(int input_idx) const;

  // Number of input slots. Defaults to 1. Override for multi-input models.
  virtual int num_inputs() const { return 1; }

  // Role of each input slot. Non-image roles skip the NCHW heuristic.
  virtual InputRole input_role(int /*input_idx*/) const { return InputRole::IMAGE; }

  void set_bgr_input(bool bgr);
  bool get_bgr_input() const;
  void set_padding_color(const cv::Scalar & color);

  // Public entry points for the prepostproc dispatcher.
  cv::Mat adapter_preprocess(const ModelInput & input);
  std::vector<cv::Mat> adapter_preprocess_multi(const std::vector<ModelInput> & inputs);
  std::unique_ptr<ModelResult> adapter_postprocess(const std::vector<cv::Mat> & output_tensors);

  // The runtime calls these with shape info from the TVM module. Calling them
  // again is safe. Subclasses see slot 0 through on_loaded().
  void install_shape_info(const ModelShapeInfo & info);
  void install_shape_info(int input_idx, const ModelShapeInfo & info);

  // Map model-input coordinates back to the original image, using the last
  // letterbox state. Public so downstream stages can reuse the upstream scale.
  cv::Point2f map_coordinates_to_original(const cv::Point2f & p) const;
  cv::Size2f map_size_to_original(const cv::Size2f & s) const;

protected:
  virtual void on_loaded(const ModelShapeInfo &) {}

  virtual cv::Mat preprocess(const ModelInput & input);

  // Multi-input hook. The default passes inputs[0] to preprocess(). VLA
  // models override it to handle text and state slots.
  virtual std::vector<cv::Mat> preprocess_multi(const std::vector<ModelInput> & inputs);

  virtual std::unique_ptr<ModelResult> postprocess(const std::vector<cv::Mat> & output_tensors) = 0;

  std::tuple<cv::Mat, float, cv::Rect> letterbox(
    const cv::Mat & src, int dst_w, int dst_h, bool center_align = true);

  cv::Mat software_preprocess(const ModelInput & input);

  virtual bool get_letterbox_center_align() const { return true; }

private:
  class Impl;
  std::unique_ptr<Impl> pimpl_;
};

}  // namespace rcar_model
