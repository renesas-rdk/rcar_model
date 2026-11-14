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
#include "rcar_model/base_model.hpp"

#include <cstring>
#include <opencv2/imgproc.hpp>
#include <stdexcept>

#include "rcar_model/logging.hpp"
#include "rcar_model/utils.hpp"

namespace rcar_model
{

class BaseModel::Impl
{
public:
  // shape_infos[0] is the default slot. The vector grows on demand for
  // multi-input models.
  std::vector<ModelShapeInfo> shape_infos{ModelShapeInfo{}};

  bool bgr_input = true;
  cv::Scalar padding_color = cv::Scalar(114, 114, 114);

  // Last letterbox state, used by map_coordinates_to_original.
  float last_scale = 1.f;
  cv::Rect last_pad = cv::Rect(0, 0, 0, 0);
  cv::Size last_src_size;
};

BaseModel::BaseModel() : pimpl_(std::make_unique<Impl>()) {}
BaseModel::~BaseModel() = default;

const ModelShapeInfo & BaseModel::get_shape_info() const { return pimpl_->shape_infos[0]; }

const ModelShapeInfo & BaseModel::get_shape_info(int input_idx) const
{
  return pimpl_->shape_infos.at(static_cast<std::size_t>(input_idx));
}

void BaseModel::install_shape_info(const ModelShapeInfo & info) { install_shape_info(0, info); }

void BaseModel::install_shape_info(int input_idx, const ModelShapeInfo & info)
{
  if (input_idx < 0) return;
  auto idx = static_cast<std::size_t>(input_idx);
  if (idx >= pimpl_->shape_infos.size()) {
    pimpl_->shape_infos.resize(idx + 1);
  }
  pimpl_->shape_infos[idx] = info;
  // Only fire on_loaded for slot 0; subclasses query other slots directly.
  if (input_idx == 0) on_loaded(info);
}

void BaseModel::set_bgr_input(bool bgr) { pimpl_->bgr_input = bgr; }
bool BaseModel::get_bgr_input() const { return pimpl_->bgr_input; }
void BaseModel::set_padding_color(const cv::Scalar & color) { pimpl_->padding_color = color; }

cv::Mat BaseModel::preprocess(const ModelInput & input) { return software_preprocess(input); }

std::vector<cv::Mat> BaseModel::preprocess_multi(const std::vector<ModelInput> & inputs)
{
  // By default, pass the first input to preprocess(). Multi-input subclasses
  // override this. Empty input gives empty output (the stop signal).
  if (inputs.empty()) return {};
  return {preprocess(inputs.front())};
}

std::tuple<cv::Mat, float, cv::Rect> BaseModel::letterbox(
  const cv::Mat & src, int dst_w, int dst_h, bool center_align)
{
  float scale = std::min(
    static_cast<float>(dst_w) / static_cast<float>(src.cols),
    static_cast<float>(dst_h) / static_cast<float>(src.rows));
  int new_w = static_cast<int>(static_cast<float>(src.cols) * scale);
  int new_h = static_cast<int>(static_cast<float>(src.rows) * scale);

  int pad_x = center_align ? (dst_w - new_w) / 2 : 0;
  int pad_y = center_align ? (dst_h - new_h) / 2 : 0;

  cv::Mat resized;
  cv::resize(src, resized, cv::Size(new_w, new_h), 0, 0, cv::INTER_LINEAR);

  cv::Mat dst(dst_h, dst_w, src.type(), pimpl_->padding_color);
  cv::Rect roi(pad_x, pad_y, new_w, new_h);
  resized.copyTo(dst(roi));

  pimpl_->last_scale = scale;
  pimpl_->last_pad = roi;
  pimpl_->last_src_size = src.size();

  return {dst, scale, roi};
}

cv::Mat BaseModel::software_preprocess(const ModelInput & input)
{
  if (input.image.empty()) return cv::Mat();
  const auto & info = pimpl_->shape_infos[0];
  int dst_w = info.input_width();
  int dst_h = info.input_height();
  int channels = info.input_channels();

  cv::Mat working = input.image;
  // Clip the ROI to the image bounds.
  const cv::Rect image_bounds(0, 0, input.image.cols, input.image.rows);
  if (input.roi.area() > 0 && input.roi != image_bounds) {
    cv::Rect clipped = input.roi & image_bounds;
    if (clipped.width <= 0 || clipped.height <= 0) {
      MODEL_WARN(
        "BaseModel::software_preprocess: ROI {{{},{},{}x{}}} lies outside image {}x{}; dropping",
        input.roi.x, input.roi.y, input.roi.width, input.roi.height, input.image.cols,
        input.image.rows);
      return cv::Mat();
    }
    working = input.image(clipped);
  }

  if (channels == 3 && !pimpl_->bgr_input) {
    cv::Mat rgb;
    cv::cvtColor(working, rgb, cv::COLOR_BGR2RGB);
    working = rgb;
  }

  cv::Mat boxed;
  std::tie(boxed, std::ignore, std::ignore) =
    letterbox(working, dst_w, dst_h, get_letterbox_center_align());

  // Scale uint8 pixels to the model's input range (real = pixel * scale).
  // Without a quant block, divide by 255 for float dtypes and leave int as is.
  const bool is_float_dtype =
    info.input_dtype == "float32" || info.input_dtype == "float16" || info.input_dtype == "float64";
  const float pixel_scale =
    info.input_quant.present ? info.input_quant.scale : (is_float_dtype ? (1.0f / 255.0f) : 1.0f);

  cv::Mat realf;
  boxed.convertTo(realf, CV_32F, pixel_scale);

  // Quantize to the declared input dtype. Integer dtypes use
  // q = real / scale + zero, and float passes through unchanged. This is the
  // input-side counterpart of Utils::read_as_float.
  cv::Mat tensor = Utils::write_from_float(realf, info.input_dtype, info.input_quant);

  if (info.input_nchw && channels > 1) {
    std::vector<cv::Mat> chs;
    cv::split(tensor, chs);
    cv::Mat chw(
      static_cast<int>(chs.size()), tensor.cols * tensor.rows, CV_MAKETYPE(tensor.depth(), 1));
    const std::size_t bytes_per_channel =
      static_cast<std::size_t>(tensor.cols) * tensor.rows * tensor.elemSize1();
    for (std::size_t c = 0; c < chs.size(); ++c) {
      std::memcpy(chw.ptr(static_cast<int>(c)), chs[c].data, bytes_per_channel);
    }
    return chw;
  }
  return tensor;
}

cv::Point2f BaseModel::map_coordinates_to_original(const cv::Point2f & p) const
{
  float x = (p.x - static_cast<float>(pimpl_->last_pad.x)) / pimpl_->last_scale;
  float y = (p.y - static_cast<float>(pimpl_->last_pad.y)) / pimpl_->last_scale;
  return {x, y};
}

cv::Size2f BaseModel::map_size_to_original(const cv::Size2f & s) const
{
  return {s.width / pimpl_->last_scale, s.height / pimpl_->last_scale};
}

cv::Mat BaseModel::adapter_preprocess(const ModelInput & input) { return preprocess(input); }

std::vector<cv::Mat> BaseModel::adapter_preprocess_multi(const std::vector<ModelInput> & inputs)
{
  return preprocess_multi(inputs);
}

std::unique_ptr<ModelResult> BaseModel::adapter_postprocess(
  const std::vector<cv::Mat> & output_tensors)
{
  return postprocess(output_tensors);
}

}  // namespace rcar_model
