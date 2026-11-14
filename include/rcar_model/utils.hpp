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

#include <opencv2/core.hpp>
#include <vector>

#include "rcar_model/model_shape_info.hpp"

namespace rcar_model
{

class Utils
{
public:
  // Per-class batched NMS. The overload picks axis-aligned or rotated boxes.
  // scores and class_ids are parallel to boxes.
  static std::vector<int> non_maximum_suppression_batched(
    const std::vector<cv::Rect2f> & boxes, const std::vector<float> & scores,
    const std::vector<int> & class_ids, float score_threshold, float iou_threshold);

  static std::vector<int> non_maximum_suppression_batched(
    const std::vector<cv::RotatedRect> & boxes, const std::vector<float> & scores,
    const std::vector<int> & class_ids, float score_threshold, float iou_threshold);

  // Convert a CV_32F tensor to the declared input dtype, quantizing integer
  // depths via q. Supports remove_input_quantize: True in reaction.yaml.
  static cv::Mat write_from_float(
    const cv::Mat & realf, const std::string & dtype, const ModelShapeInfo::Quant & q);

  // Read element t[idx] as float, dequantizing integer depths via q.
  // Supports remove_output_quantize: True in reaction.yaml.
  static float read_as_float(const cv::Mat & t, int idx, const ModelShapeInfo::Quant & q);
};

}  // namespace rcar_model
