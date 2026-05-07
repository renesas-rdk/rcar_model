#pragma once

#include <opencv2/core.hpp>
#include <vector>

#include "rcar_model/model_shape_info.hpp"

namespace rcar_model
{

class Utils
{
public:
  // Batches NMS by class. Boxes are axis-aligned or rotated as per the overload; scores and class_ids are parallel.
  static std::vector<int> non_maximum_suppression_batched(
    const std::vector<cv::Rect2f> & boxes, const std::vector<float> & scores,
    const std::vector<int> & class_ids, float score_threshold, float iou_threshold);

  static std::vector<int> non_maximum_suppression_batched(
    const std::vector<cv::RotatedRect> & boxes, const std::vector<float> & scores,
    const std::vector<int> & class_ids, float score_threshold, float iou_threshold);

  // Convert a CV_32F tensor to the declared input dtype, quantising integer
  // Support for remove_input_quantize: True in reaction.yaml
  static cv::Mat write_from_float(
    const cv::Mat & realf, const std::string & dtype, const ModelShapeInfo::Quant & q);

  // Read element t[idx] as float, dequantising integer depths via q.
  // Support for remove_output_quantize: True in reaction.yaml
  static float read_as_float(const cv::Mat & t, int idx, const ModelShapeInfo::Quant & q);
};

}  // namespace rcar_model
