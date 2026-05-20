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
#include "rcar_model/utils.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <opencv2/dnn.hpp>
#include <opencv2/imgproc.hpp>
#include <unordered_map>

namespace rcar_model
{
std::vector<int> Utils::non_maximum_suppression_batched(
  const std::vector<cv::Rect2f> & boxes, const std::vector<float> & scores,
  const std::vector<int> & class_ids, float score_threshold, float iou_threshold)
{
  std::vector<int> kept;
  if (boxes.empty()) return kept;
  CV_Assert(boxes.size() == scores.size());
  CV_Assert(boxes.size() == class_ids.size());

  std::unordered_map<int, std::vector<int>> per_class_idx;
  for (int i = 0; i < static_cast<int>(boxes.size()); ++i) {
    if (scores[i] < score_threshold) continue;
    per_class_idx[class_ids[i]].push_back(i);
  }

  for (auto & [cls, idxs] : per_class_idx) {
    std::vector<cv::Rect> cls_boxes;
    std::vector<float> cls_scores;
    cls_boxes.reserve(idxs.size());
    cls_scores.reserve(idxs.size());
    for (int i : idxs) {
      const auto & b = boxes[i];
      cls_boxes.emplace_back(
        static_cast<int>(std::round(b.x)), static_cast<int>(std::round(b.y)),
        static_cast<int>(std::round(b.width)), static_cast<int>(std::round(b.height)));
      cls_scores.push_back(scores[i]);
    }

    std::vector<int> picked;
    cv::dnn::NMSBoxes(cls_boxes, cls_scores, score_threshold, iou_threshold, picked);
    for (int p : picked) kept.push_back(idxs[p]);
  }

  std::sort(kept.begin(), kept.end());
  return kept;
}

std::vector<int> Utils::non_maximum_suppression_batched(
  const std::vector<cv::RotatedRect> & boxes, const std::vector<float> & scores,
  const std::vector<int> & class_ids, float score_threshold, float iou_threshold)
{
  std::vector<int> kept;
  if (boxes.empty()) return kept;
  CV_Assert(boxes.size() == scores.size());
  CV_Assert(boxes.size() == class_ids.size());

  std::unordered_map<int, std::vector<int>> per_class_idx;
  for (int i = 0; i < static_cast<int>(boxes.size()); ++i) {
    if (scores[i] < score_threshold) continue;
    per_class_idx[class_ids[i]].push_back(i);
  }

  for (auto & [cls, idxs] : per_class_idx) {
    std::vector<cv::RotatedRect> cls_boxes;
    std::vector<float> cls_scores;
    cls_boxes.reserve(idxs.size());
    cls_scores.reserve(idxs.size());
    for (int i : idxs) {
      cls_boxes.push_back(boxes[i]);
      cls_scores.push_back(scores[i]);
    }

    std::vector<int> picked;
    cv::dnn::NMSBoxes(cls_boxes, cls_scores, score_threshold, iou_threshold, picked);
    for (int p : picked) kept.push_back(idxs[p]);
  }

  std::sort(kept.begin(), kept.end());
  return kept;
}

cv::Mat Utils::write_from_float(
  const cv::Mat & realf, const std::string & dtype, const ModelShapeInfo::Quant & q)
{
  if (dtype == "float32" || dtype == "float") return realf;

  int cv_type;
  if (dtype == "int8")
    cv_type = CV_8S;
  else if (dtype == "uint8")
    cv_type = CV_8U;
  else if (dtype == "int16")
    cv_type = CV_16S;
  else if (dtype == "uint16")
    cv_type = CV_16U;
  else
    return realf;

  cv::Mat out;
  if (q.present && q.scale > 0.f) {
    realf.convertTo(out, cv_type, 1.0 / q.scale, q.zero_point);
  } else {
    realf.convertTo(out, cv_type);
  }
  return out;
}

float Utils::read_as_float(const cv::Mat & t, int idx, const ModelShapeInfo::Quant & q)
{
  auto dequant = [&](int v) { return static_cast<float>(v - q.zero_point) * q.scale; };
  switch (t.depth()) {
    case CV_32F:
      return t.ptr<float>()[idx];
    case CV_8S:
      return dequant(t.ptr<int8_t>()[idx]);
    case CV_8U:
      return dequant(t.ptr<uint8_t>()[idx]);
    case CV_16S:
      return dequant(t.ptr<int16_t>()[idx]);
    default:
      return 0.f;
  }
}

}  // namespace rcar_model
