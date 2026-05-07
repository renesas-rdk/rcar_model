#pragma once

#include <vector>

namespace rcar_model
{

struct ModelResult
{
  virtual ~ModelResult() = default;

  float preprocess_ms = 0.f;
  float inference_ms = 0.f;
  float postprocess_ms = 0.f;
  float score = 0.f;
};

struct KeyPoint
{
  float x = 0.f;
  float y = 0.f;
  float confidence = 0.f;
  int class_id = -1;
};

struct KeyPointResult : public ModelResult
{
  std::vector<KeyPoint> keypoints;
};

}  // namespace rcar_model
