#pragma once

#include <opencv2/core.hpp>
#include <string>
#include <vector>

namespace rcar_model
{

// One input slot. Vision models use image+roi; multi-modal models
// use tensor or text. Typically exactly one of {image, tensor, text} is
// populated per ModelInput; the model's ModelShapeInfo::role disambiguates.
struct ModelInput
{
  cv::Mat image;
  cv::Rect roi;
  std::vector<float> tensor;
  std::string text;
};

}  // namespace rcar_model
