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
#include <functional>
#include <memory>
#include <opencv2/core.hpp>
#include <string>
#include <unordered_map>
#include <vector>

#include "rcar_model/base_model.hpp"
#include "rcar_model/frame_source.hpp"
#include "rcar_model/model_result.hpp"

namespace rcar_model::detail
{

// Per-model state cached across iterations by the prepostproc hooks.
struct ModelDispatchState
{
  std::unique_ptr<BaseModel> model;

  // per_input_installed[i] = slot i's shape info has been pushed into model.
  std::vector<bool> per_input_installed;
  std::size_t cached_input_bytes = 0;

  // CPU work-only wall-clock of the last adapter_preprocess + write_input
  // call (set in the preprocess_input hook). Read by postprocess_output
  // to stamp ModelResult::preprocess_ms.
  float preprocess_ms = 0.f;

  // Wall-clock of this stage's most recent mod->run(), set by
  // rcar_record_run_time. The terminal postprocess sums lane-mates via
  // upstream_by_model to report cascade-cumulative inference_ms.
  float inference_ms = 0.f;

  // For multi-input models: preprocess_multi() outputs cached on the first
  // slot's call each iteration; remaining slots memcpy from here.
  std::vector<cv::Mat> pending_inputs;
  std::vector<bool> pending_consumed;
};

// Process-global glue between vendor prepostproc hooks and the user's
// session (factory, FrameSources, result callbacks). Lifetime = one
// GraphHandleImpl runtime phase.
struct GraphContext
{
  std::unordered_map<std::string, std::shared_ptr<FrameSource>> inputs_by_name;
  std::unordered_map<std::string, std::function<void(std::unique_ptr<ModelResult>)>>
    outputs_by_model;
  std::unordered_map<std::string, ModelDispatchState> models;

  // Per-model list of immediate upstream model names - derived from
  // conf.connections, excluding external input/output ports. The terminal
  // stage walks this to sum cascade-cumulative inference_ms.
  std::unordered_map<std::string, std::vector<std::string>> upstream_by_model;

  // From GraphSession::make_model. Null = models stay unbacked.
  std::function<std::unique_ptr<BaseModel>(const std::string &)> make_model;
};

// Walk the vendor output_infos() map and push (shape, dtype, qp) for each
// model into its BaseModel via install_shape_info. Call after setup_outputs
// and prewarm_dispatch_states. Lets postprocess hooks skip the lazy install.
void install_all_output_shapes(GraphContext & ctx);

}  // namespace rcar_model::detail
