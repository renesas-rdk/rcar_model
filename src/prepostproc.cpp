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
// Strong overrides of the vendor extension points in platform/prepostproc.h.
// Both hooks route through the active GraphContext into the user's BaseModel
// / FrameSource / result callbacks.

#include "platform/prepostproc.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <opencv2/core.hpp>
#include <unordered_set>
#include <vector>

#include "graph_context.hpp"
#include "platform/common.h"
#include "platform/independent_type.h"
#include "rcar_model/base_model.hpp"
#include "rcar_model/logging.hpp"
#include "rcar_model/model_input.hpp"
#include "rcar_model/model_shape_info.hpp"

namespace
{

std::string idp_to_str(IndependentType t)
{
  switch (t) {
    case IDP_TYPE_UINT8:
      return "uint8";
    case IDP_TYPE_INT8:
      return "int8";
    case IDP_TYPE_UINT16:
      return "uint16";
    case IDP_TYPE_INT16:
      return "int16";
    case IDP_TYPE_UINT32:
      return "uint32";
    case IDP_TYPE_INT32:
      return "int32";
    case IDP_TYPE_FLOAT16:
      return "float16";
    case IDP_TYPE_FLOAT:
      return "float32";
    case IDP_TYPE_DOUBLE:
      return "float64";
    case IDP_TYPE_INT64:
      return "int64";
    case IDP_TYPE_UINT64:
      return "uint64";
    default:
      return "unknown";
  }
}

std::size_t bytes_for(const tvm::runtime::ShapeTuple & shape, IndependentType dtype)
{
  std::size_t n = 1;
  for (auto d : shape) n *= static_cast<std::size_t>(d);
  return n * (independentTypeBitCount(dtype) / 8);
}

int idp_to_cv_type(IndependentType t)
{
  switch (t) {
    case IDP_TYPE_FLOAT:
      return CV_32F;
    case IDP_TYPE_INT8:
      return CV_8S;
    case IDP_TYPE_UINT8:
      return CV_8U;
    case IDP_TYPE_INT16:
      return CV_16S;
    case IDP_TYPE_UINT16:
      return CV_16U;
    case IDP_TYPE_INT32:
      return CV_32S;
    default:
      return CV_8U;
  }
}

// Look up the dispatch state for `model_name`. graph_runner creates the
// entries in advance, and the lazy emplace path is a fallback. Returns
// nullptr when no BaseModel is bound, so the model runs without our adapter.
rcar_model::detail::ModelDispatchState * dispatch_state(
  rcar_model::detail::GraphContext * ctx, const std::string & model_name)
{
  using namespace rcar_model::detail;
  if (!ctx) return nullptr;
  auto it = ctx->models.find(model_name);
  if (it == ctx->models.end()) {
    if (!ctx->make_model) return nullptr;
    auto bm = ctx->make_model(model_name);
    if (!bm) return nullptr;
    ModelDispatchState st;
    st.model = std::move(bm);
    it = ctx->models.emplace(model_name, std::move(st)).first;
  }
  if (!it->second.model) return nullptr;  // entry created in advance, no factory
  return &it->second;
}

std::shared_ptr<rcar_model::FrameSource> resolve_source(
  rcar_model::detail::GraphContext * ctx, const std::string & model_name)
{
  if (!ctx) return nullptr;
  auto it = ctx->inputs_by_name.find(model_name);
  if (it != ctx->inputs_by_name.end()) return it->second;
  return nullptr;
}

// Sum of inference_ms across this stage and every transitive upstream stage
// in the connection graph. rcar_record_run_time records each stage's
// inference_ms after mod->run(), so the sum is the full forward-pass time
// for the lane that ends at self_name.
float total_inference_ms(
  rcar_model::detail::GraphContext * ctx, const std::string & self_name,
  const rcar_model::detail::ModelDispatchState & self_state)
{
  float sum = self_state.inference_ms;
  if (!ctx) return sum;
  std::unordered_set<std::string> seen{self_name};
  std::vector<std::string> stack{self_name};
  while (!stack.empty()) {
    std::string cur = std::move(stack.back());
    stack.pop_back();
    auto it = ctx->upstream_by_model.find(cur);
    if (it == ctx->upstream_by_model.end()) continue;
    for (const auto & up : it->second) {
      if (!seen.insert(up).second) continue;
      auto state_it = ctx->models.find(up);
      if (state_it != ctx->models.end()) sum += state_it->second.inference_ms;
      stack.push_back(up);
    }
  }
  return sum;
}

// Copy `preprocessed` into the model's input buffer after checking its size.
bool write_input_tensor(
  const std::string & model_name, int input_idx, void * dst, std::size_t expected_bytes,
  const cv::Mat & preprocessed)
{
  if (preprocessed.empty() || !preprocessed.isContinuous()) {
    MODEL_ERROR(
      "preprocess_input[{}:{}]: preprocessed Mat empty/non-continuous", model_name, input_idx);
    return false;
  }
  std::size_t mat_bytes = preprocessed.total() * preprocessed.elemSize();
  if (mat_bytes < expected_bytes) {
    MODEL_ERROR(
      "preprocess_input[{}:{}]: preprocessed buffer {} < expected {}", model_name, input_idx,
      mat_bytes, expected_bytes);
    return false;
  }
  std::memcpy(dst, preprocessed.data, expected_bytes);
  return true;
}

}  // namespace

namespace rcar_model::detail
{
// Installs the output ModelShapeInfo once, at setup time, so the
// postprocess hook doesn't redo it every iteration.
void install_all_output_shapes(GraphContext & ctx)
{
  for (auto & [output_name, outs_vec] : output_infos()) {
    if (outs_vec.empty()) continue;
    const std::string model_name = outs_vec.front().module->get_model_name();
    auto state_it = ctx.models.find(model_name);
    if (state_it == ctx.models.end() || !state_it->second.model) continue;

    rcar_model::ModelShapeInfo upd = state_it->second.model->get_shape_info();
    upd.output_quant.clear();
    upd.output_dtypes.clear();
    upd.output_shapes.clear();
    for (auto & oi : outs_vec) {
      upd.output_quant.push_back(
        rcar_model::ModelShapeInfo::Quant{oi.qp.scale_factor, oi.qp.zero_point, true});
      upd.output_dtypes.push_back(idp_to_str(oi.type));
      upd.output_shapes.emplace_back(oi.shape.begin(), oi.shape.end());
    }
    state_it->second.model->install_shape_info(upd);
  }
}
}  // namespace rcar_model::detail

// platform/execution.cc calls this right after mod->run() for every stage,
// streaming or model-to-model. Cascade terminals walk upstream and sum
// these times to get the lane's cumulative inference time.
void rcar_record_run_time(const char * model_name, float ms, void * user_data)
{
  if (!model_name) return;
  auto * ctx = static_cast<rcar_model::detail::GraphContext *>(user_data);
  auto * st = dispatch_state(ctx, model_name);
  if (!st) return;
  st->inference_ms = ms;
}

void preprocess_input(
  const char * model_name, const int input_idx, void * input, tvm::runtime::ShapeTuple shape,
  IndependentType dtype, const char * /*path_to_input_file*/, const quantization_parameters & qp,
  void * user_data)
{
  if (!input) return;
  std::string name = model_name ? model_name : "";

  auto * ctx = static_cast<rcar_model::detail::GraphContext *>(user_data);
  auto * st = dispatch_state(ctx, name);
  if (!st) {
    MODEL_ERROR("preprocess_input[{}:{}]: no BaseModel registered", name, input_idx);
    return;
  }

  std::size_t expected_bytes = bytes_for(shape, dtype);
  st->cached_input_bytes = expected_bytes;

  const int slot = input_idx < 0 ? 0 : input_idx;
  const int num_inputs = std::max(1, st->model->num_inputs());

  // Size per-input bookkeeping to max(num_inputs(), slot+1).
  const std::size_t need =
    std::max<std::size_t>(static_cast<std::size_t>(num_inputs), static_cast<std::size_t>(slot) + 1);
  if (st->per_input_installed.size() < need) {
    st->per_input_installed.resize(need, false);
  }

  if (!st->per_input_installed[slot]) {
    const rcar_model::InputRole role = st->model->input_role(slot);
    // For slot 0, read-modify-write to keep the output_* fields that
    // install_all_output_shapes wrote at setup time. A fresh ModelShapeInfo
    // would overwrite output_quant/dtypes/shapes, and postprocess would then
    // dequantize with Quant{}, giving wrong confidences and empty detections.
    // BaseModel hasn't allocated the other slots yet, so a fresh one is correct.
    rcar_model::ModelShapeInfo info =
      (slot == 0) ? st->model->get_shape_info() : rcar_model::ModelShapeInfo{};
    info.input_shape.assign(shape.begin(), shape.end());
    info.input_dtype = idp_to_str(dtype);
    info.role = role;
    // The NCHW heuristic only applies to 4D image tensors. Non-image roles
    // keep the default, so the H/W accessors return 0 instead of garbage.
    info.input_nchw = true;
    if (role == rcar_model::InputRole::IMAGE && info.input_shape.size() == 4) {
      auto c = info.input_shape[1];
      info.input_nchw = (c == 1 || c == 3 || c == 4);
    }
    // qp arrives as (1.0, 0) even for unquantized float models. Don't
    // mark it "present" in that case, or software_preprocess would skip its
    // divide-by-255 fallback and multiply floats by 1.0.
    const bool quant_present = (qp.scale_factor != 1.0f) || (qp.zero_point != 0);
    info.input_quant =
      rcar_model::ModelShapeInfo::Quant{qp.scale_factor, qp.zero_point, quant_present};
    st->model->install_shape_info(slot, info);
    st->per_input_installed[slot] = true;
  }

  auto source = resolve_source(ctx, name);
  if (!source) {
    MODEL_ERROR("preprocess_input[{}:{}]: no FrameSource registered", name, input_idx);
    return;
  }

  // Single-input path, with one next() and one preprocess() per call.
  if (num_inputs <= 1) {
    rcar_model::ModelInput frame = source->next();
    // All fields empty means shutdown.
    if (frame.image.empty() && frame.tensor.empty() && frame.text.empty()) return;

    // Time only the work in adapter_preprocess and write_input, not the
    // blocking wait in source->next(). Use this for CPU profiling.
    auto t0 = std::chrono::high_resolution_clock::now();
    cv::Mat preprocessed;
    try {
      preprocessed = st->model->adapter_preprocess(frame);
    } catch (const std::exception & e) {
      MODEL_ERROR(
        "preprocess_input[{}:{}]: adapter_preprocess threw: {}", name, input_idx, e.what());
      return;
    }
    write_input_tensor(name, input_idx, input, expected_bytes, preprocessed);
    auto t1 = std::chrono::high_resolution_clock::now();
    st->preprocess_ms = std::chrono::duration<float, std::milli>(t1 - t0).count();
    return;
  }

  // Multi-input path. The hook fires once per slot per iteration. The first
  // call computes all N tensors and caches them for the other slots. A new
  // iteration starts when the target slot was already consumed or the cache
  // is empty.
  const std::size_t nu = static_cast<std::size_t>(num_inputs);
  const bool new_iteration = st->pending_consumed.size() != nu || st->pending_inputs.size() != nu ||
                             st->pending_consumed[slot];

  if (new_iteration) {
    auto inputs = source->next_all();
    // An all-empty batch means the source is draining, as in the single-input
    // path.
    bool all_empty = !inputs.empty();
    for (const auto & in : inputs) {
      if (!in.image.empty() || !in.tensor.empty() || !in.text.empty()) {
        all_empty = false;
        break;
      }
    }
    if (inputs.empty() || all_empty) return;

    // Time only adapter_preprocess_multi, not the wait in next_all().
    auto t0 = std::chrono::high_resolution_clock::now();
    try {
      st->pending_inputs = st->model->adapter_preprocess_multi(inputs);
    } catch (const std::exception & e) {
      MODEL_ERROR(
        "preprocess_input[{}:{}]: adapter_preprocess_multi threw: {}", name, input_idx, e.what());
      st->pending_inputs.clear();
      st->pending_consumed.clear();
      return;
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    st->preprocess_ms = std::chrono::duration<float, std::milli>(t1 - t0).count();
    st->pending_consumed.assign(nu, false);
  }

  if (static_cast<std::size_t>(slot) >= st->pending_inputs.size()) {
    MODEL_ERROR(
      "preprocess_input[{}:{}]: model declared {} inputs but preprocess_multi returned {}", name,
      input_idx, num_inputs, st->pending_inputs.size());
    return;
  }

  if (!write_input_tensor(name, input_idx, input, expected_bytes, st->pending_inputs[slot])) {
    return;
  }
  st->pending_consumed[slot] = true;
}

void postprocess_output(const char * model_name, std::vector<OutputInfo> & outs, void * user_data)
{
  using namespace rcar_model::detail;
  if (outs.empty()) return;
  std::string name = model_name ? model_name : "";

  auto * ctx = static_cast<GraphContext *>(user_data);
  auto * st = dispatch_state(ctx, name);
  if (!st) return;

  if (!ctx) return;
  auto cb_it = ctx->outputs_by_model.find(name);
  if (cb_it == ctx->outputs_by_model.end() || !cb_it->second) return;

  std::vector<cv::Mat> tensors;
  tensors.reserve(outs.size());
  for (auto & oi : outs) {
    std::vector<int> dims(oi.shape.begin(), oi.shape.end());
    cv::Mat header(
      static_cast<int>(dims.size()), dims.empty() ? nullptr : dims.data(), idp_to_cv_type(oi.type),
      oi.ptr);
    tensors.push_back(header);
  }

  auto t0 = std::chrono::high_resolution_clock::now();
  std::unique_ptr<rcar_model::ModelResult> result;
  try {
    result = st->model->adapter_postprocess(tensors);
  } catch (const std::exception & e) {
    MODEL_ERROR("postprocess_output[{}]: adapter_postprocess threw: {}", name, e.what());
    return;
  }
  auto t1 = std::chrono::high_resolution_clock::now();

  if (result) {
    // preprocess_ms is the work time of adapter_preprocess + write_input,
    // measured by preprocess_input above. It excludes the FrameSource wait.
    // inference_ms is cumulative over the cascade. It sums this stage's
    // mod->run() and every upstream stage's mod->run() via upstream_by_model.
    // rcar_record_run_time stamps each value after mod->run().
    // postprocess_ms is the wall-clock time around adapter_postprocess.
    result->preprocess_ms = st->preprocess_ms;
    result->inference_ms = total_inference_ms(ctx, name, *st);
    result->postprocess_ms = std::chrono::duration<float, std::milli>(t1 - t0).count();

    cb_it->second(std::move(result));
  }
}
