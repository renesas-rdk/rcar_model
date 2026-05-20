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
#include "rcar_model/frame_source.hpp"

namespace rcar_model
{

void QueueFrameSource::push(ModelInput input) { queue_.push(std::move(input)); }

void QueueFrameSource::set_max_depth(std::size_t depth) { queue_.set_max_depth(depth); }

void QueueFrameSource::stop() { queue_.request_stop(); }

ModelInput QueueFrameSource::next()
{
  auto in = queue_.pop();
  return in ? std::move(*in) : ModelInput{};
}

void MultiInputFrameSource::push(std::vector<ModelInput> inputs) { queue_.push(std::move(inputs)); }

void MultiInputFrameSource::set_max_depth(std::size_t depth) { queue_.set_max_depth(depth); }

void MultiInputFrameSource::stop() { queue_.request_stop(); }

std::vector<ModelInput> MultiInputFrameSource::next_all()
{
  auto inputs = queue_.pop();
  return inputs ? std::move(*inputs) : std::vector<ModelInput>{};
}

ModelInput MultiInputFrameSource::next()
{
  throw std::logic_error(
    "MultiInputFrameSource::next(): consumer must use next_all() "
    "for a multi-input model");
}

}  // namespace rcar_model
