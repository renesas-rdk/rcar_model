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
