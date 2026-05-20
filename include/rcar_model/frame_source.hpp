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

#include <condition_variable>
#include <cstddef>
#include <deque>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include "rcar_model/model_input.hpp"

namespace rcar_model
{

class FrameSource
{
public:
  virtual ~FrameSource() = default;

  // Block until next frame is available or stop is requested. A fully
  // empty ModelInput (all of image / tensor / text empty) signals
  // shutdown - downstream hooks treat that as "stop, no inference".
  virtual ModelInput next() = 0;

  // Multi-slot variant for multi-input models. Called only when the model
  // declares num_inputs() > 1; default wraps next() in a 1-element vector.
  virtual std::vector<ModelInput> next_all() { return {next()}; }

  // Wake any blocked next() and make subsequent next() return an empty
  // ModelInput (shutdown signal). Called by ~GraphHandle so the runner
  // can exit even when no producer is pushing. Default = no-op for
  // sources that already cooperate with destruction.
  virtual void stop() {}
};

namespace detail
{

// Bounded blocking queue with drop-oldest policy. Single-owner - each
// FrameSource subclass wraps one; do not share. pop() returns nullopt iff
// stop() was signalled AND the queue is drained, so the wrapper can map
// "no value" to whatever shutdown sentinel its contract uses.
template <class T>
class BoundedQueue
{
public:
  void push(T value)
  {
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (stopped_) return;
      if (max_depth_ > 0) {
        while (queue_.size() >= max_depth_) queue_.pop_front();
      }
      queue_.push_back(std::move(value));
    }
    cv_.notify_one();
  }

  std::optional<T> pop()
  {
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [this] { return stopped_ || !queue_.empty(); });
    if (queue_.empty()) return std::nullopt;
    T out = std::move(queue_.front());
    queue_.pop_front();
    return out;
  }

  // 0 = unbounded. 1 = realtime "latest only".
  void set_max_depth(std::size_t depth)
  {
    std::lock_guard<std::mutex> lk(mu_);
    max_depth_ = depth;
    if (max_depth_ > 0) {
      while (queue_.size() > max_depth_) queue_.pop_front();
    }
  }

  void request_stop()
  {
    {
      std::lock_guard<std::mutex> lk(mu_);
      stopped_ = true;
    }
    cv_.notify_all();
  }

private:
  std::mutex mu_;
  std::condition_variable cv_;
  std::deque<T> queue_;
  std::size_t max_depth_{0};
  bool stopped_{false};
};

// Single-slot tag store for cascade sources: written by next()/next_all()
// right after pop, read by the result callback via consume(). Single
// in-flight tag is sufficient - the worker thread runs one frame at a
// time (pop -> inference -> result-callback -> pop).
template <class Tag>
class TagSlot
{
public:
  void set(Tag t)
  {
    std::lock_guard<std::mutex> lk(mu_);
    value_ = std::move(t);
    has_ = true;
  }

  // Returns false on warmup paths bypassing the queue, or stale calls
  // after stop().
  bool consume(Tag * out)
  {
    std::lock_guard<std::mutex> lk(mu_);
    if (!has_) return false;
    if (out) *out = std::move(value_);
    // Some Tag layouts (e.g. std_msgs::msg::Header) declare an explicit
    // default ctor, so `value_ = Tag{}` aggregate-init is rejected. Swap
    // with a fresh default instead.
    Tag empty;
    std::swap(value_, empty);
    has_ = false;
    return true;
  }

private:
  std::mutex mu_;
  Tag value_{};
  bool has_{false};
};

}  // namespace detail

// Single-input, untagged. Plain camera -> single-input model.
class QueueFrameSource : public FrameSource
{
public:
  void push(ModelInput input);
  void stop() override;
  ModelInput next() override;
  void set_max_depth(std::size_t depth);

private:
  detail::BoundedQueue<ModelInput> queue_;
};

// Single-input, tagged.
template <class Tag>
class TaggedFrameSource : public FrameSource
{
public:
  void push(ModelInput input, Tag tag) { queue_.push(Entry{std::move(input), std::move(tag)}); }

  ModelInput next() override
  {
    auto entry = queue_.pop();
    if (!entry) return ModelInput{};
    slot_.set(std::move(entry->tag));
    return std::move(entry->input);
  }

  bool consume_in_flight_tag(Tag * out) { return slot_.consume(out); }
  void stop() override { queue_.request_stop(); }
  void set_max_depth(std::size_t depth) { queue_.set_max_depth(depth); }

private:
  struct Entry
  {
    ModelInput input;
    Tag tag;
  };
  detail::BoundedQueue<Entry> queue_;
  detail::TagSlot<Tag> slot_;
};

// Multi-input, untagged.
class MultiInputFrameSource : public FrameSource
{
public:
  void push(std::vector<ModelInput> inputs);
  void stop() override;
  std::vector<ModelInput> next_all() override;

  // FrameSource demands next() - but this source is routed via next_all()
  // for multi-input models (prepostproc checks num_inputs()). Reaching
  // here = mis-wiring; defensive throw.
  ModelInput next() override;

  void set_max_depth(std::size_t depth);

private:
  detail::BoundedQueue<std::vector<ModelInput>> queue_;
};

// Multi-input, tagged.
template <class Tag>
class MultiInputTaggedFrameSource : public FrameSource
{
public:
  void push(std::vector<ModelInput> inputs, Tag tag)
  {
    queue_.push(Entry{std::move(inputs), std::move(tag)});
  }

  std::vector<ModelInput> next_all() override
  {
    auto entry = queue_.pop();
    if (!entry) return {};
    slot_.set(std::move(entry->tag));
    return std::move(entry->inputs);
  }

  ModelInput next() override
  {
    throw std::logic_error("MultiInputTaggedFrameSource::next(): consumer must use next_all()");
  }

  bool consume_in_flight_tag(Tag * out) { return slot_.consume(out); }
  void stop() override { queue_.request_stop(); }
  void set_max_depth(std::size_t depth) { queue_.set_max_depth(depth); }

private:
  struct Entry
  {
    std::vector<ModelInput> inputs;
    Tag tag;
  };
  detail::BoundedQueue<Entry> queue_;
  detail::TagSlot<Tag> slot_;
};

}  // namespace rcar_model
