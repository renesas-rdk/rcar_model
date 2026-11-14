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
#include "rcar_model/graph_runner.hpp"

#include <exception>
#include <filesystem>
#include <fstream>
#include <future>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <thread>
#include <unordered_set>
#include <variant>
#include <vector>

#include "graph_context.hpp"
#include "platform/collections.h"
#include "platform/common.h"
#include "platform/config.h"
#include "platform/execution.h"
#include "platform/json.hpp"
#include "platform/prepostproc.h"
#include "rcar_model/logging.hpp"

namespace rcar_model
{

namespace
{

namespace fs = std::filesystem;

// The vendor JSON parser requires absolute paths, so resolve the relative
// ones in the config first.
void resolve_relative_paths(ordered_json & js, const fs::path & base_dir)
{
  auto fix = [&](ordered_json & node, const char * key) {
    if (!node.contains(key) || !node[key].is_string()) return;
    fs::path p{node[key].get<std::string>()};
    if (p.is_absolute()) return;
    node[key] = (base_dir / p).lexically_normal().string();
  };

  if (js.contains("inputs") && js["inputs"].is_object()) {
    for (auto & [_, v] : js["inputs"].items()) {
      if (!v.is_object()) continue;
      fix(v, "file");
      fix(v, "folder");
    }
  }
  if (js.contains("models") && js["models"].is_object()) {
    for (auto & [_, v] : js["models"].items()) {
      if (!v.is_object()) continue;
      fix(v, "file");
    }
  }
}

ordered_json parse_and_resolve(const std::string & json_path)
{
  std::ifstream f(json_path);
  if (!f) {
    throw std::runtime_error("start_graph: cannot open " + json_path);
  }
  ordered_json js = ordered_json::parse(f);
  fs::path base = fs::absolute(fs::path(json_path)).parent_path();
  resolve_relative_paths(js, base);
  return js;
}

// Build a GraphContext keyed by model name. The vendor hooks always pass the
// JSON "models" key, because platform/execution.cc:42 takes it from
// mod->get_model_name(). Keying by port name as well is unnecessary.
detail::GraphContext build_context(const config & conf, const GraphIO & io)
{
  detail::GraphContext ctx;

  // The user's make_input callback receives port names, so io.inputs is keyed
  // by port. Re-key it by model by following the connection that consumes
  // each port.
  for (const auto & conn : conf.connections) {
    auto src_it = conf.input_idxs.find(conn.src.name);
    if (src_it == conf.input_idxs.end()) continue;
    auto user_it = io.inputs.find(conn.src.name);
    if (user_it == io.inputs.end()) continue;
    ctx.inputs_by_name[conn.dst.name] = user_it->second;
  }

  for (const auto & [model_name, cb] : io.outputs) {
    ctx.outputs_by_model[model_name] = cb;
  }

  // Keep model-to-model edges only and skip external input and output ports.
  // The terminal postprocess hook uses these edges to sum inference_ms across
  // the cascade lane (for example dsp0 to nms0) without guessing from name
  // suffixes.
  for (const auto & conn : conf.connections) {
    if (conf.input_idxs.count(conn.src.name)) continue;
    if (conf.output_idxs.count(conn.dst.name)) continue;
    ctx.upstream_by_model[conn.dst.name].push_back(conn.src.name);
  }

  return ctx;
}

// Create dispatch states for every model up front, so concurrent workers
// don't race on the lazy emplace path in prepostproc.cpp::dispatch_state.
// Models without a factory get an empty entry, which means unbacked.
void prewarm_dispatch_states(detail::GraphContext & ctx, const config & conf)
{
  for (const auto & m : conf.models) {
    if (ctx.models.count(m.name)) continue;
    detail::ModelDispatchState st;
    if (ctx.make_model) st.model = ctx.make_model(m.name);
    ctx.models.emplace(m.name, std::move(st));
  }
}

}  // namespace

GraphHandle::GraphHandle(const std::string & json_path, GraphSession session)
{
  ordered_json js = parse_and_resolve(json_path);

  // Parse the JSON once to find model and input names, using the same parser
  // as the runner. The result is discarded, since the runner builds its own
  // config.
  config peek{js};

  GraphIO io;
  if (session.make_input) {
    for (const auto & in : peek.inputs) {
      auto src = session.make_input(in.name);
      if (src) io.inputs[in.name] = std::move(src);
    }
  }
  if (session.on_result) {
    for (const auto & m : peek.models) {
      io.outputs[m.name] = [cb = session.on_result, name = m.name](std::unique_ptr<ModelResult> r) {
        cb(name, std::move(r));
      };
    }
  }

  // Capture the sources now. ~GraphHandle calls stop() on each one to
  // unblock any FrameSource::next() the worker is waiting in. Doing this
  // after `io` moves into the runner lambda would be undefined behavior.
  for (auto & [_, src] : io.inputs) {
    if (src) registered_sources_.push_back(src);
  }

  std::promise<void> setup_promise;
  auto setup_future = setup_promise.get_future();

  auto make_model = std::move(session.make_model);

  thread_ =
    std::thread([this, js = std::move(js), io = std::move(io), make_model = std::move(make_model),
                 setup_promise = std::move(setup_promise)]() mutable {
      // Setup phase. setup_promise makes it synchronous with the constructor's
      // caller. Everything that can fail before execute() runs here, so
      // start_graph() can throw to the caller.

      // Large locals must outlive both phases, so they live on this stack frame.
      std::optional<config> conf;
      std::optional<modules> mods;
      std::optional<streamed_inputs> stream_data;
      detail::GraphContext ctx;
      bool ctx_installed = false;

      try {
        conf.emplace(js);

        // rcar_model is a streaming runner, and frames keep arriving from the
        // FrameSources. Set the iteration cap to max(). The runner exits through
        // stop_ and source->stop() at destruction, not by running out of loops.
        // app-opts.number_of_loops in the JSON is ignored, but the key must still
        // be present because the vendored validator requires it.
        conf->app_opts.number_of_loops = std::numeric_limits<uint32_t>::max();

        // Streaming mode. The prepostproc hooks run pre- and postprocessing on
        // each iteration. This needs the LIVE_CAMERA build flag, which skips the
        // input validator's `folder` check.
        conf->compile_opts.stream_input = true;

        mods.emplace(*conf);
        stream_data.emplace(*conf);

        ctx = build_context(*conf, io);
        ctx.make_model = std::move(make_model);
        execution::set_user_data(&ctx);
        ctx_installed = true;

        connect_models(*conf, *mods, *stream_data);
        setup_outputs(*conf, *mods);

        prewarm_dispatch_states(ctx, *conf);
        detail::install_all_output_shapes(ctx);

        // Internal stop signal, set by ~GraphHandle().
        execution::set_stop_callback([this] { return stop_.load(); });
      } catch (...) {
        if (ctx_installed) execution::set_user_data(nullptr);
        setup_promise.set_exception(std::current_exception());
        return;
      }

      setup_promise.set_value();

      // Runtime phase. start_graph() has already returned to its caller, so an
      // execute() failure can't reach it. Log the error and exit cleanly.
      try {
        MODEL_INFO("start_graph: dispatching to execution::execute()");
        execution::execute(*mods, *stream_data, *conf);
      } catch (const std::exception & e) {
        MODEL_ERROR("graph runtime threw: {}", e.what());
      }

      execution::clear_stop_callback();
      execution::set_user_data(nullptr);
    });

  // Block until the runner finished setup. Rethrowing here means
  // start_graph() fails synchronously and the caller never sees a
  // GraphHandle pointing at a graph that never came up.
  try {
    setup_future.get();
  } catch (...) {
    if (thread_.joinable()) thread_.join();
    throw;
  }
}

GraphHandle::~GraphHandle()
{
  stop();
  join();
}

void GraphHandle::stop()
{
  stop_.store(true);
  for (auto & src : registered_sources_) {
    if (src) src->stop();
  }
}

void GraphHandle::join()
{
  if (thread_.joinable()) thread_.join();
}

std::unique_ptr<GraphHandle> start_graph(const std::string & json_path, GraphSession session)
{
  // The constructor is private. This function reaches it as a friend.
  return std::unique_ptr<GraphHandle>(new GraphHandle(json_path, std::move(session)));
}

}  // namespace rcar_model
