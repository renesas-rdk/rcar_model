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

#include <atomic>
#include <functional>
#include <memory>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "rcar_model/base_model.hpp"
#include "rcar_model/frame_source.hpp"
#include "rcar_model/model_result.hpp"

namespace rcar_model
{

struct GraphIO
{
  std::unordered_map<std::string, std::shared_ptr<FrameSource>> inputs;
  std::unordered_map<std::string, std::function<void(std::unique_ptr<ModelResult>)>> outputs;
};

// Callbacks passed to start_graph(). make_model and make_input fire once per
// name in the JSON, and on_result fires once per result. Relative paths in
// the JSON resolve against the JSON's own directory.
struct GraphSession
{
  // Per `models.<name>`: return the BaseModel for that name. Returning nullptr
  // leaves the model unbacked, so the vendor module runs without our adapter.
  std::function<std::unique_ptr<BaseModel>(const std::string & model_name)> make_model;

  // Per `inputs.<port>`: return the FrameSource feeding that port.
  std::function<std::shared_ptr<FrameSource>(const std::string & input_name)> make_input;

  // Per result produced. `model_name` matches the JSON key.
  std::function<void(const std::string & model_name, std::unique_ptr<ModelResult>)> on_result;
};

class GraphHandle
{
public:
  ~GraphHandle();

  // Signal the runner to exit at the next iteration boundary. Safe to call twice.
  void stop();

  // Block until the runner thread has exited.
  void join();

  GraphHandle(const GraphHandle &) = delete;
  GraphHandle & operator=(const GraphHandle &) = delete;

private:
  GraphHandle(const std::string & json_path, GraphSession session);
  friend std::unique_ptr<GraphHandle> start_graph(
    const std::string & exec_config_json_path, GraphSession session);

  std::atomic<bool> stop_{false};
  std::thread thread_;
  std::vector<std::shared_ptr<FrameSource>> registered_sources_;
};

std::unique_ptr<GraphHandle> start_graph(
  const std::string & exec_config_json_path, GraphSession session);

}  // namespace rcar_model
