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

// Entry-point bundle for start_graph(). The three callbacks fire once per
// name in the JSON; relative paths in the JSON resolve against the JSON's
// own directory.
struct GraphSession
{
  // Per `models.<name>`: return the BaseModel for that name. nullptr leaves
  // the model unbacked (vendor module runs without our adapter).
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

  // Signal the runner to exit at the next iteration boundary. Idempotent.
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
