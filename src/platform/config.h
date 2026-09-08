#ifndef CONFIG_H_
#define CONFIG_H_

#include <filesystem>
#include <optional>
#include <string_view>
#include <unordered_map>
#include <variant>

#include "json.hpp"
#include "rcar_module.h"

namespace fs = std::filesystem;
using ordered_json = nlohmann::ordered_json;

struct config {
 public:
  static std::string runtime_name(RuntimeType r) {
    switch (r) {
      case RuntimeType::TVM:
        return "tvm";
      case RuntimeType::ONNX:
        return "onnx";
    }
  }

 private:
  static RuntimeType to_runtime(std::string_view context, std::string_view run) {
    if (run == "tvm") {
      return RuntimeType::TVM;
    } else if (run == "onnx") {
      return RuntimeType::ONNX;
    } else {
      throw std::runtime_error{"[" + std::string{context} + "] invalid runtime " +
                               std::string{run}};
    }
  }

  static void assert_is_identifier(std::string_view context, std::string_view s) {
    if (s.empty() || std::find_if_not(s.begin(), s.end(), [](char ch) {
                       return isalnum(ch) || ch == '_' || ch == '-';
                     }) != s.end())
      throw std::runtime_error{"[" + std::string{context} +
                               "] invalid identifier ([-0-9A-Z_a-z]+): " + std::string{s}};
  }

  static void assert_has(std::string_view context, ordered_json const& js, std::string_view key) {
    if (!js.contains(key)) {
      throw std::runtime_error{"[" + std::string{context} + "] expected key " + std::string{key}};
    }
  }
  static void assert_has_integer(std::string_view context, ordered_json const& js,
                                 std::string_view key) {
    assert_has(context, js, key);
    if (!js[key].is_number_integer()) {
      throw std::runtime_error{"[" + std::string{context} + "::" + std::string{key} +
                               "] expected integer"};
    }
  }
  static void assert_has_unsigned(std::string_view context, ordered_json const& js,
                                  std::string_view key) {
    assert_has(context, js, key);
    if (!js[key].is_number_unsigned()) {
      throw std::runtime_error{"[" + std::string{context} + "::" + std::string{key} +
                               "] expected unsigned integer"};
    }
  }
  static void assert_has_boolean(std::string_view context, ordered_json const& js,
                                 std::string_view key) {
    assert_has(context, js, key);
    if (!js[key].is_boolean()) {
      throw std::runtime_error{"[" + std::string{context} + "::" + std::string{key} +
                               "] expected boolean"};
    }
  }
  static void assert_has_floating(std::string_view context, ordered_json const& js,
                                  std::string_view key) {
    assert_has(context, js, key);
    if (!js[key].is_number_float()) {
      throw std::runtime_error{"[" + std::string{context} + "::" + std::string{key} +
                               "] expected floating point"};
    }
  }
  static void assert_is_string(std::string_view context, ordered_json const& js) {
    if (!js.is_string()) {
      throw std::runtime_error{"[" + std::string{context} + "] expected string"};
    }
  }
  static void assert_has_string(std::string_view context, ordered_json const& js,
                                std::string_view key) {
    assert_has(context, js, key);
    assert_is_string(std::string{context} + "::" + std::string{key}, js[key]);
  }
  static void assert_has_file_path(std::string_view context, ordered_json const& js,
                                   std::string_view key) {
    assert_has_string(context, js, key);

    fs::path p{js[key]};
    if (!(fs::exists(p) &&
          (fs::is_regular_file(p) || (fs::is_symlink(p) && fs::is_regular_file(fs::status(p)))))) {
      throw std::runtime_error{"[" + std::string{context} + "::" + std::string{key} +
                               "] expected a path to a regular file "
                               "(or a symlink to one): " +
                               std::string{js[key]}};
    }
  }
  static void assert_has_folder_path(std::string_view context, ordered_json const& js,
                                     std::string_view key) {
    assert_has_string(context, js, key);

    fs::path p{js[key]};
    if (!(fs::exists(p) &&
          (fs::is_directory(p) || (fs::is_symlink(p) && fs::is_directory(fs::status(p)))))) {
      throw std::runtime_error{"[" + std::string{context} + "::" + std::string{key} +
                               "] expected a path to a directory "
                               "(or a symlink to one): " +
                               std::string{js[key]}};
    }
  }
  static void assert_is_object(std::string_view context, ordered_json const& js) {
    if (!js.is_object()) {
      throw std::runtime_error{"[" + std::string{context} + "] expected object"};
    }
  }
  static void assert_has_object(std::string_view context, ordered_json const& js,
                                std::string_view key) {
    assert_has(context, js, key);
    assert_is_object(std::string{context} + "::" + std::string{key}, js[key]);
  }
  static void assert_is_array(std::string_view context, ordered_json const& js) {
    if (!js.is_array()) {
      throw std::runtime_error{"[" + std::string{context} + "] expected array"};
    }
  }
  static void assert_has_array(std::string_view context, ordered_json const& js,
                               std::string_view key) {
    assert_has(context, js, key);
    assert_is_array(std::string{context} + "::" + std::string{key}, js[key]);
  }

  template <class T>
  using rm_const = std::remove_const_t<T>;

 public:
  struct app_opts {
    unsigned frame_per_loop{};
    unsigned number_of_loops{};
    bool warmup{};

    app_opts() = default;

    [[nodiscard]] app_opts(ordered_json const& js) {
      assert_has_unsigned("config::app-opts", js, "frame_per_loop");
      frame_per_loop = js["frame_per_loop"];

      assert_has_unsigned("config::app-opts", js, "number_of_loops");
      number_of_loops = js["number_of_loops"];

      assert_has_boolean("config::app-opts", js, "warmup");
      warmup = js["warmup"];
    }
  };

  // currently only tracks stream_input, but other properties may be present in the json
  struct compile_opts {
    bool stream_input{};

    compile_opts() = default;

    [[nodiscard]] compile_opts(ordered_json const& js) {
      assert_has_boolean("config::compile-opts", js, "stream_input");
      stream_input = js["stream_input"];
    }
  };

  struct quant {
    float scale{};
    signed zero{};

    quant() = default;

    [[nodiscard]] quant(ordered_json const& js) {
      assert_has_floating("config::quant", js, "scale");
      scale = js["scale"];

      assert_has_integer("config::quant", js, "zero");
      zero = js["zero"];
    }
  };

  struct input {
    std::string name;
    std::optional<fs::path> file{};
    std::optional<fs::path> folder{};
    std::optional<config::quant> quantize{};

    input() = default;

    [[nodiscard]] input(ordered_json const& js, std::string const& key, bool stream_input)
        : name{key} {
      if (js.contains("file")) {
        assert_has_file_path("config::input", js, "file");
        file = rm_const<decltype(file)>{js["file"]};
      }

      if (js.contains("folder")) {
        assert_has_folder_path("config::input", js, "folder");
        folder = rm_const<decltype(file)>{js["folder"]};
      }

      if (js.contains("quantize")) quantize = config::quant{js["quantize"]};
#ifndef LIVE_CAMERA
      if (!!file == !!folder)
        throw std::runtime_error{"must specify either a file or a folder input path"};
      if (!!folder != stream_input)
        throw std::runtime_error{"stream_input requires that all inputs are folders"};
#endif
    }
  };

  struct output {
    struct elem;

    std::string name;
    std::vector<elem> elems;

    struct elem {
      std::optional<config::quant> dequantize{};

      elem() = default;

      [[nodiscard]] elem(ordered_json const& js) {
        if (js.contains("dequantize")) dequantize = config::quant{js["dequantize"]};
      }
    };

    output() = default;

    [[nodiscard]] output(ordered_json const& js, std::string const& key) : name{key} {
      assert_is_array("config::outputs", js);
      for (std::size_t i = 0; i < js.size(); ++i) {
        elems.push_back(elem{js[i]});
      }
    }
  };

  struct model {
    std::string name;
    fs::path file{};
    RuntimeType runtime{};
    std::string input_name{};

    model() = default;

    [[nodiscard]] model(ordered_json const& js, std::string const& key) : name{key} {
      assert_has_file_path("config::model", js, "file");
      file = rm_const<decltype(file)>{js["file"]};

      assert_has_string("config::model", js, "runtime");
      runtime = to_runtime("config::model", std::string{js["runtime"]});

      // Optional. Bind the app-fed input by its graph name instead of by port
      // index. tvm_cch can expose a model's constant tensors as extra graph
      // inputs, so index 0 is not necessarily the image; tvm_cdh has a single
      // input and is unaffected either way.
      if (js.contains("input_name")) {
        input_name = std::string{js["input_name"]};
      }
    }
  };

  struct connection {
    struct endpoint {
      std::string name{};
      std::uint16_t port{};
      std::uint16_t sample{};

      [[nodiscard]] bool operator==(endpoint const& that) {
        return name == that.name && port == that.port && sample == that.sample;
      }
      [[nodiscard]] bool operator!=(endpoint const& that) { return !(*this == that); }
    };

    endpoint src{};
    endpoint dst{};

    [[nodiscard]] bool operator==(connection const& that) {
      return src == that.src && dst == that.dst;
    }
    [[nodiscard]] bool operator!=(connection const& that) { return !(*this == that); }

   private:
    struct parser {
      std::string_view src_name;
      std::string_view src_port;
      std::string_view src_sample;
      std::string_view dst_name;
      std::string_view dst_port;
      std::string_view dst_sample;
      [[nodiscard]] parser(std::string_view const str) {
        enum {
          s_init,
          s_src_name,
          s_src_port,
          s_after_src_port,
          s_src_sample,
          s_after_src,
          s_arrow,
          s_after_arrow,
          s_dst_name,
          s_dst_port,
          s_after_dst_port,
          s_dst_sample,
          s_end,
          s_fail,
        } state{s_init};
        std::size_t begin{};
        for (std::size_t i = 0; i < str.size(); ++i) {
          switch (state) {
            case s_init: {
              if (std::isalnum(str[i]) || str[i] == '_' || str[i] == '-') {
                begin = i;
                state = s_src_name;
              } else if (!std::isspace(str[i])) {
                state = s_fail;
              }
            } break;
            case s_src_name: {
              if (str[i] == '[') {
                src_name = str.substr(begin, i - begin);
                begin = i + 1;
                state = s_src_port;
              } else if (!std::isalnum(str[i]) && str[i] != '_' && str[i] != '-') {
                state = s_fail;
              }
            } break;
            case s_src_port: {
              if (str[i] == ']') {
                src_port = str.substr(begin, i - begin);
                state = s_after_src_port;
              } else if (!std::isdigit(str[i])) {
                state = s_fail;
              }
            } break;
            case s_after_src_port: {
              if (str[i] == '[') {
                begin = i + 1;
                state = s_src_sample;
              } else if (str[i] == '-') {
                state = s_arrow;
              } else {
                state = std::isspace(str[i]) ? s_after_src : s_fail;
              }
            } break;
            case s_src_sample: {
              if (str[i] == ']') {
                src_sample = str.substr(begin, i - begin);
                state = s_after_src;
              } else if (!std::isdigit(str[i])) {
                state = s_fail;
              }
            } break;
            case s_after_src: {
              if (str[i] == '-') {
                state = s_arrow;
              } else if (!std::isspace(str[i])) {
                state = s_fail;
              }
            } break;
            case s_arrow: {
              state = str[i] == '>' ? s_after_arrow : s_fail;
            } break;
            case s_after_arrow: {
              if (std::isalnum(str[i]) || str[i] == '_' || str[i] == '-') {
                begin = i;
                state = s_dst_name;
              } else if (!std::isspace(str[i])) {
                state = s_fail;
              }
            } break;
            case s_dst_name: {
              if (str[i] == '[') {
                dst_name = str.substr(begin, i - begin);
                begin = i + 1;
                state = s_dst_port;
              } else if (!std::isalnum(str[i]) && str[i] != '_' && str[i] != '-') {
                state = s_fail;
              }
            } break;
            case s_dst_port: {
              if (str[i] == ']') {
                dst_port = str.substr(begin, i - begin);
                state = s_after_dst_port;
              } else if (!std::isdigit(str[i])) {
                state = s_fail;
              }
            } break;
            case s_after_dst_port: {
              if (str[i] == '[') {
                begin = i + 1;
                state = s_dst_sample;
              } else {
                state = std::isspace(str[i]) ? s_end : s_fail;
              }
            } break;
            case s_dst_sample: {
              if (str[i] == ']') {
                dst_sample = str.substr(begin, i - begin);
                state = s_end;
              } else if (!std::isdigit(str[i])) {
                state = s_fail;
              }
            } break;
            case s_end: {
              state = std::isspace(str[i]) ? s_end : s_fail;
            } break;
            case s_fail: {
              throw std::runtime_error{
                  "invalid connection (not in form from[output_idx]([batch_sample])? -> "
                  "to[input_idx]([batch_sample])?): " +
                  std::string{str}};
              i = str.size();
            } break;
          }
        }
      }
    };
    [[nodiscard]] connection(std::string str, parser p)
        : src{std::string{p.src_name}, static_cast<std::uint16_t>(std::atoi(p.src_port.data())),
              p.src_sample.size() ? static_cast<std::uint16_t>(std::atoi(p.src_sample.data()))
                                  : std::uint16_t{}},
          dst{std::string{p.dst_name}, static_cast<std::uint16_t>(std::atoi(p.dst_port.data())),
              p.dst_sample.size() ? static_cast<std::uint16_t>(std::atoi(p.dst_sample.data()))
                                  : std::uint16_t{}} {}
    [[nodiscard]] connection(std::string str) : connection{str, parser{str}} {}

   public:
    connection() = default;

    [[nodiscard]] connection(ordered_json const& js)
        : connection{[&] {
            assert_is_string("config::connection", js);
            return std::string{js};
          }()} {}
  };

  config::app_opts app_opts;
  config::compile_opts compile_opts;

  std::vector<input> inputs{};
  std::vector<output> outputs{};
  std::vector<model> models{};

  std::vector<connection> connections{};

  // indices of input, output, and model vectors (listed in order as written in config file)
  std::unordered_map<std::string, std::size_t> input_idxs{};
  std::unordered_map<std::string, std::size_t> output_idxs{};
  std::unordered_map<std::string, std::size_t> model_idxs{};

  struct steps_decl;
  struct threads_decl;
  struct workers_decl;
  struct steps_decl {
    std::vector<
        std::variant<std::shared_ptr<steps_decl>, std::shared_ptr<threads_decl>, std::string>>
        steps;
    [[nodiscard]] steps_decl(std::unordered_map<std::string, std::size_t> const& model_idxs,
                             ordered_json const& js);

    [[nodiscard]] decltype(steps)::const_iterator begin() const { return steps.begin(); }
    [[nodiscard]] decltype(steps)::const_iterator end() const { return steps.end(); }
    [[nodiscard]] decltype(steps)::size_type size() const { return steps.size(); }
    [[nodiscard]] decltype(steps)::const_reference operator[](std::size_t i) const {
      return steps[i];
    }
  };
  struct threads_decl {
    std::vector<
        std::variant<std::shared_ptr<steps_decl>, std::shared_ptr<threads_decl>, std::string>>
        threads;
    [[nodiscard]] threads_decl(std::unordered_map<std::string, std::size_t> const& model_idxs,
                               ordered_json const& js);

    [[nodiscard]] decltype(threads)::const_iterator begin() const { return threads.begin(); }
    [[nodiscard]] decltype(threads)::const_iterator end() const { return threads.end(); }
    [[nodiscard]] decltype(threads)::size_type size() const { return threads.size(); }
    [[nodiscard]] decltype(threads)::const_reference operator[](std::size_t i) const {
      return threads[i];
    }
  };
  struct workers_decl {
    std::vector<
        std::variant<std::shared_ptr<steps_decl>, std::shared_ptr<threads_decl>, std::string>>
        workers;
    [[nodiscard]] workers_decl(std::unordered_map<std::string, std::size_t> const& model_idxs,
                               ordered_json const& js);

    [[nodiscard]] decltype(workers)::const_iterator begin() const { return workers.begin(); }
    [[nodiscard]] decltype(workers)::const_iterator end() const { return workers.end(); }
    [[nodiscard]] decltype(workers)::size_type size() const { return workers.size(); }
    [[nodiscard]] decltype(workers)::const_reference operator[](std::size_t i) const {
      return workers[i];
    }
  };

  std::optional<steps_decl> steps{};
  std::optional<threads_decl> threads{};
  std::optional<workers_decl> workers{};

  config() = default;

  [[nodiscard]] config(ordered_json const& js) {
    assert_has("config", js, "app-opts");
    app_opts = {js["app-opts"]};

    assert_has("config", js, "compile-opts");
    compile_opts = {js["compile-opts"]};

    assert_has_object("config", js, "inputs");
    for (auto const& [jk, v] : js["inputs"].items()) {
      std::string k{jk};
      assert_is_identifier("config::inputs", k);
      input_idxs[k] = inputs.size();
      inputs.push_back(input{v, k, compile_opts.stream_input});
    }

    if (inputs.empty())
      throw std::runtime_error{"config::inputs is empty! double-check the exec_config.json"};

    assert_has_object("config", js, "outputs");
    for (auto const& [jk, v] : js["outputs"].items()) {
      std::string k{jk};
      assert_is_identifier("config::outputs", k);
      output_idxs[k] = outputs.size();
      outputs.push_back(output{v, k});
    }

    if (inputs.empty())
      throw std::runtime_error{
          "config::outputs is empty! double-check the exec_config.json. note that even if no "
          "dequantization is needed, an object {} must be provided for each output index"};

    assert_has_object("config", js, "models");
    for (auto const& [jk, v] : js["models"].items()) {
      std::string k{jk};
      assert_is_identifier("config::models", k);
      model_idxs[k] = models.size();
      models.push_back(model{v, k});
    }

    if (inputs.empty())
      throw std::runtime_error{"config::models is empty! double-check the exec_config.json"};

    assert_has_array("config", js, "connections");
    ordered_json jsconn = js["connections"];
    connections.resize(jsconn.size());
    for (std::size_t i = 0; i < jsconn.size(); ++i) connections[i] = {jsconn[i]};

    if (connections.empty())
      throw std::runtime_error{"config::connections is empty! double-check the exec_config.json"};

    if (js.contains("steps")) {
      if (js.contains("threads") || js.contains("workers"))
        throw std::runtime_error{"steps, threads, and workers are mutually exclusive"};
      steps = {model_idxs, js["steps"]};
    }

    if (js.contains("threads")) {
      if (js.contains("steps") || js.contains("workers"))
        throw std::runtime_error{"steps, threads, and workers are mutually exclusive"};
      threads = {model_idxs, js["threads"]};
    }

    if (js.contains("workers")) {
      if (js.contains("steps") || js.contains("threads"))
        throw std::runtime_error{"steps, threads, and workers are mutually exclusive"};
      workers = {model_idxs, js["workers"]};
    }

    if (!steps && !threads && !workers) {
      throw std::runtime_error{"must specify either steps, threads, or workers at the top level"};
    }
    for (auto& v : connections) {
      if (output_idxs.count(v.dst.name)) {
        if (v.dst.port >= outputs[output_idxs.at(v.dst.name)].elems.size())
          throw std::runtime_error{
              "output elem [" + std::to_string(v.dst.port) + "] for " + v.dst.name +
              " must be less than the outputs array size [" +
              std::to_string(outputs[output_idxs.at(v.dst.name)].elems.size()) + "]"};
      }
    }
  }
};

[[nodiscard]] inline config::steps_decl::steps_decl(
    std::unordered_map<std::string, std::size_t> const& model_idxs, ordered_json const& js) {
  assert_is_array("config::steps", js);
  if (js.empty()) {
    throw std::runtime_error{"steps array cannot be empty"};
  }
  for (auto& v : js) {
    if (v.is_string()) {
      if (!model_idxs.count(v)) {
        throw std::runtime_error{"invalid step \"" + std::string{v} +
                                 "\"; must be a registered model name"};
      }
      steps.push_back(std::string{v});
    } else {
      assert_is_object("config::steps::<step>", v);
      if (v.contains("workers"))
        throw std::runtime_error{"workers can only be specified at the top level"};
      if (v.contains("steps")) {
        if (v.contains("threads"))
          throw std::runtime_error{"cannot specify both steps and threads together"};
        steps.push_back(std::make_shared<steps_decl>(model_idxs, v["steps"]));
      } else if (v.contains("threads")) {
        if (v.contains("steps"))
          throw std::runtime_error{"cannot specify both steps and threads together"};
        steps.push_back(std::make_shared<threads_decl>(model_idxs, v["threads"]));
      }
    }
  }
}

[[nodiscard]] inline config::threads_decl::threads_decl(
    std::unordered_map<std::string, std::size_t> const& model_idxs, ordered_json const& js) {
  assert_is_array("config::threads", js);
  for (auto& v : js) {
    if (v.is_string()) {
      if (!model_idxs.count(v)) {
        throw std::runtime_error{"invalid thread \"" + std::string{v} +
                                 "\"; must be a registered model name"};
      }
      threads.push_back(std::string{v});
    } else {
      assert_is_object("config::threads::<thread>", v);
      if (v.contains("workers"))
        throw std::runtime_error{"workers can only be specified at the top level"};
      if (v.contains("steps")) {
        if (v.contains("threads"))
          throw std::runtime_error{"cannot specify both steps and threads together"};
        threads.push_back(std::make_shared<steps_decl>(model_idxs, v["steps"]));
      } else if (v.contains("threads")) {
        if (v.contains("steps"))
          throw std::runtime_error{"cannot specify both steps and threads together"};
        threads.push_back(std::make_shared<threads_decl>(model_idxs, v["threads"]));
      }
    }
  }
}

[[nodiscard]] inline config::workers_decl::workers_decl(
    std::unordered_map<std::string, std::size_t> const& model_idxs, ordered_json const& js) {
  assert_is_array("config::workers", js);
  for (auto& v : js) {
    if (v.is_string()) {
      if (!model_idxs.count(v)) {
        throw std::runtime_error{"invalid worker \"" + std::string{v} +
                                 "\"; must be a registered model name"};
      }
      workers.push_back(std::string{v});
    } else {
      assert_is_object("config::workers::<worker>", v);
      if (v.contains("steps")) {
        if (v.contains("threads"))
          throw std::runtime_error{"cannot specify both steps and threads together"};
        workers.push_back(std::make_shared<steps_decl>(model_idxs, v["steps"]));
      } else if (v.contains("threads")) {
        if (v.contains("steps"))
          throw std::runtime_error{"cannot specify both steps and threads together"};
        workers.push_back(std::make_shared<threads_decl>(model_idxs, v["threads"]));
      }
    }
  }
}

#endif
