#include "collections.h"

#include <algorithm>
#include <filesystem>
#include <regex>

#include "common.h"
#include "config.h"
#include "prepostproc.h"
#include "stream_helpers.h"

streamed_inputs::streamed_inputs(config const& conf) {
  if (!conf.compile_opts.stream_input)
    throw std::logic_error{
        "streamed_inputs unary ctor should not be called if conf.app_opts.stream_input is set"};
  for (auto const& in : conf.inputs) {
    for (auto const& conn : conf.connections) {
      if (conn.src.name == in.name) {
        _data[conn.dst.name] = {};
      }
    }
  }
}

// matches two filenames according to the following rules:
// - the rightmost '.' is considered the start of an extension, which is ignored
// - if the two basenames end with a number,
//   - and both of the prefixes before that number match, then the suffixes are compared numerically
// - else, the basenames are compared lexicographically
[[nodiscard]] static bool compare_filenames(fs::path const& a, fs::path const& b) {
  std::regex re("\\d+$");
  std::smatch matchA, matchB;

  std::string baseA = a.filename().string();
  std::string baseB = b.filename().string();
  baseA = baseA.substr(0, baseA.find_last_of('.'));
  baseB = baseB.substr(0, baseB.find_last_of('.'));

  if (std::regex_search(baseA, matchA, re) && std::regex_search(baseB, matchB, re) &&
      baseA.substr(0, matchA.position()) == baseB.substr(0, matchB.position())) {
    int numA = std::stoi(matchA.str());
    int numB = std::stoi(matchB.str());
    return numA < numB;
  }

  return baseA < baseB;
}

[[nodiscard]] static std::vector<fs::path> list_image_files(fs::path const& dir) noexcept {
  static const std::set<std::string> image_exts = {".jpg", ".jpeg", ".png", ".bmp"};
  std::vector<fs::path> res{};
  for (const auto& ent : std::filesystem::directory_iterator{dir}) {
    std::string ext_str = ent.path().extension().string();
    std::transform(ext_str.begin(), ext_str.end(), ext_str.begin(), ::tolower);
    if (std::filesystem::is_regular_file(ent) && (image_exts.find(ext_str) != image_exts.end())) {
      res.push_back(ent);
    }
  }
  return res;
}

static void connect_input_to_tvm_model(config const& conf, config::input const& input,
                                       RcarModule& model, config::connection const& conn,
                                       streamed_inputs& stream_data) {
#ifndef LIVE_CAMERA
  fs::path in = input.file ? *input.file : *input.folder;
  std::cout << "Setting input " << conn.dst.name << ":" << conn.dst.port << " with " << in.c_str()
            << std::endl;
#endif
  tvm::runtime::ShapeTuple vshape = model.get_input_shape(conn.dst.port);
  IndependentType vdtype = model.get_input_type(conn.dst.port);

#ifdef EXTERNAL_INIT
  std::cout << "Allocate External TVM Buffer" << std::endl;
  int32_t bitcount = independentTypeBitCount(vdtype);
  DLDataTypeCode tvm_type = independentTypeToTVMTypeCode(vdtype);
  tvm::runtime::NDArray ext_input_data =  model.allocate_buffer(vshape, DLDataType{tvm_type, bitcount, 1});
  void* data = static_cast<void*>(ext_input_data->data);
#else
  std::cout << "Get Internal TVM Buffer" << std::endl;
  void* data = model.get_input(conn.dst.port);
#endif /* EXTERNAL_INIT */

  quantization_parameters quant{};
  if (input.quantize) {
    quant.scale_factor = input.quantize->scale;
    quant.zero_point = input.quantize->zero;
  } else {
    quant.scale_factor = 1;
    quant.zero_point = 0;
  }
  if (!conf.compile_opts.stream_input) {
    preprocess_input(model.get_model_name().c_str(), conn.dst.port, data, vshape, vdtype,
                     input.file->c_str(), quant, nullptr);
  } else {
    stream_data.at(conn.dst.name).input = {vshape, vdtype, data, quant, conn.dst.port};
#ifndef LIVE_CAMERA
    stream_data.at(conn.dst.name).files = list_image_files(*input.folder);
    std::sort(stream_data.at(conn.dst.name).files.begin(),
              stream_data.at(conn.dst.name).files.end(), compare_filenames);
#endif
  }
#ifdef EXTERNAL_INIT
  model.set_input_ndarray(ext_input_data, conn.dst.port);
#endif/* EXTERNAL_INIT */
}

static void connect_input_to_onnx_model(config::input const& input, RcarModule& model,
                                        config::connection const& conn) = delete;

static void connect_input_to_model(config const& conf,
                                   std::unordered_map<std::string, RcarModule>& mods,
                                   config::connection const& conn, streamed_inputs& stream_data) {
  auto& input = conf.inputs[conf.input_idxs.at(conn.src.name)];
  auto& model = mods.at(conn.dst.name);

  if (conf.models[conf.model_idxs.at(conn.dst.name)].runtime == TVM) {
    connect_input_to_tvm_model(conf, input, model, conn, stream_data);
  } else {
    assert(false);
    /* TODO: create a dtype and a shape for ONNX */
    // load_image(onnx_blocks[to_model].get_input(to_input_idx),
    //            vshape, vdtype,
    //            input_path, size, size, input_qp);
  }
}

static void connect_model_to_model(config const& conf,
                                   std::unordered_map<std::string, RcarModule>& mods,
                                   config::connection const& conn) {
  auto& src_name = conn.src.name;
  auto& dst_name = conn.dst.name;
  auto& src_model = mods.at(src_name);
  auto& dst_model = mods.at(dst_name);
  auto& src_conf = conf.models[conf.model_idxs.at(src_name)];
  auto& dst_conf = conf.models[conf.model_idxs.at(dst_name)];

  /* connecting from a different model */
  std::cout << "Connecting from " << src_name << ": " << conn.src.port
            << " type: " << config::runtime_name(src_conf.runtime) << std::endl;
  std::cout << "Connecting to " << dst_name << ":" << conn.dst.port
            << " type: " << config::runtime_name(dst_conf.runtime) << std::endl;

  /* already verified the runtime validity in load_models */
  dst_model.set_input(conn.src.port, conn.dst.port, src_model);
}

void modules::setup_connection(config const& conf, streamed_inputs& stream_data,
                               config::connection const& conn) {
  std::cout << "From node " << conn.src.name << std::endl;
  if (conf.input_idxs.count(conn.src.name)) {
    /* need to load from a file */
    connect_input_to_model(conf, _data, conn, stream_data);
  } else {
    connect_model_to_model(conf, _data, conn);
  }
}

modules::modules(config const& conf) {
  for (auto& model : conf.models) {
    if (model.runtime == RuntimeType::TVM) {
      _data.emplace(model.name,
                    RcarModule(TVM, model.file.string(), model.name, model.input_name));
    } else if (model.runtime == RuntimeType::ONNX) {
#if !defined(DISABLE_ONNXRUNTIME)
      _data.emplace(model.name, RcarModule(ONNX, model.file.string(), model.name));
#endif /* DISABLE_ONNXRUNTIME */
    } else {
      std::cerr << "Invalid runtime type for " << model.name << std::endl;
      exit(-1);
    }
  }
}

modules::~modules() {
  // OutputInfo entries borrow RcarModule pointers from _data. Drop them
  // before _data destroys the RcarModule instances they reference.
  clear_output_infos();
}
