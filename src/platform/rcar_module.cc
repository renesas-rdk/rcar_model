  #include "rcar_module.h"

  #include <tvm/runtime/data_type.h>

  RcarModule::RcarModule(RuntimeType rt, std::string model_path, std::string model_name,
                         std::string input_name)
      : runtime_type(rt), model_name(model_name), input_name(input_name),
        model_path(model_path) {
    std::cout << "Loading model library " << model_path << std::endl;
    if (runtime_type == TVM) {
      tvm.dev = {kDLCPU, 0};
      tvm.lib = tvm::runtime::Module::LoadFromFile(model_path);
      tvm.module = tvm.lib.GetFunction("default")(tvm.dev);
      tvm.set_input = tvm.module.GetFunction("set_input");
      tvm.set_input_zero_copy = tvm.module.GetFunction("set_input_zero_copy");
      tvm.get_input = tvm.module.GetFunction("get_input");
      tvm.get_input_info = tvm.module.GetFunction("get_input_info");
      tvm.get_num_inputs = tvm.module.GetFunction("get_num_inputs");
      tvm.get_output = tvm.module.GetFunction("get_output");
      tvm.run = tvm.module.GetFunction("run");
    }
  #if !defined(DISABLE_ONNXRUNTIME)
    else if (runtime_type == ONNX) {
      onnx = ONNXBlock(model_path);
    }
  #endif /* DISABLE_ONNXRUNTIME */
    cache_outputs_shapes();
    cache_outputs_types();
  }

  void RcarModule::run() {
    if (runtime_type == TVM) {
      tvm.run();
    }
  #if !defined(DISABLE_ONNXRUNTIME)
    else if (runtime_type == ONNX) {
      onnx.Run();
    }
  #endif /* DISABLE_ONNXRUNTIME */
  }

  void RcarModule::set_input(int from_idx, int to_idx, RcarModule& from) {
    if (from.runtime_type == TVM && runtime_type == TVM) {
      tvm::runtime::NDArray ptr = from.get_output_ndarray(from_idx);
      set_input_ndarray_zero_copy(ptr, to_idx);
    }
  #if !defined(DISABLE_ONNXRUNTIME)
    else {
      void* ptr = from.get_output(from_idx);
      onnx.set_input(to_idx, ptr);
    }
  #endif /* DISABLE_ONNXRUNTIME */
  }

  void RcarModule::set_input_ndarray_zero_copy(tvm::runtime::NDArray& ptr, int idx) {
    if (input_name.empty()) {
      tvm.set_input_zero_copy(idx, ptr);
    } else {
      tvm.set_input_zero_copy(input_name, ptr);
    }
  }

  #ifdef EXTERNAL_INIT
  void RcarModule::set_input_ndarray(tvm::runtime::NDArray& ptr, int idx) {
    if (input_name.empty()) {
      tvm.set_input(idx, ptr);
    } else {
      tvm.set_input(input_name, ptr);
    }
  }
  #endif /* EXTERNAL_INIT */

  void* RcarModule::get_input(int idx) {
    if (runtime_type == TVM) {
      tvm::runtime::NDArray input =
          input_name.empty() ? tvm.get_input(idx) : tvm.get_input(input_name);
      return input->data;
    }
  #if !defined(DISABLE_ONNXRUNTIME)
    else if (runtime_type == ONNX) {
      return onnx.get_input(idx);
    }
  #endif /* DISABLE_ONNXRUNTIME */
  }

  void* RcarModule::get_output(int idx) {
    void* ret = nullptr;
    if (runtime_type == TVM) {
      tvm::runtime::NDArray output = tvm.get_output(idx);
      ret = output->data;
    }
  #if !defined(DISABLE_ONNXRUNTIME)
    else if (runtime_type == ONNX) {
      ret = onnx.get_output(idx);
    }
  #endif /* DISABLE_ONNXRUNTIME */
    return ret;
  }

  tvm::runtime::NDArray RcarModule::get_output_ndarray(int idx) { return tvm.get_output(idx); }

  IndependentType RcarModule::get_input_type(int input_idx) {
    if (runtime_type == TVM) {
      tvm::runtime::Map<tvm::runtime::String, tvm::runtime::ObjectRef> tvm_input_info =
          tvm.get_input_info();
      auto dtype_info =
          tvm::runtime::GetRef<tvm::runtime::Map<tvm::runtime::String, tvm::runtime::ObjectRef>>(
              tvm_input_info["dtype"].as<tvm::runtime::MapNode>());

      tvm::String vdtype;
      if (!input_name.empty()) {
        vdtype = dtype_info.at(input_name).as<tvm::String>().value();
      } else {
        int idx = 0;
        for (auto& dtype : dtype_info) {
          if (idx == input_idx) {
            vdtype = dtype.second.as<tvm::String>().value();
            break;
          }
          idx++;
        }
      }

      return convertTVMTypeToIndependentType(vdtype);
    }
  #if !defined(DISABLE_ONNXRUNTIME)
    else if (runtime_type == ONNX) {
      return convertONNXTypeToIndependentType(onnx.get_input_type(input_idx));
    }
  #endif /* DISABLE_ONNXRUNTIME */
  }

  tvm::runtime::ShapeTuple RcarModule::get_input_shape(int input_idx) {
    if (runtime_type == TVM) {
      tvm::runtime::Map<tvm::runtime::String, tvm::runtime::ObjectRef> tvm_input_info =
          tvm.get_input_info();
      auto shape_info =
          tvm::runtime::GetRef<tvm::runtime::Map<tvm::runtime::String, tvm::runtime::ObjectRef>>(
              tvm_input_info["shape"].as<tvm::runtime::MapNode>());

      tvm::runtime::ShapeTuple vshape;
      if (!input_name.empty()) {
        vshape = shape_info.at(input_name).as<tvm::runtime::ShapeTuple>().value();
      } else {
        int idx = 0;
        for (auto& shape : shape_info) {
          if (idx == input_idx) {
            vshape = shape.second.as<tvm::runtime::ShapeTuple>().value();
            break;
          }
          idx++;
        }
      }

      return vshape;
    }
  #if !defined(DISABLE_ONNXRUNTIME)
    else if (runtime_type == ONNX) {
      assert(false);
    }
  #endif /* DISABLE_ONNXRUNTIME */
  }

  void RcarModule::cache_outputs_types() {
    if (runtime_type == TVM) {
      tvm::runtime::PackedFunc get_num_outputs = tvm.module.GetFunction("get_num_outputs");

      int64_t num_outputs = get_num_outputs();
      for (int idx = 0; idx < num_outputs; ++idx) {
        tvm::runtime::NDArray array = tvm.get_output(idx);
        tvm::runtime::DataType dtype = array.DataType();
        outputs_types[idx] = convertTVMTypeToIndependentType(dtype);
      }
    }
  #if !defined(DISABLE_ONNXRUNTIME)
    else if (runtime_type == ONNX) {
      for (int64_t output_idx = 0; output_idx < onnx.get_output_count(); output_idx++) {
        outputs_types[output_idx] =
            convertONNXTypeToIndependentType(onnx.get_output_type(output_idx));
      }
    }
  #endif /* DISABLE_ONNXRUNTIME */
  }

  IndependentType RcarModule::get_output_type(int output_idx) { return outputs_types[output_idx]; }

  void RcarModule::cache_outputs_shapes() {
    if (runtime_type == TVM) {
      tvm::runtime::PackedFunc get_num_outputs = tvm.module.GetFunction("get_num_outputs");

      int64_t num_outputs = get_num_outputs();
      for (int idx = 0; idx < num_outputs; ++idx) {
        tvm::runtime::NDArray array = tvm.get_output(idx);
        tvm::runtime::ShapeTuple shape_info = array.Shape();
        outputs_shapes[idx] = shape_info;
      }
    }
  }

  tvm::runtime::ShapeTuple RcarModule::get_output_shape(int output_idx) {
  #if !defined(DISABLE_ONNXRUNTIME)
    if (runtime_type == ONNX) {
      return onnx.get_output_shape(output_idx);
    }
  #endif /* DISABLE_ONNXRUNTIME */
    return outputs_shapes[output_idx];
  }

  std::string const& RcarModule::get_model_name() const { return model_name; }
