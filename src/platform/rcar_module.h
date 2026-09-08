#ifndef MODULE_H
#define MODULE_H

#include <tvm/runtime/module.h>

#include <string>

#include "independent_type.h"

#if !defined(DISABLE_ONNXRUNTIME)
#include <onnxruntime_cxx_api.h>

#include "onnx_block.h"
#endif /* DISABLE_ONNXRUNTIME */

struct tvm_module {
  DLDevice dev;
  tvm::runtime::Module lib;
  tvm::runtime::Module module;
  tvm::runtime::PackedFunc set_input;
  tvm::runtime::PackedFunc set_input_zero_copy;
  tvm::runtime::PackedFunc get_input;
  tvm::runtime::PackedFunc get_input_info;
  tvm::runtime::PackedFunc get_num_inputs;
  tvm::runtime::PackedFunc get_output;
  tvm::runtime::PackedFunc run;

  std::vector<tvm::runtime::NDArray> inputs;
};

typedef enum RuntimeType_ { TVM, ONNX } RuntimeType;

class RcarModule {
 public:
  RcarModule(RuntimeType rt, std::string model_path, std::string model_name,
             std::string input_name = {});

  void run();
  void set_input(int from_idx, int to_idx, RcarModule& from);
  void* get_input(int idx);
  void* get_output(int idx);

  IndependentType get_input_type(int idx);
  IndependentType get_output_type(int idx);

  tvm::runtime::ShapeTuple get_input_shape(int input_idx);
  tvm::runtime::ShapeTuple get_output_shape(int idx);

#ifdef EXTERNAL_INIT
  inline tvm::runtime::NDArray allocate_buffer(tvm::runtime::ShapeTuple shape,
                                               DLDataType datatype) {
    return tvm::runtime::NDArray::Empty(shape, datatype, tvm.dev);
  };

  void set_input_ndarray(tvm::runtime::NDArray& ptr, int idx);
#endif /* EXTERNAL_INIT */

  std::string const& get_model_name() const;

 private:
  RuntimeType runtime_type;
  std::string model_name;
  std::string input_name;

#if !defined(DISABLE_ONNXRUNTIME)
  ONNXBlock onnx;
#endif /* DISABLE_ONNXRUNTIME */
  tvm_module tvm;

  std::string model_path;
  std::map<int, tvm::runtime::ShapeTuple> outputs_shapes;
  std::map<int, IndependentType> outputs_types;

  void set_input_ndarray_zero_copy(tvm::runtime::NDArray& ptr, int idx);
  tvm::runtime::NDArray get_output_ndarray(int idx);

  void cache_outputs_shapes();
  void cache_outputs_types();
};

#endif /* MODULE_H */
