#if !defined(DISABLE_ONNXRUNTIME)

#ifndef POSTPROC_H_
#define POSTPROC_H_

#include <onnxruntime_cxx_api.h>
#include <tvm/runtime/module.h>

#include <iostream>
#include <mutex>
#include <string>

inline std::size_t get_type_size(ONNXTensorElementDataType element_type) {
  switch (element_type) {
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8:
      return 1;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16:
      return 2;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT32:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT:
      return 4;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT64:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_COMPLEX64:
      return 8;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_COMPLEX128:
      return 16;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_STRING:
      throw std::runtime_error("string not yet supported");
    default:
      throw std::runtime_error("unknown onnx type to size not yet supported");
  }
}

struct ArrayInfo {
  ArrayInfo(std::vector<int64_t> shape, int64_t num_elements, int64_t num_dims,
            ONNXTensorElementDataType type)
      : shape_(shape), num_elements_(num_elements), num_dims_(num_dims), type_(type) {}
  std::vector<int64_t> shape_;
  int64_t num_elements_;
  int64_t num_dims_;
  ONNXTensorElementDataType type_;
};

class ONNXBlock {
 public:
  ONNXBlock(){};
  ONNXBlock(std::string model_path);

  int Run();

  void set_input(int idx, void* ptr) {
    auto n_elem = inputs[idx].num_elements_;
    auto shape = inputs[idx].shape_;
    input_tensors_[idx] =
        Ort::Value::CreateTensor(memory_info_, ptr, n_elem * get_type_size(inputs[idx].type_),
                                 shape.data(), shape.size(), inputs[idx].type_);
  }
  void* get_input(int idx) { return input_tensors_[idx].GetTensorMutableRawData(); }
  void* get_output(int idx) { return output_tensors_[idx].GetTensorMutableRawData(); }
  ONNXTensorElementDataType get_input_type(int idx) { return inputs[idx].type_; }
  ONNXTensorElementDataType get_output_type(int idx) { return outputs[idx].type_; }
  int16_t get_shape_size(int idx, int shape_idx);

  tvm::runtime::ShapeTuple get_output_shape(int idx);
  int64_t get_output_count() { return output_tensors_.size(); }

 private:
  Ort::AllocatorWithDefaultOptions allocator;
  Ort::Env env_;
  Ort::SessionOptions session_options_;
  Ort::Session session_{nullptr};

  std::vector<ArrayInfo> inputs;
  std::vector<ArrayInfo> outputs;
  std::vector<Ort::Value> input_tensors_;
  std::vector<Ort::Value> output_tensors_;

  Ort::MemoryInfo memory_info_ = Ort::MemoryInfo(nullptr);
  std::vector<std::string> input_names_;
  std::vector<std::string> output_names_;
  std::vector<const char*> input_names_data_;
  std::vector<const char*> output_names_data_;

  int Warmup_();
};

#endif /* POSTPROC_H_ */

#endif /* DISABLE_ONNXRUNTIME */
