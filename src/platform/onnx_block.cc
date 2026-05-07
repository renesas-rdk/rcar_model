#if !defined(DISABLE_ONNXRUNTIME)

#include "onnx_block.h"

#include <onnxruntime_cxx_api.h>

#include <iostream>
#include <string>
#include <thread>

ONNXBlock::ONNXBlock(std::string model_path) : session_{nullptr} {
  session_options_.DisableCpuMemArena();
  session_options_.SetIntraOpNumThreads(std::min(4, (int)std::thread::hardware_concurrency()));
  session_options_.SetInterOpNumThreads(std::min(4, (int)std::thread::hardware_concurrency()));
  session_options_.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
  try {
    session_ = Ort::Session(env_, model_path.c_str(), session_options_);
  } catch (Ort::Exception& e) {
    std::cerr << "Failed to create onnx runtime session" << std::endl;
    return;
  }

  memory_info_ = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeCPU);

  size_t input_count = session_.GetInputCount();
  input_names_.reserve(input_count);
  for (size_t input_idx = 0; input_idx < input_count; ++input_idx) {
    int64_t tensor_size = 1;

    std::vector<int64_t> shape =
        session_.GetInputTypeInfo(input_idx).GetTensorTypeAndShapeInfo().GetShape();
    for (int64_t val : shape) {
      tensor_size *= val;
    }
    inputs.push_back(ArrayInfo(
        shape, tensor_size, shape.size(),
        session_.GetInputTypeInfo(input_idx).GetTensorTypeAndShapeInfo().GetElementType()));

    input_tensors_.push_back(Ort::Value(nullptr));
    input_names_.push_back(session_.GetInputNameAllocated(input_idx, allocator).get());
    input_names_data_.push_back(input_names_.back().c_str());
  }

  size_t output_count = session_.GetOutputCount();
  output_names_.reserve(output_count);
  for (size_t output_idx = 0; output_idx < output_count; ++output_idx) {
    int64_t tensor_size = 1;

    std::vector<int64_t> shape =
        session_.GetOutputTypeInfo(output_idx).GetTensorTypeAndShapeInfo().GetShape();
    for (int64_t val : shape) {
      tensor_size *= val;
    }

    outputs.push_back(ArrayInfo(
        shape, tensor_size, shape.size(),
        session_.GetOutputTypeInfo(output_idx).GetTensorTypeAndShapeInfo().GetElementType()));

    output_tensors_.push_back(Ort::Value(nullptr));
    output_names_.push_back(session_.GetOutputNameAllocated(output_idx, allocator).get());
    output_names_data_.push_back(output_names_.back().c_str());
  }

  /* the output buffers for onnx are only allocated after the first execution,
   * to be able to connect the buffer outputs we'll need to execute all
   * onnx models at least once */
  Warmup_();
}

int ONNXBlock::Warmup_() {
  std::vector<Ort::Value> warmup_input_tensors_;
  /* might be a better way to write that */
  std::vector<void*> input_buffers;

  for (auto& input_info : inputs) {
    auto n_elem = input_info.num_elements_;
    auto shape = input_info.shape_;
    void* ptr = malloc(n_elem * get_type_size(input_info.type_));
    warmup_input_tensors_.push_back(
        Ort::Value::CreateTensor(memory_info_, ptr, n_elem * get_type_size(input_info.type_),
                                 shape.data(), shape.size(), input_info.type_));
    input_buffers.push_back(ptr);
  }

  try {
    output_tensors_ = session_.Run(Ort::RunOptions{nullptr}, input_names_data_.data(),
                                   warmup_input_tensors_.data(), warmup_input_tensors_.size(),
                                   output_names_data_.data(), output_names_.size());
  } catch (Ort::Exception& e) {
    std::cout << e.what() << std::endl;
    std::exit(0);
    return 1;
  }

  for (void* input_buffer : input_buffers) {
    free(input_buffer);
  }

  return 0;
}

int ONNXBlock::Run() {
  try {
    output_tensors_ =
        session_.Run(Ort::RunOptions{nullptr}, input_names_data_.data(), input_tensors_.data(),
                     input_tensors_.size(), output_names_data_.data(), output_names_.size());
  } catch (Ort::Exception& e) {
    std::cout << e.what() << std::endl;
    std::exit(0);
    return 1;
  }

  return 0;
}

int16_t ONNXBlock::get_shape_size(int idx, int shape_idx) {
  int16_t dim_size = output_tensors_[idx].GetTensorTypeAndShapeInfo().GetShape()[shape_idx];
  return dim_size;
}

tvm::runtime::ShapeTuple ONNXBlock::get_output_shape(int output_idx) {
  auto shape =
      tvm::runtime::ShapeTuple(output_tensors_[output_idx].GetTensorTypeAndShapeInfo().GetShape());

  return shape;
}

#endif /* DISABLE_ONNXRUNTIME */
