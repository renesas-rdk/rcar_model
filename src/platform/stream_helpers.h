#ifndef __STREAM_HELPERS_H
#define __STREAM_HELPERS_H

#include <tvm/runtime/module.h>

#include <filesystem>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#if !defined(DISABLE_ONNXRUNTIME)
#include "onnx_block.h"
#endif /* DISABLE_ONNXRUNTIME */
#include "rcar_module.h"

#if 0
#define PRINTF(...) printf(__VA_ARGS__)
#else
#define PRINTF(...)
#endif

#define MEASURE_CMD(...)                                                                         \
  {                                                                                              \
    auto tstart = std::chrono::high_resolution_clock::now();                                     \
    __VA_ARGS__;                                                                                 \
    auto tend = std::chrono::high_resolution_clock::now();                                       \
    int64_t tstart_nano =                                                                        \
        std::chrono::duration_cast<std::chrono::nanoseconds>(tstart.time_since_epoch()).count(); \
    int64_t tend_nano =                                                                          \
        std::chrono::duration_cast<std::chrono::nanoseconds>(tend.time_since_epoch()).count();   \
    int64_t total = (tend_nano - tstart_nano) / 1e3;                                             \
    printf("Exec Time %d : %ld, %ld, %ld\n", id, tstart_nano, tend_nano, total);                 \
  }

struct quantization_parameters {
  float scale_factor;
  int zero_point;
};

struct InputData {
  tvm::runtime::ShapeTuple vshape;
  IndependentType vdtype;
  void* data;
  quantization_parameters input_qp;
  unsigned dest_port;
};

#if !defined(DISABLE_ONNXRUNTIME)
typedef void (*callback_fn)(int, ONNXBlock*);
#endif /* DISABLE_ONNXRUNTIME */

struct OutputInfo {
  RcarModule* module;
  quantization_parameters qp;
  int idx_in_model;
  int global_idx; /* unique index for the execution */
  IndependentType type;
  tvm::runtime::ShapeTuple shape;
  void* ptr;
  // (Per-stage timing now flows through rcar_record_run_time → the
  // wrapper's ModelDispatchState. OutputInfo no longer carries timing.)
};

struct thread_params {
  RcarModule* module;
  quantization_parameters qp;
  std::string key;
};

#endif /* __STREAM_HELPERS_H */
