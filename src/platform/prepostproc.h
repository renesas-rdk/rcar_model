#ifndef PREPOSTPROC_H
#define PREPOSTPROC_H

#include <tvm/runtime/module.h>

#include "stream_helpers.h"

/* preprocess operations are NOT thread-safe! they may be executed concurrently */
// model_name = JSON "models" key (never a port name).
// path_to_input_file = used by the non-streaming (file-input) vendor path;
// always empty in this workspace, kept for upstream signature parity.
// user_data = opaque pointer set via execution::set_user_data; threaded
// through so the hook can route to wrapper state without a process-global.
void preprocess_input(const char* model_name, const int input_idx, void* input,
                      tvm::runtime::ShapeTuple shape, IndependentType dtype,
                      const char* path_to_input_file, const quantization_parameters& qp,
                      void* user_data);

/* postprocess operations ARE thread-safe. a mutex prevents concurrent execution */
// model_name = JSON "models" key (never a port name).
void postprocess_output(const char* model_name, std::vector<OutputInfo>& output_info,
                        void* user_data);

// rcar_model addition: fires after every mod->run() (both streaming and
// pure model-to-model branches) so the wrapper can record per-stage
// inference time for internal stages too — needed so cascade lanes can
// sum up upstream stages' run-time in the terminal postprocess hook.
// model_name = JSON "models" key (never a port name).
void rcar_record_run_time(const char* model_name, float ms, void* user_data);

#endif /* PREPOSTPROC_H */
