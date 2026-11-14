#ifndef THREADS_H_
#define THREADS_H_

#include <rcar-xos/osal/r_osal.h>

#include <functional>
#include <unordered_set>
#include <variant>

#include "collections.h"
#include "config.h"
#include "rcar_module.h"
#include "stream_helpers.h"

namespace execution {

// stop hook so the streaming runner in graph_runner.cpp can shut down a
// long-running execute() on demand. Refresh of vendored execution.{h,cc}
// from upstream must re-apply this block.
void set_stop_callback(std::function<bool()> cb);  // returns true to stop
void clear_stop_callback();
bool should_stop();

// rcar_model addition: opaque pointer threaded through to preprocess_input,
// postprocess_output, and rcar_record_run_time so hooks can route to wrapper
// state without a process-global. Set once at graph setup. Null is allowed.
void set_user_data(void* ud);
void* get_user_data();

/* basis of ID distribution */
inline constexpr unsigned max_concurrent_threads = 256;
static_assert(max_concurrent_threads > 0);

/* based on max_concurrent_threads; length of task name string */
inline constexpr unsigned task_name_digits = [] {
  for (unsigned res{}, n = max_concurrent_threads;; n /= 10, ++res)
    if (!n) return res;
}();

struct threads_ctx;
struct steps_ctx;
struct operation;

using child_node = std::variant<threads_ctx, steps_ctx, operation>;

struct operation {
  RcarModule* mod;
  streamed_inputs::data* streamed_input_data;
#if PRINT_INFERENCE == 1
  std::unordered_set<std::string> output_names;
#endif
  void execute();
};

struct threads_ctx {
  struct child_params;
  std::vector<child_params> children;
  void execute();
};

struct workers_ctx {
  struct child_params;
  std::vector<child_params> children;
  void execute();
};

struct steps_ctx {
  struct child_params;
  std::vector<child_params> children;
  void execute();
};

struct threads_ctx::child_params {
  st_osal_thread_config_t config;
  osal_thread_handle_t handle;
  osal_thread_id_t thread_id;
  char task_name[task_name_digits + 1];
  int64_t retval;
  child_node child;
};

struct workers_ctx::child_params {
  unsigned number_of_loops;
  st_osal_thread_config_t config;
  osal_thread_handle_t handle;
  osal_thread_id_t thread_id;
  char task_name[task_name_digits + 1];
  int64_t retval;
  struct thread_data {
    unsigned number_of_loops;
    child_node node;
  } child;
};

struct steps_ctx::child_params {
  child_node child;
};

threads_ctx exec_ctx(config const& conf, modules& mods, streamed_inputs& stream_data,
                     config::threads_decl const&);
workers_ctx exec_ctx(config const& conf, modules& mods, streamed_inputs& stream_data,
                     config::workers_decl const&);
steps_ctx exec_ctx(config const& conf, modules& mods, streamed_inputs& stream_data,
                   config::steps_decl const&);

void execute(modules& mods, streamed_inputs& stream_data, config const& conf);

}  // namespace execution

#endif
