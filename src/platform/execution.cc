#include "execution.h"

#include <variant>

#include "collections.h"
#include "common.h"
#include "prepostproc.h"

namespace execution {

namespace {
// rcar_model addition: stop hook lets a long-running execute() bail
// when the embedding runner (graph_runner.cpp) is asked to shut down.
std::function<bool()> g_stop_cb;

// rcar_model addition: opaque user pointer threaded into the prepostproc
// hooks. Lifetime managed by the caller (graph_runner.cpp).
void* g_user_data = nullptr;
}  // namespace

void set_stop_callback(std::function<bool()> cb) { g_stop_cb = std::move(cb); }
void clear_stop_callback() { g_stop_cb = nullptr; }
bool should_stop() { return g_stop_cb && g_stop_cb(); }

void set_user_data(void* ud) { g_user_data = ud; }
void* get_user_data() { return g_user_data; }

void operation::execute() {
  if (!streamed_input_data) {
    // Pure model-to-model stage: input wired by TVM via set_input(),
    // no preprocess hook needed.
    nanosecond_time tstart = std::chrono::high_resolution_clock::now();
    mod->run();
    nanosecond_time tend = std::chrono::high_resolution_clock::now();
    const float this_inference_ms =
        std::chrono::duration<float, std::milli>(tend - tstart).count();
    // rcar_model addition: record run-time for internal stages so the
    // wrapper can sum upstream stages' time in cascade terminals.
    rcar_record_run_time(
        mod->get_model_name().c_str(), this_inference_ms, g_user_data);

#if PRINT_INFERENCE == 1
    for (auto& v : output_names) {
      print_inference(mod->get_model_name().c_str(), output_infos().at(v));
    }
#endif

  } else {
    nanosecond_time tstart, tend;

    const char* input;
#ifdef LIVE_CAMERA
    input = "";
#else
    input = streamed_input_data->files[streamed_input_data->cur_file_idx++ % streamed_input_data->files.size()].c_str();
#endif
    tstart = std::chrono::high_resolution_clock::now();
    preprocess_input(
        mod->get_model_name().c_str(), streamed_input_data->input.dest_port,
        streamed_input_data->input.data, streamed_input_data->input.vshape,
        streamed_input_data->input.vdtype, input, streamed_input_data->input.input_qp,
        g_user_data);
    tend = std::chrono::high_resolution_clock::now();
    streamed_input_data->preproc_ns += tend - tstart;

    tstart = std::chrono::high_resolution_clock::now();
    mod->run();
    tend = std::chrono::high_resolution_clock::now();
    streamed_input_data->inference_ns += tend - tstart;
    const float this_inference_ms =
        std::chrono::duration<float, std::milli>(tend - tstart).count();
    // rcar_model addition: record run-time. Wrapper sums lane-mates in the
    // terminal postprocess hook for cascade timing.
    rcar_record_run_time(
        mod->get_model_name().c_str(), this_inference_ms, g_user_data);

#if PRINT_INFERENCE == 1
    for (auto& v : output_names) {
      streamed_input_data->postproc_ns +=
          print_inference(mod->get_model_name().c_str(), output_infos().at(v));
    }
#endif
  }
}

static int64_t thread_execute(void* child_ptr) {
  if (should_stop()) return 0;
  child_node& child = *static_cast<child_node*>(child_ptr);
  std::visit([](auto& v) { v.execute(); }, child);
  return 0;
}

static int64_t worker_execute(void* child_ptr) {
  workers_ctx::child_params::thread_data& child =
      *static_cast<workers_ctx::child_params::thread_data*>(child_ptr);
  std::visit(
      [&child](auto& v) {
        for (unsigned i = 0; i < child.number_of_loops; ++i) {
          if (should_stop()) return;
          v.execute();
        }
      },
      child.node);
  return 0;
}

void threads_ctx::execute() {
  for (unsigned i = 0; i < children.size(); ++i) {
    R_OSAL_ThreadCreate(&children[i].config, children[i].thread_id, &children[i].handle);
  }
  for (unsigned i = 0; i < children.size(); ++i) {
    R_OSAL_ThreadJoin(children[i].handle, &children[i].retval);
  }
}

void steps_ctx::execute() {
  for (int i = 0; i < children.size(); ++i) {
    std::visit([](auto v) { v.execute(); }, children[i].child);
  }
}

void workers_ctx::execute() {
  for (int i = 0; i < children.size(); ++i) {
    R_OSAL_ThreadCreate(&children[i].config, children[i].thread_id, &children[i].handle);
  }
  for (int i = 0; i < children.size(); ++i) {
    R_OSAL_ThreadJoin(children[i].handle, &children[i].retval);
  }
}

// rcar_model addition: thread ID counter is reset at each execute() entry
// so sequential graph restarts in the same process don't start halfway
// through the cycle.
static unsigned& thread_id_counter() {
  static unsigned cur_id{};
  return cur_id;
}

static void assign_next_thread_info(osal_thread_id_t* thread_id,
                                    char (*task_name)[task_name_digits + 1],
                                    st_osal_thread_config_t* config) {
  /* increments with each new thread, cycling from 0 to max_concurrent_threads */
  unsigned& cur_id = thread_id_counter();
  unsigned next_id = cur_id, i;
  *thread_id = 0x5003 + next_id;
  cur_id = (cur_id + 1) % max_concurrent_threads;
  for (i = 0; i < task_name_digits; ++i) {
    if (next_id) {
      (*task_name)[task_name_digits - 1 - i] = (next_id % 10) + '0';
      next_id /= 10;
    } else {
      (*task_name)[task_name_digits - 1 - i] = '0';
    }
  }
  (*task_name)[i] = 0;
  config->task_name = *task_name;
}

struct threads_decl_visitor {
  config const* conf;
  modules* mods;
  streamed_inputs* stream_data;
  threads_ctx* res;
  std::size_t child;
  void operator()(std::shared_ptr<config::threads_decl> const& t) {
    res->children[child] = threads_ctx::child_params{
        .config =
            {
                .func = thread_execute,
                .userarg = &res->children[child].child,
                .priority = OSAL_THREAD_PRIORITY_TYPE10,
                .stack_size = 0x4000,
            },
        .handle = {},
        .retval = {},
        .child = exec_ctx(*conf, *mods, *stream_data, *t),
    };
    assign_next_thread_info(&res->children[child].thread_id, &res->children[child].task_name,
                            &res->children[child].config);
  }
  void operator()(std::shared_ptr<config::steps_decl> const& t) {
    res->children[child] = threads_ctx::child_params{
        .config =
            {
                .func = thread_execute,
                .userarg = &res->children[child].child,
                .priority = OSAL_THREAD_PRIORITY_TYPE10,
                .stack_size = 0x4000,
            },
        .handle = {},
        .retval = {},
        .child = exec_ctx(*conf, *mods, *stream_data, *t),
    };
    assign_next_thread_info(&res->children[child].thread_id, &res->children[child].task_name,
                            &res->children[child].config);
  }
  void operator()(std::string const& t) {
#if PRINT_INFERENCE == 1
    std::unordered_set<std::string> output_names{};
    for (auto& v : conf->connections) {
      if (v.src.name == t && conf->output_idxs.count(v.dst.name) > 0)
        output_names.insert(v.dst.name);
    }
#endif
    res->children[child] = threads_ctx::child_params{
        .config =
            {
                .func = thread_execute,
                .userarg = &res->children[child].child,
                .priority = OSAL_THREAD_PRIORITY_TYPE10,
                .stack_size = 0x4000,
            },
        .handle = {},
        .retval = {},
        .child =
            operation{
                .mod = &mods->at(t),
                .streamed_input_data = stream_data->contains(t)
                                           ? &stream_data->at(t)
                                           : static_cast<streamed_inputs::data*>(nullptr),
#if PRINT_INFERENCE == 1
                .output_names = output_names,
#endif
            },
    };
    assign_next_thread_info(&res->children[child].thread_id, &res->children[child].task_name,
                            &res->children[child].config);
  }
};

struct workers_decl_visitor {
  config const* conf;
  modules* mods;
  streamed_inputs* stream_data;
  workers_ctx* res;
  std::size_t child;
  void operator()(std::shared_ptr<config::threads_decl> const& t) {
    res->children[child] = workers_ctx::child_params{
        .config =
            {
                .func = worker_execute,
                .userarg = &res->children[child].child,
                .priority = OSAL_THREAD_PRIORITY_TYPE10,
                .stack_size = 0x4000,
            },
        .handle = {},
        .retval = {},
        .child =
            {
                conf->app_opts.number_of_loops,
                exec_ctx(*conf, *mods, *stream_data, *t),
            },
    };
    assign_next_thread_info(&res->children[child].thread_id, &res->children[child].task_name,
                            &res->children[child].config);
  }
  void operator()(std::shared_ptr<config::steps_decl> const& t) {
    res->children[child] = workers_ctx::child_params{
        .config =
            {
                .func = worker_execute,
                .userarg = &res->children[child].child,
                .priority = OSAL_THREAD_PRIORITY_TYPE10,
                .stack_size = 0x4000,
            },
        .handle = {},
        .retval = {},
        .child =
            {
                conf->app_opts.number_of_loops,
                exec_ctx(*conf, *mods, *stream_data, *t),
            },
    };
    assign_next_thread_info(&res->children[child].thread_id, &res->children[child].task_name,
                            &res->children[child].config);
  }
  void operator()(std::string const& t) {
#if PRINT_INFERENCE == 1
    std::unordered_set<std::string> output_names{};
    for (auto& v : conf->connections) {
      if (v.src.name == t && conf->output_idxs.count(v.dst.name) > 0)
        output_names.insert(v.dst.name);
    }
#endif
    res->children[child] = workers_ctx::child_params{
        .config =
            {
                .func = worker_execute,
                .userarg = &res->children[child].child,
                .priority = OSAL_THREAD_PRIORITY_TYPE10,
                .stack_size = 0x4000,
            },
        .handle = {},
        .retval = {},
        .child =
            {
                conf->app_opts.number_of_loops,
                operation{
                    .mod = &mods->at(t),
                    .streamed_input_data = stream_data->contains(t)
                                               ? &stream_data->at(t)
                                               : static_cast<streamed_inputs::data*>(nullptr),
#if PRINT_INFERENCE == 1
                    .output_names = output_names,
#endif
                },
            },
    };
    assign_next_thread_info(&res->children[child].thread_id, &res->children[child].task_name,
                            &res->children[child].config);
  }
};

struct steps_decl_visitor {
  config const* conf;
  modules* mods;
  streamed_inputs* stream_data;
  steps_ctx* res;
  std::size_t child;
  void operator()(std::shared_ptr<config::threads_decl> const& t) {
    res->children[child] = steps_ctx::child_params{
        .child = exec_ctx(*conf, *mods, *stream_data, *t),
    };
  }
  void operator()(std::shared_ptr<config::steps_decl> const& t) {
    res->children[child] = steps_ctx::child_params{
        .child = exec_ctx(*conf, *mods, *stream_data, *t),
    };
  }
  void operator()(std::string const& t) {
#if PRINT_INFERENCE == 1
    std::unordered_set<std::string> output_names{};
    for (auto& v : conf->connections) {
      if (v.src.name == t && conf->output_idxs.count(v.dst.name) > 0)
        output_names.insert(v.dst.name);
    }
#endif
    res->children[child] = steps_ctx::child_params{
        .child =
            operation{
                .mod = &mods->at(t),
                .streamed_input_data = stream_data->contains(t)
                                           ? &stream_data->at(t)
                                           : static_cast<streamed_inputs::data*>(nullptr),
#if PRINT_INFERENCE == 1
                .output_names = output_names,
#endif
            },
    };
  }
};

threads_ctx exec_ctx(config const& conf, modules& mods, streamed_inputs& stream_data,
                     config::threads_decl const& thd) {
  threads_ctx res{};
  res.children.resize(thd.size());
  for (std::size_t i = 0; i < thd.size(); ++i) {
    std::visit(threads_decl_visitor{&conf, &mods, &stream_data, &res, i}, thd[i]);
  }
  return res;
}

workers_ctx exec_ctx(config const& conf, modules& mods, streamed_inputs& stream_data,
                     config::workers_decl const& thd) {
  workers_ctx res{};
  res.children.resize(thd.size());
  for (std::size_t i = 0; i < thd.size(); ++i) {
    std::visit(workers_decl_visitor{&conf, &mods, &stream_data, &res, i}, thd[i]);
  }
  return res;
}

steps_ctx exec_ctx(config const& conf, modules& mods, streamed_inputs& stream_data,
                   config::steps_decl const& stp) {
  steps_ctx res{};
  res.children.resize(stp.size());
  for (std::size_t i = 0; i < stp.size(); ++i) {
    std::visit(steps_decl_visitor{&conf, &mods, &stream_data, &res, i}, stp[i]);
  }
  return res;
}

void execute(modules& mods, streamed_inputs& stream_data, config const& conf) {
  // rcar_model addition: reset thread-ID counter so a sequential restart
  // doesn't start the cycle in the middle of where the prior graph left off.
  thread_id_counter() = 0;

  if (conf.threads) {
    auto ctx = exec_ctx(conf, mods, stream_data, *conf.threads);
    for (unsigned i = 0; i < conf.app_opts.number_of_loops; ++i) {
      // rcar_model addition: top-level threads loop must honor the stop
      // hook too; graph_runner forces number_of_loops to UINT32_MAX, so
      // without this break, ~GraphHandle would spin spawning OSAL threads
      // until the loop counter is exhausted.
      if (should_stop()) break;
      ctx.execute();
    }
  } else if (conf.workers) {
    auto ctx = exec_ctx(conf, mods, stream_data, *conf.workers);
    ctx.execute();
  } else {  // conf.steps
    auto ctx = exec_ctx(conf, mods, stream_data, *conf.steps);
    for (unsigned i = 0; i < conf.app_opts.number_of_loops; ++i) {
      // rcar_model addition: same reasoning as the threads branch - steps_ctx
      // has no internal stop check, so the outer loop is the only place to
      // bail cooperatively on shutdown.
      if (should_stop()) break;
      ctx.execute();
    }
  }
}

}  // namespace execution
