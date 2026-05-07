#include "common.h"

#include "execution.h"
#include "prepostproc.h"

namespace tvm::runtime::contrib::rcar_v4x {
void InitializeIMPWrapper(impfw_ctrl_handle_t impfw_handle,
                          osal_memory_buffer_handle_t region_buffers[1 + DSP_MAX_CORE_NUM],
                          bool asynchronous);
}

static void CallbackFatal(e_impfw_fatalcode_t error, uint32_t code) {}

ExternalInit::ExternalInit() {
  std::cout << "Externally initializing IMPWrapper" << std::endl;
  static int initialized = false;
  R_OSAL_Initialize();
  osal_memory_region_idx_t i = 0;

  st_osal_mmngr_config_t cfg;
  OSAL_CALL(R_OSAL_MmngrGetOsalMaxConfigFromRegionIdx(i, &cfg));
  OSAL_CALL(R_OSAL_MmngrOpenFromRegionIdx(&cfg, i, &region_handle[i]));
  OSAL_CALL(R_OSAL_MmngrAlloc(region_handle[i], OSAL_MEMORY_SIZE, 64, &buffer_handle[i]));
  i++;
  for (; i < 1 + DSP_MAX_CORE_NUM; ++i) {
    st_osal_mmngr_config_t cfg;
    OSAL_CALL(R_OSAL_MmngrGetOsalMaxConfigFromRegionIdx(i, &cfg));
    OSAL_CALL(R_OSAL_MmngrOpenFromRegionIdx(&cfg, i, &region_handle[i]));
    OSAL_CALL(R_OSAL_MmngrAlloc(region_handle[i], 6 * 1024 * 1024, 64, &buffer_handle[i]));
  }
  initialized = true;

  st_impfw_initdata_t init_data{};
  init_data.work_area_info[IMPFW_WORKAREA_TYPE_MAIN].p_work_addr = main_workmem;
  init_data.work_area_info[IMPFW_WORKAREA_TYPE_MAIN].work_size = sizeof(main_workmem);
  init_data.work_area_info[IMPFW_WORKAREA_TYPE_ATTR].p_work_addr = attr_workmem;
  init_data.work_area_info[IMPFW_WORKAREA_TYPE_ATTR].work_size = sizeof(attr_workmem);
  init_data.work_area_info[IMPFW_WORKAREA_TYPE_QUE].p_work_addr = enque_workmem;
  init_data.work_area_info[IMPFW_WORKAREA_TYPE_QUE].work_size = sizeof(enque_workmem);
  init_data.instance_num = IMPFW_INSTANCE_0;
  init_data.use_core_num = sizeof(core_info) / sizeof(core_info[0]);
  init_data.core_info = core_info;
  init_data.callback_func_fatal = CallbackFatal;
  init_data.fw_resource.max_queue_num = 2 * IMPFW_COREMAP_MAXID;
  init_data.fw_resource.max_msg_num = 2 * IMPFW_COREMAP_MAXID;
  init_data.fw_resource.msg_id[0] = 0x5006;
  init_data.fw_resource.msg_id[1] = 0x500D;
  init_data.fw_resource.mutex_id[0] = 0x500A;
  init_data.fw_resource.mutex_id[1] = 0x5011;
  init_data.fw_resource.mutex_id[2] = 0x5018;
  init_data.fw_resource.task_id[0] = 0x5002;
  init_data.fw_resource.timeout = 10000;
  init_data.fw_resource.task_priority = OSAL_THREAD_PRIORITY_TYPE0;
  init_data.fw_resource.task_stacksize = 8192;
  init_data.drv_resource.mutex_id = 0x5002;
  init_data.drv_resource.mutex_timeout = 10000;
  init_data.drv_resource.int_priority = OSAL_INTERRUPT_PRIORITY_TYPE0;
  OSAL_API_CALL(R_IMPFW_Init(&init_data, &impfw_handle));

  st_impfw_init_dspdata_t init_dspdata{};
  init_dspdata.work_area_info[IMPFW_WORKAREA_TYPE_MAIN].p_work_addr = &dsp_main_workmem;
  init_dspdata.work_area_info[IMPFW_WORKAREA_TYPE_MAIN].work_size = sizeof(dsp_main_workmem);
  init_dspdata.work_area_info[IMPFW_WORKAREA_TYPE_ATTR].p_work_addr = &dsp_attr_workmem;
  init_dspdata.work_area_info[IMPFW_WORKAREA_TYPE_ATTR].work_size = sizeof(dsp_attr_workmem);
  OSAL_API_CALL(R_IMPFW_InitDsp(impfw_handle, &init_dspdata));

  // NOTE: Setting the last asynchronous argument to true reduces latency, but the runtime
  // will override that setting when not all operations in the graph get executed by IMPFW
  tvm::runtime::contrib::rcar_v4x::InitializeIMPWrapper(impfw_handle, buffer_handle, true);
}

osal_memory_manager_handle_t ExternalInit::getRegionHandle0() {
  return region_handle[0];
}

void ExternalInit::Reset() {
  tvm::runtime::contrib::rcar_v4x::InitializeIMPWrapper(impfw_handle, buffer_handle, true);
};

ExternalInit::~ExternalInit() {
  R_IMPFW_Quit(impfw_handle);
  for (osal_memory_region_idx_t i = 0; i < 1 + DSP_MAX_CORE_NUM; ++i) {
    R_OSAL_MmngrDealloc(region_handle[i], buffer_handle[i]);
    R_OSAL_MmngrClose(region_handle[i]);
  }
}

#if PRINT_INFERENCE == 1

osal_mtx::osal_mtx(osal_mutex_id_t id) : _id{id} {}

osal_mtx::~osal_mtx() {
  if (_initialized) R_OSAL_ThsyncMutexDestroy(_handle);
}

void osal_mtx::initialize() {
  // Must call unconditionally - assert() is stripped in release builds
  e_osal_return_t res = R_OSAL_ThsyncMutexCreate(_id, &_handle);
  assert(res == OSAL_RETURN_OK);
  (void)res;
  _initialized = true;
}

void osal_mtx::lock() {
  // rcar_model addition: lazy init so callers don't have to drive
  // initialize() at OSAL bring-up time.
  std::call_once(_init_flag, [this] { this->initialize(); });
  e_osal_return_t res;
  while ((res = R_OSAL_ThsyncMutexLockForTimePeriod(_handle, 1)) != OSAL_RETURN_OK) {
    assert(res == OSAL_RETURN_TIME || res == OSAL_RETURN_BUSY);
  }
}

void osal_mtx::unlock() {
  // Must call unconditionally - assert() is stripped in release builds
  e_osal_return_t res = R_OSAL_ThsyncMutexUnlock(_handle);
  assert(res == OSAL_RETURN_OK);
  (void)res;
}

nanoseconds print_inference(char const* model_name, std::vector<OutputInfo>& outs) {
  for (int i = 0; i < outs.size(); ++i) {
    OutputInfo& info = outs[i];
    const int output_idx_in_model = info.idx_in_model;
    info.shape = info.module->get_output_shape(output_idx_in_model);
    info.type = info.module->get_output_type(output_idx_in_model);
    info.ptr = info.module->get_output(output_idx_in_model);
  }
  nanosecond_time tstart, tend;
  tstart = std::chrono::high_resolution_clock::now();
  postpro_mtx.lock();
  postprocess_output(model_name, outs, execution::get_user_data());
  postpro_mtx.unlock();
  tend = std::chrono::high_resolution_clock::now();
  return tend - tstart;
}

#endif

std::unordered_map<std::string, std::vector<OutputInfo>>& output_infos() {
  static std::unordered_map<std::string, std::vector<OutputInfo>> output_infos{};
  return output_infos;
}

void clear_output_infos() { output_infos().clear(); }

void setup_outputs(config const& conf, modules& modules) {
  int global_output_idx = 0;
  auto& outs = output_infos();
  for (auto& output : conf.outputs) {
    std::vector<OutputInfo>& model_out = outs[output.name];
    for (auto& con : conf.connections) {
      if (con.dst.name != output.name) continue;

      auto out = output.elems[con.dst.port];

      int output_idx = con.src.port;

      quantization_parameters output_qp{.scale_factor = 1., .zero_point = 0};
      RcarModule& module = modules.at(con.src.name);

      if (out.dequantize) {
        output_qp = {
            .scale_factor = out.dequantize->scale,
            .zero_point = out.dequantize->zero,
        };
      }

      OutputInfo oi{
          .module = &module,
          .qp = output_qp,
          .idx_in_model = output_idx,
          .global_idx = global_output_idx,
      };
      // rcar_model addition: resolve static metadata now (shape/type stay
      // constant for the lifetime of the module). `ptr` is per-iteration
      // and stays null here.
      oi.shape = module.get_output_shape(output_idx);
      oi.type = module.get_output_type(output_idx);

      model_out.push_back(oi);
      global_output_idx++;
    }
  }
}

void connect_models(config const& conf, modules& mods, streamed_inputs& stream_data) {
  for (auto& to_model : conf.models) {
    for (auto& conn : conf.connections) {
      if (conn.dst.name != to_model.name) continue;
      mods.setup_connection(conf, stream_data, conn);
    }
  }
  std::cout << "Done connecting" << std::endl;
}

void dump_outputs() {
  std::unordered_map<std::string, std::vector<OutputInfo>>& oi = output_infos();
  for (auto& it_output_model : oi) {
    const std::string& output_name = it_output_model.first;
    int output_idx = 0;
    for (auto& output : it_output_model.second) {
      const int output_idx_in_model = output.idx_in_model;
      output.shape = output.module->get_output_shape(output_idx_in_model);
      output.type = output.module->get_output_type(output_idx_in_model);
      output.ptr = output.module->get_output(output_idx_in_model);

      int32_t type_bit_count = independentTypeBitCount(output.type);

      std::string output_filename = (output_name + "_" + std::to_string(output_idx) + ".bin");
      FILE* f_output = fopen(output_filename.c_str(), "w");
      size_t output_buffer_size =
          std::accumulate(output.shape.begin(), output.shape.end(), 1, std::multiplies<>{});
      std::cout << "Outputting buffer " << output_filename << " " << output.shape << " (bitcount: " << type_bit_count << ")" << std::endl;
      if (output.ptr) {
        fwrite(output.ptr, type_bit_count/8, output_buffer_size, f_output);
      } else {
        std::cout << "ptr is null" << std::endl;
      }
      output_idx++;
      fclose(f_output);
    }
  }
}
