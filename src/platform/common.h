#ifndef COMMON_H_
#define COMMON_H_

#include <mutex>

#include "collections.h"
#include "config.h"
#include "json.hpp"
#include "prepostproc.h"
#include "rcar-xos/impfw/r_impfw.h"
#include "rcar-xos/osal/r_osal.h"
#include "rcar_module.h"
#include "stream_helpers.h"

#define OSAL_MEMORY_SIZE (400 * 1024 * 1024)

#define OSAL_CALL(x)                               \
  {                                                \
    e_osal_return ret = x;                         \
    if (ret != OSAL_RETURN_OK) {                   \
      printf("ret %d : line %d\n", ret, __LINE__); \
      exit(1);                                     \
    }                                              \
  }

#define OSAL_API_CALL(x)                           \
  {                                                \
    e_impfw_api_retcode_t ret = x;                 \
    if (ret != IMPFW_EC_OK) {                      \
      printf("ret %d : line %d\n", ret, __LINE__); \
      exit(1);                                     \
    }                                              \
  }

#if (defined(DRV_ARCH_RCAR_V4H) || defined(DRV_ARCH_RCAR_V4H2))
inline constexpr uint32_t DSP_MAX_CORE_NUM = 4;
#else
inline constexpr uint32_t DSP_MAX_CORE_NUM = 2;
#endif
inline constexpr uint32_t RDL_MAX_CORE_NUM = 5;
inline constexpr uint32_t MAX_CORE_NUM = RDL_MAX_CORE_NUM + DSP_MAX_CORE_NUM;

class ExternalInit {
 public:
  void Reset();
  osal_memory_manager_handle_t getRegionHandle0();

  ExternalInit();
  ~ExternalInit();

 private:
  // clang-format off
  st_impfw_core_info_t core_info[MAX_CORE_NUM] = {
      {IMPFW_CORE_TYPE_DMAC_SLIM, 0},
      {IMPFW_CORE_TYPE_DMAC_SLIM, 1},
      {IMPFW_CORE_TYPE_DMAC_SLIM, 2},
      {IMPFW_CORE_TYPE_DMAC_SLIM, 3},
      {IMPFW_CORE_TYPE_CNN, 0},
      {IMPFW_CORE_TYPE_DSP, 0},
      {IMPFW_CORE_TYPE_DSP, 1},
#if (defined(DRV_ARCH_RCAR_V4H) || defined(DRV_ARCH_RCAR_V4H2))
      {IMPFW_CORE_TYPE_DSP, 2},
      {IMPFW_CORE_TYPE_DSP, 3},
#endif
  };

  uint64_t main_workmem[IMPFW_WORKAREA_MAIN_SIZE / sizeof(uint64_t)]{};
  uint64_t attr_workmem[IMPFW_WORKAREA_ATTR_SIZE * 2 * IMPFW_COREMAP_MAXID / sizeof(uint64_t)]{};
  uint64_t enque_workmem[IMPFW_WORKAREA_QUE_SIZE * 2 * IMPFW_COREMAP_MAXID / sizeof(uint64_t)]{};
  uint64_t dsp_main_workmem[IMPFW_DSP_WORKAREA_MAIN_SIZE / sizeof(uint64_t)]{};
  uint64_t dsp_attr_workmem[IMPFW_DSP_WORKAREA_ATTR_SIZE * 2 * IMPFW_COREMAP_MAXID / sizeof(uint64_t)]{};
  // clang-format on

  osal_memory_manager_handle_t region_handle[1 + DSP_MAX_CORE_NUM]{};
  osal_memory_buffer_handle_t buffer_handle[1 + DSP_MAX_CORE_NUM]{};
  impfw_ctrl_handle_t impfw_handle{};
};

#if PRINT_INFERENCE == 1
struct osal_mtx {
  osal_mtx(osal_mutex_id_t id);
  ~osal_mtx();

  // rcar_model addition: lock() now self-initializes on first call (via
  // call_once) instead of relying on the caller to drive initialize() at
  // the right point in OSAL bring-up. initialize() stays public for tests.
  void initialize();

  void lock();
  void unlock();

 private:
  bool _initialized = false;
  osal_mutex_id_t _id;
  osal_mutex_handle_t _handle;
  std::once_flag _init_flag;
};
inline osal_mtx postpro_mtx{0x7FFD6724DE83};
nanoseconds print_inference(char const* model_name, std::vector<OutputInfo>& outs);
#endif

std::unordered_map<std::string, std::vector<OutputInfo>>& output_infos();

// rcar_model addition: drop the static output_infos() map so a second
// start_graph() doesn't walk dangling RcarModule pointers from the prior
// graph. Called from ~modules().
void clear_output_infos();

void setup_outputs(config const& conf, modules& modules);

void connect_models(config const& conf, modules& modules, streamed_inputs& stream_data);

void dump_outputs();

#endif /* COMMON_H_ */
