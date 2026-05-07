# Vendored legacy V4H sources

These files are lifted from the legacy R-Car inference app (`app/` in the
reference tree) and driven directly by the OSAL pipeline. This doc tracks
every delta against that upstream so the next refresh is a mechanical
re-apply.

## Files

| File                  | Role                                                                    | Delta vs upstream            |
|-----------------------|-------------------------------------------------------------------------|------------------------------|
| `rcar_module.{h,cc}`  | TVM/ONNX module wrapper - used directly by the OSAL pipeline             | `.cc` re-indent only         |
| `onnx_block.{h,cc}`   | ONNX session wrapper - held inside `RcarModule`                          | none (byte-identical)        |
| `collections.{h,cc}`  | Multi-model graph wiring (`streamed_inputs`, `modules`)                  | restart cleanup + signature  |
| `execution.{h,cc}`    | OSAL `steps`/`threads`/`workers` dispatcher - driven by `start_graph()`  | stop hook, user_data, timing |
| `common.{h,cc}`       | `ExternalInit`, `connect_models`, `setup_outputs`                       | json, asserts, lazy init     |
| `config.h`            | `exec_config.json` parser                                               | json include path            |
| `independent_type.h`  | TVM to ONNX dtype bridge (header only)                                   | none (byte-identical)        |
| `stream_helpers.h`    | `InputData`, `OutputInfo`, quantization params (header only)             | comment only                 |
| `prepostproc.h`       | Free-function declarations; satisfied by `src/prepostproc.cpp`           | display decouple + user_data |
| `json.hpp`            | nlohmann/json - vendored alongside the sources (no upstream counterpart) | n/a (workspace-local copy)   |

`onnx_block.{h,cc}`, `independent_type.h`, and `rcar_module.h` are
byte-identical to upstream. `rcar_module.cc` differs only by indentation
(see below). Everything else carries the deltas documented here.

## Local edits

### `common.h`, `config.h` - json include path

Upstream resolves nlohmann/json via the legacy `external/3rdparty/drm/include/`
folder. We don't ship that tree, so the include is rewritten to the local copy
that lives next to the sources in this folder:

```diff
-#include "external/3rdparty/drm/include/json.hpp"
+#include "json.hpp"
```

### `prepostproc.h` - drop `display_drm` coupling, add `user_data`, run-time hook

The package has no DRM/KMS display backend, so the `display_drm.h` include and
the `DISPLAY_OUTPUT`-guarded `m_drm` extern are removed:

```diff
-#include "display_drm.h"
 ...
-#ifdef DISPLAY_OUTPUT
-extern display_drm* m_drm;
-#endif
```

`preprocess_input` and `postprocess_output` each gain a trailing
`void* user_data` parameter (see the `execution.{h,cc}` section for what it
carries), and a new `rcar_record_run_time` hook is declared:

```diff
-void preprocess_input(..., const quantization_parameters& qp);
+void preprocess_input(..., const quantization_parameters& qp, void* user_data);

-void postprocess_output(const char* model_name, std::vector<OutputInfo>& output_info);
+void postprocess_output(const char* model_name, std::vector<OutputInfo>& output_info,
+                        void* user_data);
+
+void rcar_record_run_time(const char* model_name, float ms, void* user_data);
```

The strong definitions of all three live in `src/prepostproc.cpp`, where they
can reach the adapter's `ModelDispatchState`. `rcar_record_run_time` fires after
every `mod->run()` (both the streaming and the pure model-to-model branches) so
cascade lanes can sum upstream stages' run-time in the terminal postprocess hook.
Throughout these signatures, `model_name` is the JSON `"models"` key, never a
port name.

### `common.cc` - release-build assert safety

Upstream wraps OSAL mutex calls directly inside `assert(...)`, so the
side-effecting call vanishes in `NDEBUG` builds. The calls are pulled out so the
OSAL call always runs and only the return-code check is stripped (same pattern
for `osal_mtx::unlock()`):

```diff
-assert(R_OSAL_ThsyncMutexCreate(_id, &_handle) == OSAL_RETURN_OK);
+e_osal_return_t res = R_OSAL_ThsyncMutexCreate(_id, &_handle);
+assert(res == OSAL_RETURN_OK);
+(void)res;
```

### `execution.{h,cc}` - stop hook, user_data, internal-stage timing

`graph_runner.cpp` drives `execution::execute()` as a long-running streaming
dispatcher with `number_of_loops = UINT32_MAX`. Three things are spliced into
the vendored files (all marked `rcar_model addition:`):

- **Stop hook** - `set_stop_callback` / `clear_stop_callback` / `should_stop`.
  The runner installs a callback before dispatch and clears it after. The gate
  is checked inside `worker_execute` **and** in the top-level `threads:` /
  `steps:` dispatch loops in `execute()` - without the outer-loop break,
  `~GraphHandle` would spin spawning OSAL threads until the (effectively
  infinite) loop counter is exhausted.
- **`user_data` threading** - `set_user_data` / `get_user_data` hold an opaque
  `void*` (a translation-unit-local `g_user_data`) that is forwarded into
  `preprocess_input`, `postprocess_output`, and `rcar_record_run_time` so the
  hooks can route to wrapper state without a separate global. Set once at graph
  setup by the runner; null is OK.
- **Per-stage timing** - both the streaming branch and the pure model-to-model
  branch now time `mod->run()` and forward the result through
  `rcar_record_run_time`, so internal (non-terminal) stages are timed too.

One restart-safety edit also lives here: the worker thread-ID counter (`cur_id`)
is hoisted into a `thread_id_counter()` accessor and reset to `0` at each
`execute()` entry, so a sequential graph restart in the same process doesn't
resume the OSAL thread cycle from where the prior graph left off.

### `common.{h,cc}`, `collections.{h,cc}` - graph-restart safety

Sequential `start_graph()` calls in one process must not trip over state left by
the previous graph. Three coupled additions handle this:

- **Lazy mutex init** - `osal_mtx::lock()` now self-initializes on first call via
  `std::call_once(_init_flag, ...)` instead of relying on the caller to drive
  `initialize()` at the right point in OSAL bring-up. This adds `#include <mutex>`
  and a `std::once_flag _init_flag` member in `common.h`; `initialize()` stays
  public for tests.
- **`output_infos` cleanup** - `clear_output_infos()` is declared in `common.h`
  and defined in `common.cc` (`output_infos().clear()`). It's called from the new
  `modules` destructor (declared in `collections.h`, defined in `collections.cc`)
  so a second `start_graph()` doesn't walk dangling `RcarModule` pointers that
  stale `OutputInfo` entries still borrow.
- **Static output metadata** - `setup_outputs` in `common.cc` now resolves
  `oi.shape` / `oi.type` up front (they're constant for the module's lifetime);
  the per-iteration `ptr` stays null there.

`collections.cc` also adds `#include "common.h"` and passes the new `nullptr`
`user_data` argument to its file-path `preprocess_input` call (that file-input
path is dead under `LIVE_CAMERA` but kept for refresh parity). `collections.h`
carries a comment marking the corresponding member as runtime-dead.

### `stream_helpers.h` - comment only

A note that per-stage timing now flows through `rcar_record_run_time` rather than
being carried on `OutputInfo`. No code change.

### `rcar_module.cc` - whole-file re-indent

Every line is shifted by two spaces relative to upstream (member function bodies,
`#include`s, and `#if`/`#endif` lines included). There are **no** logic,
signature, or order changes (`diff -w` is empty). Treat this as an accidental
delta: on the next upstream refresh, drop in the new file as-is rather than
re-applying the indent.

## Integration

`start_graph()` in `src/graph_runner.cpp` dispatches to the vendored
`execution::execute()` - the OSAL `steps`/`threads`/`workers` pipeline drives the
inference loop. The streaming wiring on top:

- `execution::set_stop_callback(...)` and `execution::set_user_data(...)` are
  installed before dispatch and cleared after; the runner shuts down via the
  handle's internal stop flag + `FrameSource::stop()` on every registered source.
- `preprocess_input` / `postprocess_output` (strong defs in `src/prepostproc.cpp`)
  are called from inside the OSAL workers and route through the active
  `GraphContext` (per-graph `make_model`, FrameSources, per-model result
  callbacks) via the threaded `user_data` pointer. Each stage's `mod->run()` time
  is forwarded back to the adapter through `rcar_record_run_time`.

The package is built with `LIVE_CAMERA` defined so the upstream input validator
(`config::input` ctor) and `connect_input_to_tvm_model` skip the file/folder
paths - frames flow through FrameSource at runtime, not via JSON-declared image
directories.
