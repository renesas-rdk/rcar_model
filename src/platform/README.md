# Vendored legacy V4H sources

These files come from the legacy R-Car inference app (`app/` in the
reference tree), and the OSAL pipeline drives them directly. This doc lists
every change against that upstream, so the next refresh only has to
re-apply them.

## Files

| File                  | Role                                                                    | Delta vs upstream            |
|-----------------------|-------------------------------------------------------------------------|------------------------------|
| `rcar_module.{h,cc}`  | TVM/ONNX module wrapper, used directly by the OSAL pipeline              | `.cc` re-indent only         |
| `onnx_block.{h,cc}`   | ONNX session wrapper, held inside `RcarModule`                           | none (byte-identical)        |
| `collections.{h,cc}`  | Multi-model graph wiring (`streamed_inputs`, `modules`)                  | restart cleanup + signature  |
| `execution.{h,cc}`    | OSAL `steps`/`threads`/`workers` dispatcher, driven by `start_graph()`   | stop hook, user_data, timing |
| `common.{h,cc}`       | `ExternalInit`, `connect_models`, `setup_outputs`                       | json, asserts, lazy init     |
| `config.h`            | `exec_config.json` parser                                               | json include path            |
| `independent_type.h`  | TVM to ONNX dtype bridge (header only)                                   | none (byte-identical)        |
| `stream_helpers.h`    | `InputData`, `OutputInfo`, quantization params (header only)             | comment only                 |
| `prepostproc.h`       | Free-function declarations, defined in `src/prepostproc.cpp`             | display decouple + user_data |
| `json.hpp`            | nlohmann/json, vendored alongside the sources (no upstream counterpart)  | n/a (workspace-local copy)   |

`onnx_block.{h,cc}`, `independent_type.h`, and `rcar_module.h` are
byte-identical to upstream. `rcar_module.cc` differs only by indentation
(see below). Every other file carries the changes documented here.

## Local edits

### `common.h`, `config.h`: json include path

Upstream includes nlohmann/json from the legacy
`external/3rdparty/drm/include/` folder. This package doesn't ship that
tree, so the include points at the copy in this folder instead:

```diff
-#include "external/3rdparty/drm/include/json.hpp"
+#include "json.hpp"
```

### `prepostproc.h`: drop `display_drm`, add `user_data` and a run-time hook

The package has no DRM/KMS display backend, so the edit removes the
`display_drm.h` include and the `m_drm` extern guarded by `DISPLAY_OUTPUT`:

```diff
-#include "display_drm.h"
 ...
-#ifdef DISPLAY_OUTPUT
-extern display_drm* m_drm;
-#endif
```

`preprocess_input` and `postprocess_output` each gain a trailing
`void* user_data` parameter (the `execution.{h,cc}` section explains what it
carries). The header also declares a new `rcar_record_run_time` hook:

```diff
-void preprocess_input(..., const quantization_parameters& qp);
+void preprocess_input(..., const quantization_parameters& qp, void* user_data);

-void postprocess_output(const char* model_name, std::vector<OutputInfo>& output_info);
+void postprocess_output(const char* model_name, std::vector<OutputInfo>& output_info,
+                        void* user_data);
+
+void rcar_record_run_time(const char* model_name, float ms, void* user_data);
```

`src/prepostproc.cpp` holds the strong definitions of all three, because
they need the adapter's `ModelDispatchState`. `rcar_record_run_time` fires
after every `mod->run()`, in both the streaming branch and the pure
model-to-model branch. The terminal postprocess hook uses those times to
sum the run time of upstream stages in a cascade lane. In all three
signatures, `model_name` is the JSON `"models"` key, never a port name.

### `common.cc`: assert safety in release builds

Upstream calls the OSAL mutex functions inside `assert(...)`, so
`NDEBUG` builds drop the call along with the check. The edit moves each
call out of the assert, so the OSAL call always runs and `NDEBUG` strips
only the return-code check. `osal_mtx::unlock()` gets the same change:

```diff
-assert(R_OSAL_ThsyncMutexCreate(_id, &_handle) == OSAL_RETURN_OK);
+e_osal_return_t res = R_OSAL_ThsyncMutexCreate(_id, &_handle);
+assert(res == OSAL_RETURN_OK);
+(void)res;
```

### `execution.{h,cc}`: stop hook, user_data, internal-stage timing

`graph_runner.cpp` runs `execution::execute()` as a long-running streaming
dispatcher with `number_of_loops = UINT32_MAX`. The vendored files get
three additions, each marked `rcar_model addition:`.

- **Stop hook.** `set_stop_callback`, `clear_stop_callback`, and
  `should_stop`. The runner installs a callback before dispatch and clears
  it after. `worker_execute` checks it, and so do the top-level `threads:`
  and `steps:` dispatch loops in `execute()`. Without the break in the
  outer loops, `~GraphHandle` would keep spawning OSAL threads until the
  loop counter ran out, which in practice is never.
- **`user_data` pointer.** `set_user_data` / `get_user_data` store an
  opaque `void*` in `g_user_data`, a global local to the translation unit.
  `execute()` passes it to `preprocess_input`, `postprocess_output`, and
  `rcar_record_run_time`, so the hooks reach wrapper state without a
  separate global. The runner sets it once at graph setup. Null is allowed.
- **Per-stage timing.** Both the streaming branch and the pure
  model-to-model branch now time `mod->run()` and pass the result to
  `rcar_record_run_time`, so internal (non-terminal) stages get timed too.

This file also has one edit for restart safety. The worker thread-ID
counter (`cur_id`) moves into a `thread_id_counter()` accessor, and
`execute()` resets it to `0` on entry. A second graph started in the same
process then begins the OSAL thread cycle at 0 instead of where the
previous graph stopped.

### `common.{h,cc}`, `collections.{h,cc}`: graph restart safety

A second `start_graph()` call in the same process must not trip over
state the previous graph left behind. Three related additions handle this.

- **Lazy mutex init.** `osal_mtx::lock()` now initializes the mutex on its
  first call via `std::call_once(_init_flag, ...)`. Before, the caller had
  to call `initialize()` at the right point in OSAL bring-up. This adds
  `#include <mutex>` and a `std::once_flag _init_flag` member in
  `common.h`. `initialize()` stays public for tests.
- **`output_infos` cleanup.** `common.h` declares `clear_output_infos()`
  and `common.cc` defines it as `output_infos().clear()`. The new
  `modules` destructor (declared in `collections.h`, defined in
  `collections.cc`) calls it. Without it, a second `start_graph()` would
  walk stale `OutputInfo` entries that still point at freed `RcarModule`s.
- **Static output metadata.** `setup_outputs` in `common.cc` now fills in
  `oi.shape` and `oi.type` up front, since they don't change for the
  module's lifetime. The per-iteration `ptr` stays null there.

`collections.cc` also adds `#include "common.h"` and passes `nullptr` as
the new `user_data` argument in its file-path `preprocess_input` call.
`LIVE_CAMERA` builds never reach that file-input path, but it stays for
refresh parity. A comment in `collections.h` marks the matching member as
unused at runtime.

### `stream_helpers.h`: comment only

The edit adds a note that per-stage timing now goes through
`rcar_record_run_time` instead of `OutputInfo`. The code is unchanged.

### `rcar_module.cc`: whole-file re-indent

Every line is indented two spaces more than upstream, including member
function bodies, `#include`s, and `#if`/`#endif` lines. Logic, signatures,
and ordering are unchanged (`diff -w` is empty). This change was an
accident. On the next upstream refresh, copy in the new file as-is
instead of re-applying the indent.

## Integration

`start_graph()` in `src/graph_runner.cpp` calls the vendored
`execution::execute()`, and the OSAL `steps`/`threads`/`workers` pipeline
runs the inference loop. The streaming code adds the following on top.

- The runner installs `execution::set_stop_callback(...)` and
  `execution::set_user_data(...)` before dispatch and clears them after.
  It shuts down by setting the handle's internal stop flag and calling
  `FrameSource::stop()` on every registered source.
- The OSAL workers call `preprocess_input` / `postprocess_output` (strong
  definitions in `src/prepostproc.cpp`). These use the `user_data` pointer
  to reach the active `GraphContext`, which holds the per-graph
  `make_model`, the FrameSources, and the per-model result callbacks.
  `rcar_record_run_time` reports each stage's `mod->run()` time back to
  the adapter.

The package defines `LIVE_CAMERA`, so the upstream input validator
(`config::input` constructor) and `connect_input_to_tvm_model` skip the
file and folder paths. At runtime, frames arrive through FrameSource, not
from image directories named in the JSON.
