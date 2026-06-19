# `rcar_model`

Base library for AI inference on the Renesas R-Car V4H platform. It wraps
the vendor TVM/DSP runtime behind three small concepts so a ROS 2 node
can run one or more models from a JSON file without touching the
runtime.

## Mental model

A **graph** is a JSON file (`exec_config.json`) that names some inputs,
some models, and how they connect. You give `rcar_model` three callbacks
and it does the rest: load `.so`s, spin a worker thread, pull frames,
run inference, dispatch results.

You only deal with three things:

| Concept | What it is | Who provides it |
|---|---|---|
| `BaseModel` | Subclass with `preprocess` / `postprocess`. One per model in the JSON. | You |
| `FrameSource` | Where frames come from. Use `QueueFrameSource` and `push()` for a camera; use the `Tagged…` variants for cascade stages. | You |
| `start_graph(json, session)` | Reads the JSON, wires your callbacks, returns a `GraphHandle`. Destructor stops cleanly. | Library |

The library routes work **by name** - the strings in the JSON (`models.<name>`,
`inputs.<port>`) are what your callbacks see. Renaming or rewiring in the
JSON needs zero code changes.

## Layout

```
include/rcar_model/
├── base_model.hpp        public BaseModel abstraction (subclass this)
├── frame_source.hpp      FrameSource + Queue / Tagged / MultiInput variants
├── graph_runner.hpp      start_graph(...) + GraphHandle + GraphSession
├── tvm_model.hpp         TvmModel direct synchronous .so loader (no graph JSON)
├── model_input.hpp       ModelInput  (image+roi | tensor | text)
├── model_result.hpp      ModelResult, KeyPoint, KeyPointResult
├── model_shape_info.hpp  ModelShapeInfo (shape, dtype, quant, role)
├── utils.hpp             NMS, quant <-> float helpers
└── logging.hpp           MODEL_INFO/DEBUG/WARN/ERROR macros
src/
├── *.cpp                 owned implementation
├── prepostproc.cpp       strong preprocess_input/postprocess_output hooks
│                         routing into the active GraphContext
└── platform/             byte-identical copies of the legacy V4H sources
                          - see platform/README.md
```

## Build (cross-colcon-build)

```bash
# Inside the dev container.
sysroot-rosdep-install
cross-colcon-build --packages-select rcar_model
```

## Usage from a ROS 2 node

1. Subclass `BaseModel` for each model your JSON declares.
2. Create a `FrameSource` and feed it from your image callback.
3. Fill a `GraphSession` with three callbacks and call `start_graph()`.

```cpp
auto src = std::make_shared<rcar_model::QueueFrameSource>();

rcar_model::GraphSession session;
// Per `models.<name>` in the JSON: return the BaseModel subclass for it.
session.make_model = [](const std::string & model_name) {
  return std::make_unique<MyDerivedModel>();
};
// Per `inputs.<port>` in the JSON: return the FrameSource feeding it.
session.make_input = [src](const std::string & input_name) { return src; };
// Per result produced. `model_name` matches the JSON key.
session.on_result  = [](const std::string & model_name, auto r) { /* publish */ };

auto graph = rcar_model::start_graph("/path/to/exec_config.json",
                                     std::move(session));

// In the image callback - push frames; the runner pulls them.
src->push(rcar_model::ModelInput{frame, cv::Rect(0, 0, frame.cols, frame.rows)});

// graph's destructor stops the runner (sets the stop flag, calls stop() on
// every registered FrameSource to wake any blocked next(), then joins the
// thread) and releases the process singleton. Explicit graph->stop() /
// graph->join() are also available.
```

Relative paths inside the JSON (`inputs.<k>.file`, `models.<k>.file`)
resolve against the JSON's own directory - no CWD setup required.

## Direct module loading (`TvmModel`)

For a fixed model cascade driven from your own control loop (e.g. an ACT
policy) the streaming `graph_runner` is a poor fit. `TvmModel`
(`tvm_model.hpp`) is a minimal synchronous loader for a single
self-contained TVM `.so` (graph + params packed in `__tvm_dev_mblob`):

```cpp
rcar_model::TvmModel model("/path/to/policy.so");
model.set_input_float(0, state.data(), state.size());
model.run();
std::vector<float> action(model.output_numel(0));
model.get_output_float(0, action.data(), action.size());
```

All I/O is float32 - the compiled `.so` keep their input `QuantizeLinear`
/ output `DequantizeLinear` in-graph. The whole TVM dependency is hidden
behind a PIMPL, so consumers `find_package(rcar_model)` and link
`librcar_model.so` without pulling in TVM headers.

## `exec_config.json` schema

The vendored validator (`src/platform/config.h`) requires every block
below. Don't strip "unused" keys - they come from the TVM compile
pipeline and the validator still demands them.

```jsonc
{
  "app-opts":     { "frame_per_loop": 1, "number_of_loops": 1, "warmup": true },
  "compile-opts": { "threads": 1, "stream_input": true,
                    "print_inference": true, "display_output": false },
  "inputs":  { "<port>": { "quantize":   { "scale": <float>, "zero": <int> } } },
  "outputs": { "<port>": [ { "dequantize": { "scale": <float>, "zero": <int> } } ] },
  "models":  { "<name>": { "file": "<path.so|.onnx>", "runtime": "tvm" | "onnx" } },
  "connections": [ "<src>[<port>] -> <dst>[<port>]" ],
  "workers":     [ "<model>" | { "steps": [...] } | { "threads": [...] } ]
}
```

Rules: model/input paths resolve relative to the JSON's directory;
`outputs.<port>` array length must match its fan-in; `workers` / `steps`
/ `threads` are mutually exclusive at the top level; `outputs.<port>[i]`
may be `{}` for no-dequant.

### Field usage at runtime

`rcar_model` reads only a subset; the rest is validated for the offline
TVM-compile / reference-app pipeline. Keep the latter verbatim.

| Field | Read at runtime? |
|---|---|
| `inputs.<port>` key, `inputs.<port>.quantize` | yes - `make_input()` + `collections.cc:84` |
| `outputs.<port>` key & length, `outputs.<port>[i].dequantize` | yes - validator + `common.cc:158` |
| `models.<name>` key, `.file`, `.runtime` | yes - `make_model()`, `on_result`, loader |
| `connections` (without `[sample]`) | yes - `build_context()` / `connect_models()` |
| `workers` / `steps` / `threads` | yes - `execution::exec_ctx()` |
| `app-opts.{frame_per_loop,warmup}` | no - parsed, never read |
| `app-opts.number_of_loops` | no - forced to `UINT32_MAX` (`graph_runner.cpp:167`) |
| `compile-opts.stream_input` | no - forced to `true` (`graph_runner.cpp:172`) |
| `compile-opts.{threads,print_inference,display_output}` | no - not even parsed |
| `inputs.<port>.file` / `.folder` | no - skipped under `LIVE_CAMERA` |
| `connections[i]` `[sample]` index | no - parser accepts it, unused |

To port a new model: copy an existing `exec_config.json`, keep the
"no" rows verbatim, edit the rest to match your topology. Quant/dequant
scales come from the TVM `reaction.yaml` at compile time.

### Picking a `FrameSource`

| Source | Use when |
|---|---|
| `QueueFrameSource` | Single camera -> single-input model. |
| `TaggedFrameSource<Tag>` | Cascade stage: input carries per-frame metadata (header, source bbox, …) that the result callback must pair with the output. |
| `MultiInputFrameSource` | Single producer, model with `num_inputs() > 1` (e.g. stereo L+R). |
| `MultiInputTaggedFrameSource<Tag>` | Both of the above: cascade stage feeding a multi-input model (e.g. VLA). |

All variants have a bounded queue with drop-oldest policy; set
`set_max_depth(1)` for realtime "latest only".

## Classes & structs at a glance

**Graph entrypoint** (`graph_runner.hpp`)

| Symbol | Purpose |
|---|---|
| `start_graph(json, session)` | Free function. Parses the JSON, registers factories, launches the runner thread, returns a `GraphHandle`. |
| `GraphSession` | Plain struct bundling the three user callbacks: `make_model`, `make_input`, `on_result`. Passed by value into `start_graph`. |
| `GraphHandle` | RAII handle owning the runner thread + registered sources. Destructor stops cleanly; `stop()` / `join()` expose the steps. |
| `GraphIO` | Internal-facing wiring map (`name -> FrameSource`, `name -> result callback`). You rarely touch it directly. |

**Models** (`base_model.hpp`)

| Symbol | Purpose |
|---|---|
| `BaseModel` | Abstract base every model subclasses. Implement `preprocess(ModelInput) -> cv::Mat` and `postprocess(tensors) -> ModelResult`; override `num_inputs()` / `preprocess_multi()` for multi-input models. Holds letterbox state used by `map_coordinates_to_original` / `map_size_to_original` for coordinate remapping back to the source image. |

**Frame sources** (`frame_source.hpp`) - see picker table above.

| Symbol | Purpose |
|---|---|
| `FrameSource` | Abstract producer. `next()` blocks until a frame arrives or `stop()` is signalled (empty `ModelInput` = shutdown). |
| `QueueFrameSource` / `TaggedFrameSource<Tag>` / `MultiInputFrameSource` / `MultiInputTaggedFrameSource<Tag>` | Concrete variants over `{single,multi}-input × {untagged,tagged}`. All wrap a bounded drop-oldest queue. |

**Data types** (`model_input.hpp`, `model_result.hpp`, `model_shape_info.hpp`)

| Symbol | Purpose |
|---|---|
| `ModelInput` | One input slot. Vision: `image` + `roi`. Multi-modal: `tensor` or `text`. The model's `InputRole` says which field is live. |
| `ModelResult` | Base output type. Carries timing fields (see "Timing semantics" below) + `score`. Subclass it for per-model payloads. |
| `KeyPoint` / `KeyPointResult` | Stock keypoint output (x, y, confidence, class_id) - used by pose / hand / face models. |
| `ModelShapeInfo` | Installed by the runtime from the TVM module: input/output shapes, dtypes, NCHW/NHWC, quant params, `InputRole`. Read it in `on_loaded()`. |
| `InputRole` | Enum: `IMAGE` (triggers NCHW heuristic) / `TEXT` / `STATE` / `EMBEDDING` / `GENERIC`. |

**Helpers** (`utils.hpp`, `logging.hpp`)

| Symbol | Purpose |
|---|---|
| `Utils::non_maximum_suppression_batched` | Batched NMS by class for axis-aligned or rotated boxes. |
| `Utils::write_from_float` / `read_as_float` | Float <-> integer tensor conversion using `ModelShapeInfo::Quant` (handles `remove_input_quantize` / `remove_output_quantize`). |
| `MODEL_INFO/DEBUG/WARN/ERROR` | spdlog-backed logging macros scoped to this library. |

## Timing semantics

`ModelResult` carries three timing floats per inference. They measure
different windows on purpose:

| Field | What it measures | Set by |
|---|---|---|
| `preprocess_ms` | **Work-only** wall-clock of `adapter_preprocess` + `write_input_tensor` for the terminal stage. Excludes the `FrameSource::next()` blocking wait. `0` for pure model-to-model stages (no preprocess hook fires). Use it for CPU profiling of your preprocess code. | Wrapper (`prepostproc.cpp` inside `preprocess_input`) |
| `inference_ms` | **Cascade-cumulative** wall-clock: this stage's `mod->run()` plus every transitive upstream stage's `mod->run()`. For a YOLOv5 → NMS lane, this is `dsp_run + nms_run`. For a single-stage lane it equals self. | Vendor stamps each stage via `rcar_record_run_time` after `mod->run()`; wrapper sums via `upstream_by_model` in `postprocess_output`. |
| `postprocess_ms` | Wrapper wall-clock around `adapter_postprocess` (terminal stage only). | Wrapper (`prepostproc.cpp` inside `postprocess_output`) |

The cascade-sum applies to internal model-to-model edges declared in
`connections`. Stages that user code chains via separate `FrameSource`
pushes (e.g. YOLOX detection callback pushing crops into a MediaPipe
`FrameSource`) are independent graphs from the runtime's view, so each
reports its own `inference_ms` separately.

If you want end-to-end latency including the wait for the next input,
subtract publish timestamps in your `on_result` callback instead — none
of the three fields cover that gap.

## Limitations

- **One graph at a time per process.** The vendored V4H runner shares
  process-global state (`g_user_data` / `g_stop_cb` in `execution.cc`,
  the `output_infos()` map, `postpro_mtx`) so two `GraphHandle`s **cannot
  run concurrently**. Express multiple lanes (cascades, multi-camera,
  etc.) inside a single `exec_config.json` and let `make_model` /
  `make_input` route them by name.
- **Sequential restart is OK.** `~GraphHandle` releases all the per-graph
  vendor state (`~modules()` clears `output_infos()`, `postpro_mtx`
  self-inits on first use, `cur_id` resets at each `execute()` entry),
  so calling `start_graph(...)` again after the prior handle is
  destroyed works.
- **Multi-DSP, single-process: yes; cross-process: no.** Multiple TVM
  `.so`s in one process coexist *if and only if* each targets a different
  physical DSP core (V4H has DSP0..DSP3). DSP-core affinity is baked into
  the `.so` at TVM compile time - the file's contents pick the core, the
  `models.<name>` label does not.
- **`BaseModel` instances are not thread-safe.** Letterbox state cached by
  `software_preprocess` is read by `map_coordinates_to_original` /
  `map_size_to_original`; one instance must be driven from a single worker.
  The runner already enforces this - only matters if you call the model
  manually outside `start_graph`.
