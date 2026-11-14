# `rcar_model`

Base library for AI inference on the Renesas R-Car V4H platform. It wraps
the vendor TVM/DSP runtime behind three small concepts, so a ROS 2 node
can run one or more models from a JSON file without calling the runtime
directly.

## Mental model

A graph is a JSON file (`exec_config.json`) that names some inputs, some
models, and how they connect. You give `rcar_model` three callbacks. The
library loads the `.so` files, starts a worker thread, pulls frames, runs
inference, and passes results to your callback.

You work with three things:

| Concept | What it is | Who provides it |
|---|---|---|
| `BaseModel` | Subclass with `preprocess` / `postprocess`. One per model in the JSON. | You |
| `FrameSource` | Where frames come from. Use `QueueFrameSource` and `push()` for a camera. Use the `Tagged…` variants for cascade stages. | You |
| `start_graph(json, session)` | Reads the JSON, connects your callbacks, and returns a `GraphHandle`. The destructor stops the graph. | Library |

The library routes work by name. Your callbacks receive the strings from
the JSON (`models.<name>`, `inputs.<port>`). Renaming or rewiring in the
JSON needs no code changes.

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
└── platform/             byte-identical copies of the legacy V4H sources,
                          see platform/README.md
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

// In the image callback, push frames. The runner pulls them.
src->push(rcar_model::ModelInput{frame, cv::Rect(0, 0, frame.cols, frame.rows)});

// graph's destructor stops the runner (sets the stop flag, calls stop() on
// every registered FrameSource to wake any blocked next(), then joins the
// thread) and releases the process singleton. Explicit graph->stop() /
// graph->join() are also available.
```

Relative paths inside the JSON (`inputs.<k>.file`, `models.<k>.file`)
resolve against the directory that holds the JSON, so the working
directory doesn't matter.

## Direct module loading (`TvmModel`)

The streaming `graph_runner` is a poor fit for a fixed model cascade that
your own control loop drives, such as an ACT policy. For that case,
`TvmModel` (`tvm_model.hpp`) loads a single self-contained TVM `.so`
(graph and params packed in `__tvm_dev_mblob`) and runs it synchronously:

```cpp
rcar_model::TvmModel model("/path/to/policy.so");
model.set_input_float(0, state.data(), state.size());
model.run();
std::vector<float> action(model.output_numel(0));
model.get_output_float(0, action.data(), action.size());
```

All I/O is float32, because the compiled `.so` files keep their input
`QuantizeLinear` and output `DequantizeLinear` in the graph. A PIMPL hides
the TVM dependency, so consumers call `find_package(rcar_model)` and link
`librcar_model.so` without TVM headers.

## `exec_config.json` schema

The vendored validator (`src/platform/config.h`) requires every block
below. Don't strip keys that look unused. The TVM compile pipeline
produces them and the validator still demands them.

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

The validator also enforces these rules:

- Model and input paths resolve relative to the JSON's directory.
- The length of the `outputs.<port>` array must match its fan-in.
- `workers`, `steps`, and `threads` are mutually exclusive at the top level.
- `outputs.<port>[i]` may be `{}` to skip dequantization.

### Field usage at runtime

`rcar_model` reads only some of these fields. The validator checks the
rest for the offline TVM compile and reference-app pipeline, so keep them
verbatim.

| Field | Read at runtime? |
|---|---|
| `inputs.<port>` key, `inputs.<port>.quantize` | yes, by `make_input()` and `collections.cc:84` |
| `outputs.<port>` key & length, `outputs.<port>[i].dequantize` | yes, by the validator and `common.cc:158` |
| `models.<name>` key, `.file`, `.runtime` | yes, by `make_model()`, `on_result`, and the loader |
| `connections` (without `[sample]`) | yes, by `build_context()` / `connect_models()` |
| `workers` / `steps` / `threads` | yes, by `execution::exec_ctx()` |
| `app-opts.{frame_per_loop,warmup}` | no, parsed but never read |
| `app-opts.number_of_loops` | no, forced to `UINT32_MAX` (`graph_runner.cpp:167`) |
| `compile-opts.stream_input` | no, forced to `true` (`graph_runner.cpp:172`) |
| `compile-opts.{threads,print_inference,display_output}` | no, not parsed |
| `inputs.<port>.file` / `.folder` | no, skipped under `LIVE_CAMERA` |
| `connections[i]` `[sample]` index | no, the parser accepts it but nothing uses it |

To port a new model, copy an existing `exec_config.json`, keep the "no"
rows verbatim, and edit the rest to match your topology. The quant and
dequant scales come from the TVM `reaction.yaml` at compile time.

### Picking a `FrameSource`

| Source | Use when |
|---|---|
| `QueueFrameSource` | One camera feeds a single-input model. |
| `TaggedFrameSource<Tag>` | Cascade stage whose input carries per-frame metadata (header, source bbox, …) that the result callback must pair with the output. |
| `MultiInputFrameSource` | One producer feeds a model with `num_inputs() > 1`, such as stereo L+R. |
| `MultiInputTaggedFrameSource<Tag>` | Cascade stage feeding a multi-input model, such as a VLA. |

Every variant has a bounded queue that drops the oldest entry when full.
Call `set_max_depth(1)` to keep only the latest frame.

## Classes and structs at a glance

### Graph entry point (`graph_runner.hpp`)

| Symbol | Purpose |
|---|---|
| `start_graph(json, session)` | Free function. Parses the JSON, registers factories, launches the runner thread, and returns a `GraphHandle`. |
| `GraphSession` | Plain struct that holds the three user callbacks: `make_model`, `make_input`, `on_result`. `start_graph` takes it by value. |
| `GraphHandle` | RAII handle that owns the runner thread and the registered sources. The destructor stops the graph. `stop()` and `join()` expose the two steps separately. |
| `GraphIO` | Internal map from names to `FrameSource`s and result callbacks. You rarely use it directly. |

### Models (`base_model.hpp`)

| Symbol | Purpose |
|---|---|
| `BaseModel` | Abstract base for every model. Implement `preprocess(ModelInput) -> cv::Mat` and `postprocess(tensors) -> ModelResult`. Override `num_inputs()` / `preprocess_multi()` for multi-input models. It stores the letterbox state that `map_coordinates_to_original` / `map_size_to_original` use to map coordinates back to the source image. |

### Frame sources (`frame_source.hpp`)

See the picker table above.

| Symbol | Purpose |
|---|---|
| `FrameSource` | Abstract producer. `next()` blocks until a frame arrives or `stop()` is called. An empty `ModelInput` means shutdown. |
| `QueueFrameSource` / `TaggedFrameSource<Tag>` / `MultiInputFrameSource` / `MultiInputTaggedFrameSource<Tag>` | Concrete variants for single or multi input, tagged or untagged. Each wraps a bounded queue that drops the oldest entry. |

### Data types (`model_input.hpp`, `model_result.hpp`, `model_shape_info.hpp`)

| Symbol | Purpose |
|---|---|
| `ModelInput` | One input slot. Vision models use `image` + `roi`. Multi-modal models use `tensor` or `text`. The model's `InputRole` says which field holds data. |
| `ModelResult` | Base output type. Has the timing fields described in "Timing semantics" below, plus `score`. Subclass it for per-model payloads. |
| `KeyPoint` / `KeyPointResult` | Stock keypoint output (x, y, confidence, class_id) for pose, hand, and face models. |
| `ModelShapeInfo` | The runtime fills it from the TVM module with input/output shapes, dtypes, NCHW/NHWC layout, quant params, and `InputRole`. Read it in `on_loaded()`. |
| `InputRole` | Enum with values `IMAGE` (enables the NCHW heuristic), `TEXT`, `STATE`, `EMBEDDING`, `GENERIC`. |

### Helpers (`utils.hpp`, `logging.hpp`)

| Symbol | Purpose |
|---|---|
| `Utils::non_maximum_suppression_batched` | Per-class batched NMS for axis-aligned or rotated boxes. |
| `Utils::write_from_float` / `read_as_float` | Float to integer tensor conversion and back, using `ModelShapeInfo::Quant`. Handles `remove_input_quantize` / `remove_output_quantize`. |
| `MODEL_INFO/DEBUG/WARN/ERROR` | Logging macros for this library, backed by spdlog. |

## Timing semantics

`ModelResult` has three timing floats per inference. Each one measures a
different window:

| Field | What it measures | Set by |
|---|---|---|
| `preprocess_ms` | Wall-clock time of `adapter_preprocess` + `write_input_tensor` for the terminal stage, counting only the work. It excludes the time blocked in `FrameSource::next()`. It is `0` for pure model-to-model stages, where no preprocess hook fires. Use it to profile your preprocess code. | Wrapper (`prepostproc.cpp` inside `preprocess_input`) |
| `inference_ms` | Cumulative wall-clock time over the cascade. It adds this stage's `mod->run()` to the `mod->run()` of every transitive upstream stage. For a YOLOv5 to NMS lane, this is `dsp_run + nms_run`. For a single-stage lane it equals the stage's own time. | The vendor code stamps each stage via `rcar_record_run_time` after `mod->run()`. The wrapper sums them via `upstream_by_model` in `postprocess_output`. |
| `postprocess_ms` | Wall-clock time of `adapter_postprocess` (terminal stage only). | Wrapper (`prepostproc.cpp` inside `postprocess_output`) |

The cascade sum covers internal model-to-model edges declared in
`connections`. Some stages are chained by user code through separate
`FrameSource` pushes, for example a YOLOX detection callback that pushes
crops into a MediaPipe `FrameSource`. The runtime treats those as
independent graphs, so each one reports its own `inference_ms`.

None of the three fields covers the wait for the next input. For
end-to-end latency, subtract publish timestamps in your `on_result`
callback.

## Limitations

- **One graph at a time per process.** The vendored V4H runner shares
  process-global state (`g_user_data` / `g_stop_cb` in `execution.cc`,
  the `output_infos()` map, `postpro_mtx`), so two `GraphHandle`s cannot
  run concurrently. Put multiple lanes (cascades, multiple cameras, and so
  on) in a single `exec_config.json` and let `make_model` / `make_input`
  route them by name.
- **Sequential restart works.** `~GraphHandle` releases all the per-graph
  vendor state. `~modules()` clears `output_infos()`, `postpro_mtx`
  initializes itself on first use, and `cur_id` resets at each `execute()`
  entry. You can call `start_graph(...)` again after the prior handle is
  destroyed.
- **Multiple DSPs work in one process, not across processes.** Multiple
  TVM `.so` files in one process coexist only if each targets a different
  physical DSP core (V4H has DSP0..DSP3). TVM bakes the DSP core into the
  `.so` at compile time. The file's contents pick the core, and the
  `models.<name>` label has no effect on it.
- **`BaseModel` instances are not thread-safe.** `software_preprocess`
  caches letterbox state that `map_coordinates_to_original` /
  `map_size_to_original` read, so a single worker must drive each
  instance. The runner already does this. It only matters if you call the
  model yourself outside `start_graph`.
