# Multiscale detection preprocessing refactor

Reference baseline: `92689d7` (pre-refactor source). Scope: preprocessing for the 32 `multiscale_detection` records only. Loader, Forward, postprocessing, evaluation, and lineage membership are unchanged.

## Old-path operation comparison

| Old path / models | Operation (execution order) | Function and input → output | Parameters and source | Shared implementation |
|---|---|---|---|---|
| `configured_yolo.py:prepare_images` (Ultralytics-family, 25) | Canvas | `rect_batch_hw` or `autoshape_batch_hw`: image H/W list → batch canvas | `size`, model stride, padding; model recipe | `rect_model_canvas`, `autoshape_model_canvas` |
| | Array / optional pre-resize | PIL/array → HWC uint8; optional HWC resize | size, rounding, interpolation by scale direction | `image_array`, `image_resize_to_side` |
| | Letterbox / layout | HWC → HWC canvas → CHW | stride, auto, scaleup, centering, fill value | `image_letterbox`, `image_layout` |
| | Batch / scale / geometry | CHW samples → NCHW float; original H/W + gain/pad records | device, model precision, divisor; geometry gain/pad convention | `stack_samples`, `rescale_batch`, `yolo_geometry` |
| `yolov5_rect.py:prepare_batch` (YOLOv5, 3) | Canvas | H/W list → rectangular canvas | size, stride, padding 0.5 | `rect_model_canvas` |
| | Array / pre-resize / letterbox | PIL/array → HWC uint8 → resized HWC → letterboxed HWC | resize cap/rounding and area-vs-bilinear; scaleup false | `image_array`, `image_resize_to_side`, `image_letterbox` |
| | Layout / batch / scale / geometry | HWC → CHW → NCHW float; original H/W + pre-resize gain / integer pad | device, divisor; use pre-resize gain | `image_layout`, `stack_samples`, `rescale_batch`, `yolo_geometry` |
| `nemotron_boxes.py:prepare` (Nemotron, 3) | Single image and fixed canvas | One PIL image → tensor, HWC→CHW float | canvas size; policy `single` | `fixed_canvas`, `image_to_tensor`, `image_layout`, `image_float` |
| | Resize / clip / pad / conditional scale | CHW float → resized → clipped → canvas padded; multiply by 255 iff max ≤ 1 | inverse-ratio floor resize, fill 114, clip 0..255, conditional rescale | `image_resize`, `image_clip`, `image_pad`, `image_rescale_if_max` |
| | Batch / geometry | CHW → NCHW; `(original_hw, canvas_hw)` pair | single-pair Geometry contract | `stack_samples`, `canvas_geometry(single_pair=true)` |
| `onnx_yolo.py:prepare` (ONNX YOLO, 1) | Runtime input canvas | H/W → graph-declared canvas | ONNX model input metadata | `model_input_canvas` |
| | Array / letterbox / layout | PIL/array → HWC uint8 letterbox → CHW | scaleup, center, fill 114; stride/auto as configured | `image_array`, `image_letterbox`, `image_layout` |
| | Batch / scale / feed / geometry | CHW → NCHW graph dtype array → named input dict; original H/W + pixel-rounded pad | graph dtype, input name, divisor | `graph_batch`, `graph_rescale_batch`, `graph_feed`, `yolo_geometry` |

Resize, letterbox, padding, clipping, scaling, layout, tensor conversion, stacking, and geometry calculation already had reusable low-level implementations. The refactor removes the four path-level orchestration functions from multiscale binding; model-specific numerical details remain expressed as component types and kwargs in `model.json`.

## Config and runtime contract

All 32 records declare the same four slots: `canvas`, ordered `image_steps`, ordered `batch_steps`, and `geometry`. `components.preprocessor` is `configured` for all records. `build_preprocessor()` binds each `type` plus `kwargs` once. The task Pipeline still applies `batch_policy` (including single-image scheduling); the configured builder performs the declared per-image operations, batch operations, and geometry calculation.

`PreprocessSample` carries pixels, original/resized dimensions, optional letterbox Geometry, and optional pre-letterbox dimensions. `PreprocessContext` carries the computed canvas, runtime model/device/dtype, and the batch samples. Geometry is returned separately alongside model inputs and is not hidden in the tensor.

The Nemotron `single_pair` option preserves its existing decoder input shape. The ONNX `graph_feed` operation uses the runtime graph input name and returns the same named-input mapping expected by ONNX Runtime.

## Coverage in the 32 model configs

| Configured operation | Uses |
|---|---:|
| Canvas: `fixed_canvas` / `rect_model_canvas` / `autoshape_model_canvas` / `model_input_canvas` | 18 / 12 / 1 / 1 |
| `image_array` / `image_letterbox` / `image_layout` | 29 / 29 / 32 |
| `image_resize_to_side` | 13 |
| Nemotron tensor path: `image_to_tensor`, `image_float`, `image_resize`, `image_clip`, `image_pad`, `image_rescale_if_max` | 3 each |
| Batch: `stack_samples` / `rescale_batch` / `graph_batch` / `graph_rescale_batch` / `graph_feed` | 31 / 28 / 1 / 1 / 1 |
| Geometry: `yolo_geometry` / `canvas_geometry` | 29 / 3 |

## Validation status

`tests/test_detection_multiscale_preprocessing.py` compares the configured outputs against the preserved `92689d7` operation recipes for one representative record per former path, including exact tensor/array values and Geometry shape. It also checks all 32 configs, mixed-aspect-ratio batches, equal-shape stride behavior, config-only resize/rescale changes, adding Normalize, and changing operation order. This is preprocessing-level equivalence; GPU model inference and AP regression are separate and were not run by these component tests.

On 2026-12-09 the full `test_detection*.py` unittest suite ran inside the MX `mx-classification-new` container using `/opt/model-envs/e07/bin/python`: **43 tests passed**. The representative legacy/new pixel and geometry comparisons are part of that suite; they use deterministic synthetic RGB images and runtime stand-ins, not real model weights. No claim of full 32-model numerical or final detection equivalence follows from this result.

All eight MX GPUs had active users when checked. Therefore no real-weight GPU end-to-end comparison was run in this stage. Real-image comparisons across more sizes, dtypes and batching policies, and frozen-output final detections, remain required before accepting the change. The local workstation's default Python lacks PyTorch and ONNX Runtime; the successful result above is from the MX environment, not that local interpreter.
