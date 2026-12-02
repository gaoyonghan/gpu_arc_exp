# Classification inference architecture experiment

This experiment is a small implementation of the project architecture. **The architecture is the subject; BEiT is one registered example.** It is not a BEiT-specific pipeline. The same classification pipeline is intended to call any model adapter that implements the family contract.

## Architecture and call flow

```text
User inference config
  ├─ model id ───────────────┐
  ├─ input location/options  │
  ├─ runtime/backend options │
  └─ prediction output       │
                             ▼
                      Model registry
                 model id → task, lineage,
                 local cache, options
                             │
                             ▼
             Classification task pipeline
       enumerate → batch → preprocess → forward
       → decode → normalize → write predictions
                             │
                   ┌─────────┴────────┐
                   ▼                  ▼
        Lineage/model adapter    Runtime backend
        load/preprocess/forward/  device, tensor move,
        decode for this family   inference context
                   │                  │
                   └─────────┬────────┘
                             ▼
                 Standard prediction JSONL

Separate evaluation flow:
Evaluation config → benchmark adapter (GT → canonical targets)
                  → shared classification metric engine → metrics
```

## Ownership: what each layer does

| Layer | Owns | Does not own |
|---|---|---|
| User config | Select model id, input, runtime settings, output path | Model implementation or ground-truth interpretation |
| Model registry | Resolve model id to task, lineage/adapter, weights and model options | Per-run orchestration |
| Task pipeline | Stable classification sequence: enumerate, batch, call adapter, normalize and write | Model-specific preprocessing or labels/metrics |
| Lineage adapter | Model loading and family-specific preprocess/forward/decode | Dataset traversal, output paths or benchmark scoring |
| Runtime backend | Device selection, model placement, single/multi-GPU batch parallelism and inference context using the installed Torch build | Model semantics; this experiment does not add vendor kernels |
| Benchmark adapter | Convert one benchmark's annotations to canonical `(sample_id, class_id)` targets | Inference or metric formula |
| Metric engine | Compute classification metrics from canonical targets and predictions | Reading benchmark-specific files |

The pipeline's role is **shared orchestration for a task**, not a unique inference implementation for every model. There is one classification pipeline for compatible image-classification adapters. Detection would have its own task pipeline because its input/output semantics differ. A lineage adapter is replaceable at the pipeline boundary. Runtime backend is a separate seam for device/runtime behavior. Evaluation is a separate command and flow.

The split is logical, not just file placement: the pipeline has no Hugging Face imports and reads no ground truth; the BEiT adapter has no directory traversal or output-file ownership; the ImageNet adapter is only one way to normalize labels; the metric engine only receives canonical values.

## Model registry and lineage contract

`registry/models.json` maps a public model id to its task, the shared `single_image_classifier` lineage, an adapter key, weights and model-specific options. The user config selects only the model id; it does not copy family/adapter internals into every run config. The generic pipeline resolves the adapter from the registry. Adding a model in this lineage should normally mean adding a registry record. Adding a genuinely new lineage means implementing the same task contract and registering a new task pipeline. No generated, duplicated per-model inference script is needed.

The Hugging Face and Ultralytics adapters are two implementations of the same single-image classification contract; BEiT, Ahmed and Anzhc are registered examples. If a model fails, first identify whether the failing boundary is config/registry, common task orchestration, the selected adapter, or installed runtime. Change the common architecture only when the contract or task-level sequence proves insufficient beyond one adapter.

## Inference output contract

Each JSONL line has a stable schema independent of the benchmark:

```json
{"sample_id":"ILSVRC2012_val_00000001","model_id":"microsoft/beit-base-patch16-224","predictions":[{"class_id":281,"score":0.72},{"class_id":282,"score":0.08}]}
```

`sample_id` is the input image's relative path without its suffix. `class_id` is the model's output index and `score` is its probability. Inference accepts an image directory and does not need labels. Ground-truth mapping belongs only to evaluation.

## Run

Run from this directory in the prepared MX environment. These two model checks use the e33 image, and paths in the example config use `/project` for the existing model/data mount; adjust only those config paths if the mount point differs.

```bash
python run_inference.py --config configs/inference.json
python evaluate.py --config configs/evaluation.json
```

A smoke run is an inference-only override and does not trigger evaluation:

```bash
python run_inference.py --config configs/inference.json --max-images 4 --output outputs/beit_smoke.jsonl
```

The inference config supports both the existing single-device form and an explicit multi-GPU list. For example, replace `runtime.device` with `runtime.devices` to use two visible CUDA devices:

```json
"runtime": {
  "backend": "torch",
  "devices": ["cuda:0", "cuda:1"],
  "batch_size": 64,
  "top_k": 5
}
```

The first listed GPU is the primary device; PyTorch `DataParallel` splits each batch across the listed devices and gathers logits back on the primary device. The installed Torch/vendor build must support `DataParallel` for its CUDA-compatible devices. With one `runtime.device`, the existing single-GPU behavior is retained.

The ImageNet evaluator reads ImageNet-specific labels and synset mapping through its benchmark adapter, converts them to canonical targets, then invokes the shared top-k metric engine. Another benchmark can use a different ground-truth adapter and the same metric engine if it represents single-label classification; it does not need to pretend its source annotations are already ImageNet-shaped.

## Experiment limits

This is a classification architecture experiment with one concrete lineage adapter and one benchmark adapter. The `torch` backend uses the Torch build already installed in the selected environment. It is an architectural seam, not a claim that a new MX operator/kernel was implemented. Future vendor-specific behavior should be added at the backend/runtime boundary only where the installed vendor stack requires it.

## First two registered models

This revision keeps both models in the `single_image_classifier` task pipeline while
using different adapters selected by the registry within one lineage:

| Model | Model-card facts used by the adapter | Adapter details |
|---|---|---|
| `Ahmed9275/Vit-Cifar100` | Hugging Face `ViTForImageClassification`, Cifar100, 100 classes | `AutoImageProcessor` + `AutoModelForImageClassification` + softmax top-k |
| `Anzhc/Race-Classification-FairFace-YOLOv8` | Ultralytics classification checkpoint, FairFace, 7 classes, five published variants | `YOLO.predict()` owns preprocessing/forward + probability top-k decoding |

The model-card URLs and frozen card metadata are retained in the source model folders.
The experiment registry selects the default Anzhc `yolo11l` weight. A different published
variant is a registry change, not a new inference entrypoint.

Run either model with the same entrypoint and the same user config. The model id can be
overridden for a run; model-specific weights and adapter options remain in the registry:

```bash
python run_inference.py --config configs/inference.json \
  --model-id Ahmed9275/Vit-Cifar100 \
  --image-dir /project/dataset/imagenet1k_val/val --recursive --max-images 8 \
  --output outputs/ahmed_vit_cifar100_predictions.jsonl
python run_inference.py --config configs/inference.json \
  --model-id Anzhc/Race-Classification-FairFace-YOLOv8 \
  --image-dir /project/dataset/imagenet1k_val/val --recursive --max-images 8 \
  --output outputs/anzhc_fairface_predictions.jsonl
```

The registry paths point to the current MX workspace. These smoke runs use a small subset
of the existing ImageNet image tree as generic image input; that checks the inference
contract only and is not a FairFace or Cifar100 evaluation. When the experiment is moved
to a new image or machine, update only the registered cache/checkpoint paths and the
user-selected input directory; the pipeline and model adapters do not change.
