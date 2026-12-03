# Task-based inference architecture experiment

This repository is a small implementation of the proposed inference architecture. The architecture is the subject; BEiT and the other registered models are examples. The goal is to keep one task flow stable while allowing models with different loading, preprocessing, forward, and postprocessing details to share that flow.

## Call flow

```text
User inference config
  ├─ model id, local weights path, input, runtime, output
  ▼
Model registry
  ├─ task → inference pipeline (classification or detection)
  ├─ lineage
  ├─ loader options
  └─ component composition
  ▼
Classification task pipeline
  ├─ enumerate images
  ├─ create batches
  ├─ call the selected lineage
  └─ write the common prediction JSONL
  ▼
single_image_classifier lineage
  ├─ loader
  ├─ preprocessor
  ├─ predictor
  └─ postprocessor
  ▼
Runtime backend
  └─ device placement, tensor movement, inference context
```

Evaluation remains a separate command. It reads the prediction JSONL and a canonical ground-truth JSONL, so changing the evaluation benchmark does not change the inference flow.

## Repository structure

```text
configs/
  inference.json                 # user-selected model, input, runtime, output
  evaluation.json                # prediction and canonical ground-truth inputs
registry/
  models.json                    # model → task, lineage, components, loader options
src/
  pipeline/
    classification.py            # image enumeration, batching, output writing
    detection.py                 # detection entry point (not implemented yet)
  lineages/
    classification/single_image_classifier/
      pipeline.py                # fixed lineage order
      contracts.py               # component contracts
      components/
        registry.py              # component names → implementations
        huggingface.py            # HF loader, preprocessor, predictor
        ultralytics.py            # Ultralytics loader and predictor
        common.py                 # identity preprocessor and top-k postprocessor
  runtime/
    torch_backend.py             # device and Torch-runtime behavior
  evaluation/
    registry.py                  # task → evaluation function
    classification/
      evaluator.py               # match predictions to canonical ground truth
      metrics.py                 # top-k accuracy
      ground_truth.example.jsonl # canonical classification GT example
      benchmarks/imagenet1k.py   # convert ImageNet annotations to canonical GT
    detection/
      evaluator.py               # detection scoring entry point (not implemented yet)
run_inference.py                 # inference entrypoint
evaluate.py                      # evaluation entrypoint
```

The lineage owns the fixed order of the inference steps. Components own one step. The registry composes components for each model. This is a logical split: the common pipeline does not import a model library, and a model component does not enumerate datasets or write output files.

Inference selects the task from the model registry; users do not repeat it in the inference config. Evaluation selects the task from `configs/evaluation.json`, independently of any model. Only classification is implemented. Detection has named entry points, but no registered models, predictions, or AP scoring yet.

## Registry composition

Both Hugging Face models and the Ultralytics checkpoint use the same `single_image_classifier` lineage. Their registry records differ only in the components needed by their model libraries:

```json
{
  "lineage": "single_image_classifier",
  "components": {
    "loader": "huggingface_loader",
    "preprocessor": "huggingface_preprocessor",
    "predictor": "huggingface_predictor",
    "postprocessor": "topk_postprocessor"
  }
}
```

The Ultralytics record uses `ultralytics_loader`, `identity_preprocessor`, `ultralytics_predictor`, and `ultralytics_probs_topk_postprocessor`. The identity preprocessor is intentional: Ultralytics performs image preprocessing inside `predict()`, so the lineage still has the same preprocessor slot without pretending there is a separate transform step.

Adding another compatible model normally means adding a registry record and selecting an existing component combination. Add a pipeline for a new task. A different inference order within the same task only needs a new lineage. A small model-specific difference gets a new component rather than a new copy of the whole pipeline.

## Output contract

Inference writes one JSON object per image:

```json
{"sample_id":"ILSVRC2012_val_00000001","model_id":"microsoft/beit-base-patch16-224","predictions":[{"class_id":281,"score":0.72},{"class_id":282,"score":0.08}]}
```

`score` is the original model score: a logit for BEiT and ViT, a probability for the Ultralytics classifier. Top-1 and Top-5 accuracy use ranked class IDs only.

Inference does not need ground-truth labels. Ground-truth conversion belongs to the evaluation side, where a benchmark adapter produces canonical `sample_id` and `target` records.

## Classification ground truth

[The JSONL template](src/evaluation/classification/ground_truth.example.jsonl) uses illustrative labels. Write one record per image. `sample_id` is the image path relative to the inference image directory, without its final extension. `target` is the integer class ID used by the model. If your annotations already follow this format, set `ground_truth` in `configs/evaluation.json` to that file.

For ImageNet-1K validation images stored directly in the input directory, convert the original annotations once:

```bash
python -m src.evaluation.classification.benchmarks.imagenet1k \
  --labels-csv /project/dataset/ImageNet-1K/LOC_val_solution.csv \
  --synset-mapping /project/dataset/ImageNet-1K/LOC_synset_mapping.txt \
  --output outputs/imagenet1k_ground_truth.jsonl
```

The converter uses the CSV `ImageId` as `sample_id` and assigns class IDs starting at zero in synset-file order. Use a mapping ordered like the model's output classes. For another dataset, write the same two fields from its own annotations; the evaluator does not call dataset converters.

## Run

Set `model_id` and `model_path` together in `configs/inference.json`. For Hugging Face, `model_path` points to the local directory containing the model, weights, and image processor configuration. For Ultralytics it points to the `.pt` file. Use a path visible inside the environment running inference.

See the [BEiT model directory example](examples/beit-base-patch16-224/) for the files loaded from `model_path`.

Run from this directory in the prepared environment:

```bash
python run_inference.py --config configs/inference.json
python evaluate.py --config configs/evaluation.json
```

For an inference-only smoke run:

```bash
python run_inference.py --config configs/inference.json --max-images 4 \
  --output outputs/beit_smoke.jsonl
```

The runtime accepts either `runtime.device` for one GPU or `runtime.devices` for an explicit device list. The first listed device is the primary device for Torch `DataParallel` when the installed backend supports it.

## Registered examples

| Model | Shared lineage | Component-specific behavior |
|---|---|---|
| `microsoft/beit-base-patch16-224` | `single_image_classifier` | Hugging Face image processor and model loader, top-k from raw logits |
| `Ahmed9275/Vit-Cifar100` | `single_image_classifier` | Hugging Face image processor and model loader, top-k from raw logits |
| `Anzhc/Race-Classification-FairFace-YOLOv8` | `single_image_classifier` | Ultralytics owns preprocessing and forward; postprocessor reads classification probabilities |

The registry keeps model metadata. Local paths belong in the user config. It does not generate a separate inference script for each model.
