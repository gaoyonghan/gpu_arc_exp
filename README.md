# 国产 GPU 统一推理框架

## 项目概述

本项目为不同视觉任务在国产GPU生态上提供统一的推理框架和评测框架。选择模型、指定输入数据和运行设备后，框架会根据模型所属的任务调用相应的推理流程，并将预测写入文件。需要评测时，再用该任务的评测入口将预测与真实标注进行比较。
目前已适配的GPU：
| 目前已适配的GPU型号 | 沐曦 C500 | 昇腾 910B | S5000 | MLU590|


目前已适配的任务类型及对应模型，详见[模型注册表](https://github.com/gaoyonghan/gpu_arc_exp/blob/single-image-lineage/registry/models.json)

## Requirement before start

#环境

本项目为已经适配的模型提供的环境包镜像，具体模型所需镜像见*********，通过*************拉取。另外新注册的模型可以根据模型卡要求的环境依赖在不同GPU上构建对应的环境。

#benchmark

为维护统一的评测框架流程，我们要求benchmark的gt格式符合固定的格式要求。本项目已为常用的评测benchmark提供gt格式的转换脚本，如imagenet，分类具体格式要求见https://github.com/gaoyonghan/gpu_arc_exp/blob/single-image-lineage/src/evaluation/classification/ground_truth.example.jsonl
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
