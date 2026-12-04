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

为维护统一的评测框架流程，我们要求benchmark的gt格式符合固定的格式要求。本项目已为常用的评测benchmark提供gt格式的转换脚本，如imagenet，分类具体格式要求见https://github.com/gaoyonghan/gpu_arc_exp/blob/single-image-lineage/src/evaluation/classification/ground_truth.example.jsonl，imagenet的转换脚本见https://github.com/gaoyonghan/gpu_arc_exp/blob/single-image-lineage/src/evaluation/classification/benchmarks/imagenet1k.py。若使用未注册的benchmark，应先对应该任务的gt格式要求做对应的gt格式转换脚本，然后使用我们的统一评测代码。




## Start

1、环境设置

2、填写inference.json

3、运行推理
python run_inference.py --config configs/inference.json

## Registered examples

| Model | Shared lineage | Component-specific behavior |
|---|---|---|
| `microsoft/beit-base-patch16-224` | `single_image_classifier` | Hugging Face image processor and model loader, top-k from raw logits |
| `Ahmed9275/Vit-Cifar100` | `single_image_classifier` | Hugging Face image processor and model loader, top-k from raw logits |
| `Anzhc/Race-Classification-FairFace-YOLOv8` | `single_image_classifier` | Ultralytics owns preprocessing and forward; postprocessor reads classification probabilities |

The registry keeps model metadata. Local paths belong in the user config. It does not generate a separate inference script for each model.
