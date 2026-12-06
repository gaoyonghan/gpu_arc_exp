# 国产 GPU 统一推理框架

## 项目概述

本项目为不同视觉任务在国产GPU生态上提供统一的推理框架和评测框架。选择模型、指定输入数据和运行设备后，框架会根据模型所属的任务调用相应的推理流程，并将预测写入文件。需要评测时，再用该任务的评测入口将预测与真实标注进行比较。
目前已适配的GPU：
| 目前已适配的GPU型号 | 沐曦 C500 | 昇腾 910B | S5000 | MLU590|


目前已适配的任务类型及对应模型，详见[模型注册表](https://github.com/gaoyonghan/gpu_arc_exp/blob/single-image-lineage/registry/models.json)

## Requirement before start

### Environment

本项目为已经适配的模型提供的环境包镜像，具体模型所需镜像见*********，通过*************拉取。另外新注册的模型可以根据模型卡要求的环境依赖在不同GPU上构建对应的环境。

### Benchmark

为维护统一的评测框架流程，我们要求benchmark的gt格式符合固定的格式要求。本项目已为常用的评测benchmark提供gt格式的转换脚本，如imagenet，分类具体格式要求见https://github.com/gaoyonghan/gpu_arc_exp/blob/single-image-lineage/src/evaluation/classification/ground_truth.example.jsonl，
imagenet的转换脚本见https://github.com/gaoyonghan/gpu_arc_exp/blob/single-image-lineage/src/evaluation/classification/benchmarks/imagenet1k.py。
若使用未注册的benchmark，应先对应该任务的gt格式要求做对应的gt格式转换脚本，然后使用我们的统一评测代码。




## Start

1、环境设置

2、填写inference.json

3、运行推理

python run_inference.py --config configs/inference.json

在 `output.predictions` 指定的位置查看结果。

4、填写evaluate.json

5、运行评测

python evaluate.py --config configs/evaluation.json



## Project Development and Maintenance

| 要接入什么 | 从哪里修改 |
| --- | --- |
| 新模型 | 在[注册表](registry/models.json)中复用已有谱系和组件。加载或后处理有差异时，补对应组件；推理步骤的组织方式不同时，再新增谱系。 |
| 新评测集 | 在[对应任务的评测目录](src/evaluation/)提供标注转换脚本，生成该任务的标准标注。推理入口无需读取评测集标签。 |
| 新任务 | 定义任务的输入、预测和标注格式，实现任务 pipeline 与评测器，并接入推理、评测入口。 |
| 新 GPU | 先在目标设备的运行环境中验证已有后端。若设备放置或张量操作需要适配，从[运行时](src/runtime/)接入。
### Registered examples

| Model | Shared lineage | Component-specific behavior |
|---|---|---|
| `microsoft/beit-base-patch16-224` | `single_image_classifier` | Hugging Face image processor and model loader, top-k from raw logits |
| `Ahmed9275/Vit-Cifar100` | `single_image_classifier` | Hugging Face image processor and model loader, top-k from raw logits |
| `Anzhc/Race-Classification-FairFace-YOLOv8` | `single_image_classifier` | Ultralytics owns preprocessing and forward; postprocessor reads classification probabilities |


