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



### 检测推理和评分

`run_inference.py` 根据注册表调用模型原生推理接口。普通图片输入使用 `input.image_dir`。如需从多个目录或 zip 包读取图片，可将 `input.image_manifest` 设为 JSONL 路径，每行指定图像键和像素来源，例如：

```jsonl
{"file_name":"001.jpg","path":"/data/images/001.jpg"}
{"file_name":"002.jpg","archive":"/data/images.zip","member":"images/002.jpg"}
```

使用原生矩形验证配置的 YOLO 模型会按图像宽高比分批，批大小影响填充尺寸。复现归档协议时，4、7、18、20、21、29、33、60 号使用 `runtime.batch_size=16`，12、34、46、47 号使用 1。模型只读取图片。若原数据加载器使用了重命名文件，可在清单的 `sort_key` 中保留原排序文件名，便于在宽高比相等时重建同一批。

推理结果每图一行，`detections` 中每个框包含模型的 `class_id`、`score` 和原图像素坐标 `bbox_xyxy`。图文模型在 `request.categories` 中接收有序提示词。OWL 模型对一批图像计算一次图像特征和候选框，再用七个模板的分类结果平均 logits。WildDet3D 可在 `request.intrinsics` 接收 3×3 相机内参，按类执行 NMS 时可用 `request.prompt_batch_size` 控制每次送入模型的提示词数。ONNX 模型使用 `runtime.backend="onnxruntime"`，其余模型使用 `torch`。

`evaluate.py` 在推理结束后读取 COCO bbox 标注和预测。检测评测配置包含 `task`（`detection`）、`benchmark`、`ground_truth`、`predictions`、`metrics`（如 `["AP", "AP50"]`）和指标 `output` 路径。评测器按 `file_name` 对齐图片，检查重复或缺失的预测行。模型类别与数据集编号不同时，`category_mapping` 显式指定模型编号到 COCO 类别编号的映射。空预测图也须保留一行。
