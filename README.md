# 掩码生成统一推理与评测框架

## 项目概述

本项目支持图像点提示、框提示、文本提示、视频目标跟踪和医学体积掩码生成。[模型注册表](registry/model_registry.json) 收录 16 个模型。选择模型后，[推理入口](run_inference.py) 读取输入和提示，生成掩码预测。[评测入口](evaluate.py) 按 `sample_id` 将预测与真实标注（GT）配对，计算 mIoU。

在项目根目录执行以下命令。首次运行可按 [Start](#start) 准备数据。已有请求清单和标注时，只需修改 [推理配置](configs/inference.json) 和 [评测配置](configs/evaluation.json)，再运行两个公共入口。

## Requirement before start

### 项目目录与模型资源

```text
工作目录/
├── mask-generation/
│   ├── README.md
│   ├── run_inference.py
│   ├── evaluate.py
│   ├── configs/                         # 本次运行的推理和评测配置
│   ├── models/
│   │   └── facebook__sam-vit-base/weight/
│   │       └── model.safetensors
│   ├── registry/
│   │   ├── model_registry.json
│   │   └── mask-generation/facebook--sam-vit-base/model.json
│   └── src/
│       ├── config.py
│       ├── registry.py
│       ├── data/
│       ├── runtime/
│       ├── pipeline/mask-generation.py
│       ├── lineages/mask-generation/
│       └── evaluation/mask-generation/
└── mask-generation_local_legacy/
    └── Dataset/COCO-2017/
        ├── annotations/lvis_v1_val.json
        ├── train2017/
        └── val2017/
```

迁移时保留项目代码、所选模型的完整资源目录和对应数据集。部分模型还要从 `_shared_test_resources/code/` 加载网络实现，或从 `weight/test_code/` 加载视频脚本与 Node.js 依赖。只复制权重文件会丢失这些依赖。

| 路径 | 相对位置 |
| --- | --- |
| 命令行的 `--config` | 执行命令时的工作目录 |
| 推理和评测配置中的文件路径、请求清单里的资源路径 | 项目根目录 `mask-generation/` |
| 注册表中的 `recipe` | `registry/` |
| 模型配置的 `checkpoint` 文件 | 推理配置的 `model_path` 目录 |
| 转换命令中的 `--dataset-path` 和 `--output` | 项目根目录 |

### Benchmark

[数据准备脚本](src/evaluation/mask-generation/benchmarks/mask_benchmarks.py) 按数据集选择[转换模块](src/evaluation/mask-generation/benchmarks/catalog.json)，将原始数据转换为两份 JSONL 文件。转换时显式指定原始数据集和输出目录，无需模型、权重或运行配置。每行对应一条 JSON 记录。

| 文件 | 内容与用途 |
| --- | --- |
| `requests.jsonl` | 推理请求，包含 `sample_id`、`kind`、输入路径和提示。清单中不能包含 `truth` 或 `target`。 |
| `ground_truth.jsonl` | 评测标注，包含 `sample_id`、`target`，可选 `group` 和有效像素掩码 `valid`。 |

例如，自有图片的点提示请求可以写成下面这样。图片路径相对于项目根目录，点坐标按原图的 `[x, y]` 顺序填写。

```json
{"sample_id":"example-001","kind":"image-point","image":"inputs/example.jpg","point":[120,80]}
```

二维掩码使用 COCO RLE 编码，多实例标注使用 RLE 列表，三维标注使用逐切片 RLE 和体积形状。参见 [GT 示例](src/evaluation/mask-generation/ground_truth.example.jsonl) 和 [数据准备说明](src/evaluation/mask-generation/benchmarks/README.md)。视频和体积请求可产生多条预测，评测时 GT 应与**预测记录**的样本 ID 集合完全一致。

## Start

### 1. 准备输入和标注

示例使用 COCO-2017 图片和 LVIS v1 验证标注。将 `--dataset-path` 指向包含 `annotations/lvis_v1_val.json` 的目录。下面生成两条点提示请求及对应标注，两条请求可能来自同一张图。

```bash
python3 -m src.evaluation.mask-generation.benchmarks.coco2017 \
  --dataset-path ../mask-generation_local_legacy/Dataset/COCO-2017 \
  --output outputs/prepared/COCO-2017 \
  --max-samples 2
```

准备全量数据时省略 `--max-samples` 和 `--max-frames`。视频任务可用 `--max-samples 1 --max-frames 4` 测试一个序列，至少需要三帧。MedSAM 可用 `--max-samples 1 --max-frames 1` 测试一个病例的首个非空切片。请在准备阶段限制样本数量，确保推理和评测使用相同范围。

### 2. 填写 inference.json

`model_id` 选择已注册模型，`model_path` 指向对应的权重目录。掩码任务的 `input.manifest` 同时提供输入路径与提示，指向第 1 步得到的 `requests.jsonl`。

```json
{
  "model_id": "facebook/sam-vit-base",
  "model_path": "models/facebook__sam-vit-base/weight",
  "input": {
    "manifest": "outputs/prepared/COCO-2017/requests.jsonl"
  },
  "runtime": {
    "backend": "torch",
    "device": "cuda:0",
    "batch_size": 1
  },
  "output": {
    "predictions": "outputs/predictions.jsonl"
  }
}
```

### 3. 运行推理并查看预测

```bash
python3 run_inference.py --config configs/inference.json
```

推理结果写入 `output.predictions` 指定的 [JSONL 文件](#结果文件)。每条记录包含 `sample_id`、`model_id` 和 `prediction`，部分任务另有 `group`。入口打印的 `images` 数量表示输出记录数。

### 4. 填写 evaluation.json

[configs/evaluation.json](configs/evaluation.json) 中的 `predictions` 必须指向上一步的预测文件，`ground_truth` 指向第 1 步生成的标注。

```json
{
  "task": "mask-generation",
  "benchmark": "COCO-2017",
  "predictions": "outputs/predictions.jsonl",
  "ground_truth": "outputs/prepared/COCO-2017/ground_truth.jsonl",
  "metrics": [
    "miou"
  ],
  "output": "outputs/metrics.json"
}
```

`task` 选择评测器，`benchmark` 标记结果所属的数据集。评测器按 `predictions` 和 `ground_truth` 的路径读取文件，按 `sample_id` 配对。掩码任务当前支持 `["miou"]`，省略 `metrics` 时默认计算 mIoU，填写其他指标会报错。

### 5. 运行评测

```bash
python3 evaluate.py --config configs/evaluation.json
```

打开 `outputs/metrics.json`，检查 `ground_truth_samples`、`prediction_samples` 和 `mask_pairs`。默认两条点提示的示例中，这三个值都应为 `2`。如果提示样本缺失、重复或多余，检查两份文件是否来自同一次数据准备。

### 切换模型和数据集

模型和数据集由使用者分别选择。模型注册表决定使用哪套推理流程，输入清单决定实际处理哪些样本。只修改 `benchmark` 不会切换数据。请确保模型支持清单里的提示类型。

| 操作 | 修改 `inference.json` | 修改 `evaluation.json` |
| --- | --- | --- |
| 更换模型，继续使用同一份清单与 GT | `model_id`、`model_path` | 同一评测任务和指标可沿用原配置 |
| 更换已准备好的数据集 | `input.manifest` | `benchmark`、`ground_truth` |
| 保留各次运行结果 | `output.predictions` | `predictions` 指向相同文件，`output` 指向新的指标文件 |

例如切换至 `facebook/sam2-hiera-tiny` 和 DAVIS-2017，先按[数据准备说明](src/evaluation/mask-generation/benchmarks/README.md) 生成视频清单。将模型路径改为 `models/facebook__sam2-hiera-tiny/weight`，将清单和标注分别指向 `outputs/prepared/DAVIS-2017/` 下的 `requests.jsonl` 和 `ground_truth.jsonl`，将 `benchmark` 改为 `DAVIS-2017`，再执行第 3 和第 5 步的命令。

默认输出路径与分类示例相同，重复运行会覆盖上次的预测和指标。下表列出已验证的组合，供选择模型和数据集时参考。

| 模型 ID | 验证用数据集 | 谱系 |
| --- | --- | --- |
| [OpenIXCLab/SeC-4B](registry/mask-generation/OpenIXCLab--SeC-4B/model.json) | `SeCVOS` | `video_object_segmentation` |
| [Xenova/slimsam-77-uniform](registry/mask-generation/Xenova--slimsam-77-uniform/model.json) | `SA-1B-val` | `prompted_image_segmentation` |
| [Zigeng/SlimSAM-uniform-77](registry/mask-generation/Zigeng--SlimSAM-uniform-77/model.json) | `SA-1B-val` | `prompted_image_segmentation` |
| [facebook/sam-vit-base](registry/mask-generation/facebook--sam-vit-base/model.json) | `COCO-2017` | `prompted_image_segmentation` |
| [facebook/sam-vit-huge](registry/mask-generation/facebook--sam-vit-huge/model.json) | `COCO-2017` | `prompted_image_segmentation` |
| [facebook/sam-vit-large](registry/mask-generation/facebook--sam-vit-large/model.json) | `COCO-2017` | `prompted_image_segmentation` |
| [facebook/sam2-hiera-large](registry/mask-generation/facebook--sam2-hiera-large/model.json) | `DAVIS-2017` | `video_object_segmentation` |
| [facebook/sam2-hiera-tiny](registry/mask-generation/facebook--sam2-hiera-tiny/model.json) | `DAVIS-2017` | `video_object_segmentation` |
| [facebook/sam2.1-hiera-large](registry/mask-generation/facebook--sam2.1-hiera-large/model.json) | `DAVIS-2017` | `video_object_segmentation` |
| [facebook/sam3](registry/mask-generation/facebook--sam3/model.json) | `SACo-Gold` | `text_guided_segmentation` |
| [facebook/sam3.1](registry/mask-generation/facebook--sam3.1/model.json) | `DAVIS-2017` | `video_object_segmentation` |
| [finegrain/finegrain-box-segmenter](registry/mask-generation/finegrain--finegrain-box-segmenter/model.json) | `finegrain-product-masks-lite` | `prompted_image_segmentation` |
| [onnx-community/sam3-tracker-ONNX](registry/mask-generation/onnx-community--sam3-tracker-ONNX/model.json) | `COCO-2017` | `prompted_image_segmentation` |
| [tiiuae/Falcon-Perception](registry/mask-generation/tiiuae--Falcon-Perception/model.json) | `PBench` | `text_guided_segmentation` |
| [wanglab/medsam-vit-base](registry/mask-generation/wanglab--medsam-vit-base/model.json) | `FLARE22Train` | `prompted_image_segmentation` |
| [yonigozlan/EdgeTAM-hf](registry/mask-generation/yonigozlan--EdgeTAM-hf/model.json) | `DAVIS-2017` | `video_object_segmentation` |

### 结果文件

| 默认文件位置 | 内容 |
| --- | --- |
| `outputs/prepared/<数据集>/requests.jsonl` | 输入和提示 |
| `outputs/prepared/<数据集>/ground_truth.jsonl` | 标准标注 |
| `outputs/prepared/<数据集>/preparation.json` | 数据集、请求数、评测记录数和样本范围 |
| `outputs/predictions.jsonl` | 按样本保存的掩码预测 |
| `outputs/metrics.json` | mIoU、分组数、预测和标注记录数 |
| `outputs/execution.json` | 设备、模型配置、加载时间、推理时间、吞吐量和显存 |
| `outputs/inference_time.json` | 前向耗时、每条预测的平均前向耗时和吞吐量 |
| `outputs/runtime/<模型键>/` | 各模型独立的中间文件、Node 依赖链接和原生计时记录 |

[评测器](src/evaluation/mask-generation/evaluator.py) 先对齐样本，再调用 [指标实现](src/evaluation/mask-generation/metrics.py)。二值掩码计算交并比，两个空掩码得 1。文本提示生成的实例集合按最大 IoU 一对一匹配，未匹配实例得 0。视频先按对象平均有效帧得分，SACo-Gold 先按子集平均，MedSAM 按每个病例的每个器官计算三维 IoU。

`forward_seconds` 统计模型前向执行时间。`inference_wall_seconds` 还包括输入读取、预处理和结果写出。平均前向耗时按预测记录数计算。视频中每个对象的每个评测帧算一条记录，医学体积中每个病例的每个器官算一条记录。

## Project Development and Maintenance

### 模型配置与推理谱系

[模型注册表](registry/model_registry.json) 将 `model_id` 映射到 `task`、`lineage` 和 `recipe`。[任务推理流程](src/pipeline/mask-generation.py) 负责分批读取请求、调用谱系并保存结果。[谱系注册表](src/registry.py) 将掩码谱系映射到以下实现目录。

| 谱系 | 实现目录 |
| --- | --- |
| `prompted_image_segmentation` | [direct_score_classification](src/lineages/mask-generation/direct_score_classification/) |
| `text_guided_segmentation` | [dual_branch_feature_fusion](src/lineages/mask-generation/dual_branch_feature_fusion/) |
| `video_object_segmentation` | [shared_encoder_multi_head](src/lineages/mask-generation/shared_encoder_multi_head/) |

每个模型在 `registry/mask-generation/<模型键>/model.json` 中定义五个字段。以 [SAM-ViT-Base 配置](registry/mask-generation/facebook--sam-vit-base/model.json) 为例。

| 字段 | 用途 |
| --- | --- |
| `checkpoint` | 权重格式、文件、分片索引或 ONNX 外部数据 |
| `network` | 后端类型、网络结构和构建参数 |
| `preprocess` | 图片或视频处理步骤、提示种类和参数 |
| `forward` | 前向输入、候选掩码和视频传播选项。批大小优先取 `runtime.batch_size`，其次取 `forward.batch_size`，缺省为 1。 |
| `postprocess` | 候选选择、尺寸恢复、阈值、实例去重和 RLE 编码 |

各后端按原生实现的顺序处理这些步骤。部分参数用于记录或核对原生库的固定行为，例如 SAM2 的网络 YAML、视频帧归一化和 Finegrain 裁剪后的缩放。调整固定行为时需同步适配原生实现。SAM3 使用逐查询的 `Sam3Processor` 路径，与旧版 SACo-Gold 完整基准的批量入口不同。

