# GPU 图像分割推理与评测

本项目包含 70 个分割模型，提供 27 个数据集的标注转换器。模型通过 7 个谱系的 pipeline 推理，包括语义分割、实例与全景分割、前景分割、提示分割、体数据分割、时序分割和遥感分割。现有完整评测汇总覆盖 25 个数据集。

模型、数据划分和输出路径由配置指定。预测和标注（GT）各使用一份 JSONL 索引，掩码以 JSON 保存。像素掩码使用压缩数组，二维、三维和时序数据分别用 `YX`、`ZYX` 和 `TYX` 标识轴顺序。实例掩码使用 COCO RLE，全景掩码还包含分区 ID、分区信息和实例列表。

## 项目结构

```text
segmentation_task_qiuchuangxin/
├── run_inference.py                    推理入口
├── evaluate.py                         评测入口
├── configs/
│   ├── inference.json                  单模型推理配置
│   └── evaluation.json                 单模型评测配置
├── registry/
│   ├── model_registry.json             模型注册表，包括模型 ID 对应的任务、谱系和 recipe 路径
│   └── segmentation/<模型名>/model.json  每个模型具体网络、预处理和推理步骤
├── model/
│   └── <模型名>/
│       ├── weights/                    本地模型权重
│       └── result/
│           └── <评测划分>/              该模型的运行目录
│               ├── predictions.jsonl   推理生成的预测索引
│               ├── masks/              预测掩码 JSON
│               ├── ground_truth.jsonl  从数据集生成的标注索引
│               ├── ground_truth_masks/ 标注掩码 JSON
│               └── results.json        评测生成的指标
├── environment/                        环境归档及激活脚本
└── src/
    ├── config.py                        读取 JSON 配置并解析项目路径
    ├── registry.py                      查询模型注册项并创建谱系
    ├── data/
    │   └── image_folder.py              枚举和读取图片，生成相对路径样本 ID
    ├── pipeline/
    │   └── segmentation.py              分批推理并保存预测
    ├── lineages/
    │   └── segmentation/
    │       ├── components/             分割任务共用的加载与推理组件
    │       │   ├── dataset.py          读取数据集清单和 ZIP，规范化样本 ID
    │       │   └── masks.py            编解码掩码，保存 JSON 和 JSONL
    │       ├── contracts.py             谱系绑定的推理阶段
    │       └── <谱系>/pipeline.py       组织该类模型的推理流程
    ├── runtime/
    │   └── <backend>_backend.py        Torch、ONNX Runtime 和 TensorFlow
    └── evaluation/
        ├── registry.py                  按任务选择评测器
        └── segmentation/
            ├── benchmarks/
            │   ├── <数据集>.py         从该数据集生成标准标注
            │   └── README.md            标注转换用法
            ├── ground_truth.py          写出统一的标注 JSONL
            ├── evaluator.py             按 sample_id 配对预测和标注
            ├── metrics.py               计算像素 IoU 和 mIoU
            ├── region_ap.py             区域 Mask AP、AP50 和 AP75
            └── instance_ap.py           COCO 实例 Mask AP、AP50 和 AP75
```

- 推理入口按模型 ID 从注册表加载 recipe。任务层负责读图、分批和保存结果。谱系各自定义模型的加载、前向和后处理流程。
- 推理和标注转换分别生成预测与 GT。`predictions.mask` 和 `target.mask` 都指向相对于各自 JSONL 所在目录的掩码文件。
- 评测入口读取两份 JSONL，按 `sample_id` 配对并将指标写入评测配置的 `output` 路径。

## 分割推理/评测流程

### 1. 设置环境

在项目根目录的 Bash 终端选择下面对应的命令。脚本首次运行时会从 `environment/segmentation-venvs.tar.gz` 恢复虚拟环境，`eval` 会在当前终端执行脚本输出的激活命令。默认安装目录为 `/opt/segmentation-env`，可通过 `--install-dir` 指定当前用户可写的目录。 [主环境依赖](environment/requirements-main.txt) · [兼容环境依赖](environment/requirements-tensorflow.txt)

```bash
# 主环境，用于 Torch、ONNX Runtime 推理和评测
eval "$(python3.10 environment/activate_env.py)"

# TensorFlow 模型推理
eval "$(python3.10 environment/activate_env.py venv_tf)"
```

TensorFlow 模型推理完成后，评测时切回主环境。OneFormer DiNAT 从主环境启动，并从相邻的 `venv_tf` 读取兼容版本的 NATTEN 和 Transformers。

### 2. 填写推理配置

根据本次推理的模型和数据，编辑项目根目录下的 `configs/inference.json`。配置中填写具体模型的 `model_id`，将 `model_path` 指向对应的 `model/<模型名>/`，在 `runtime` 填写后端、设备和批大小，再用 `output.predictions` 指定预测索引路径。附带的 SegFormer-B0 配置将结果写到该模型的 `result/cityscapes-val/` 目录。配置中的相对路径以项目根目录为准。 [推理配置](configs/inference.json)

普通图像目录填 `input.image_dir`，ZIP 图像集填 `input.image_archive`。按数据集清单选择固定划分时，填写 `input.dataset`、`input.dataset_root` 和 `input.split`。

### 3. 运行推理

```bash
python run_inference.py --config configs/inference.json
```

推理将预测索引写到 `output.predictions`。索引命名为 `predictions.jsonl` 时，JSON 预测掩码按样本名保存在同级的 `masks/` 目录，例如 `masks/frankfurt/xxx_leftImg8bit.json`。

### 4. 填写评测配置

编辑 `configs/evaluation.json`，填写与本次推理一致的 `model_id` 和 `predictions`，再填入 `task`、`benchmark`、同一数据划分的 `ground_truth`、`metrics` 和指标输出路径 `output`。 [评测配置](configs/evaluation.json)

已有标准标注索引时，将其路径填入 `ground_truth`。如果索引尚未生成，可配置 `ground_truth_source`，由评测器在评分前调用对应数据集的转换器生成标注索引和掩码。也可以先单独转换标注，再运行评测。 [标注转换说明](src/evaluation/segmentation/benchmarks/README.md)

### 5. 运行评测

```bash
python evaluate.py --config configs/evaluation.json
```

评测器按 `sample_id` 配对预测与标注，默认要求两份清单包含相同的样本。用 `--max-images` 做小样本推理并沿用完整标注时，可在评测配置顶层添加 `"allow_partial": true`。结果中的 `coverage` 记录实际覆盖量。

`configs/evaluation.json` 的 `metrics` 列表指定要报告的指标。多类语义分割可用 `mIoU`，二值前景分割可用 `IoU`。Cityscapes 示例中的 `Mask AP@[.50:.95]`、`AP50` 和 `AP75` 按类别区域计算，每张图的同类像素合成一个区域。实例分割的同名指标按各个 COCO 实例掩码计算。可以用结果中的 `mask_ap_protocol` 确认计算口径。

## 接入模型

注册模型时，在 `registry/model_registry.json` 指定任务、谱系和 recipe 路径。recipe 中的 `checkpoint`、`network`、`preprocess`、`forward` 和 `postprocess` 分别指定权重、网络构建、预处理、前向入参和后处理顺序。将 `model_path` 填为 `model/<模型名>/` 时，recipe 中的权重路径以该目录为基准。SegFormer 的网络结构、类别映射和预处理参数直接声明在 `model.json` 中。 [SegFormer-B0 recipe](registry/segmentation/nvidia__segformer-b0-finetuned-cityscapes-1024-1024/model.json)

加载或后处理有差异时，在 `src/lineages/segmentation/components/` 中补对应组件。需要调整推理步骤的组织方式时，再增加谱系。可通过 `src.registry.build_lineage()` 创建谱系。支持 `predict_batch()` 的谱系可以直接推理内存中的 RGB 图片，提示分割、体数据、时序和遥感谱系通过 `predict_samples()` 接收带有相应元数据的样本。设备放置和推理上下文由 `src/runtime/` 管理。

## 使用自有数据集推理与评分

从项目根目录操作。根据自有数据的输入类型和标注类别，在注册表中选择匹配的模型及其本地权重。下面以 `Xenova/modnet` 对自有照片进行人像前景分割为例。 [模型注册表](registry/model_registry.json)

### 1. 设置环境并准备数据

```bash
eval "$(python3.10 environment/activate_env.py)"
```

将待推理图片放在 `../../dataset/MyPortrait/images/`。若要按本示例评分，将对应的灰度 alpha 标注以 `.jpg` 格式放在 `../../dataset/MyPortrait/alpha/`。例如 `images/portrait_001.jpg` 对应 `alpha/portrait_001.jpg`，二者尺寸一致。两份配置中的相对路径以项目根目录为准。

### 2. 填写推理配置并生成预测

将下面的内容填入 `configs/inference.json`，按实际情况调整输入和输出路径。

```json
{
  "model_id": "Xenova/modnet",
  "model_path": "model/Xenova__modnet",
  "input": {
    "image_dir": "../../dataset/MyPortrait/images",
    "recursive": false
  },
  "runtime": {
    "backend": "onnx",
    "device": "cpu",
    "batch_size": 1
  },
  "output": {
    "predictions": "model/Xenova__modnet/result/my_portraits/predictions.jsonl"
  }
}
```

```bash
python run_inference.py --config configs/inference.json
```

预测索引写入 `output.predictions`，每张图的 JSON 掩码写入同目录下的 `masks/`。ZIP 图像集可改填 `input.image_archive`。提示分割、体数据、时序和多波段遥感模型需要按各自的输入协议准备数据，并通过 `input.dataset`、`input.dataset_root` 和 `input.split` 选择数据集清单。 [数据集输入协议](src/lineages/segmentation/components/dataset.py)

### 3. 填写评测配置并评分

将下面的内容填入 `configs/evaluation.json`。示例中的 `ppm100` 表示复用 PPM-100 的灰度 alpha 转换规则。若 `ground_truth` 指向的索引尚未生成，评测器会从 `ground_truth_source.labels_dir` 读取标注，用阈值 `0.5` 生成二值 GT。

```json
{
  "model_id": "Xenova/modnet",
  "task": "segmentation",
  "benchmark": "ppm100",
  "predictions": "model/Xenova__modnet/result/my_portraits/predictions.jsonl",
  "ground_truth": "model/Xenova__modnet/result/my_portraits/ground_truth.jsonl",
  "ground_truth_source": {
    "labels_dir": "../../dataset/MyPortrait/alpha",
    "threshold": 0.5
  },
  "metrics": ["IoU"],
  "output": "model/Xenova__modnet/result/my_portraits/results.json"
}
```

```bash
python evaluate.py --config configs/evaluation.json
```

在 `results.json` 中查看指标和 `coverage`。`coverage.scored_samples` 是实际参与评分的样本数。

已有标准 GT 时，将 `ground_truth` 指向自己的 JSONL 标注索引。每条记录的 `sample_id` 应与预测一致，`target.mask` 填相对于标注索引的 JSON 掩码路径。像素掩码的尺寸和类别编号应与模型输出对齐。二值前景分割可用 `IoU`，多类语义分割可用 `mIoU`，实例分割可用 `Mask AP@[.50:.95]`、`AP50` 和 `AP75`。对于其他原始标注格式，先按对应的 benchmark 转换规则生成项目所需的 GT。 [标注格式与转换说明](src/evaluation/segmentation/benchmarks/README.md)
