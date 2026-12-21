# GPU 图像分割推理与评测

项目支持 [70 个分割模型](registry/model_registry.json) 和 [27 个数据集的标注转换](src/evaluation/segmentation/benchmarks/README.md)。所有模型共用加载、预处理、前向推理和后处理四个阶段，具体操作由各模型的 `model.json` 指定。

| 谱系 | 模型数 | 输入 | 示例 |
| --- | ---: | --- | --- |
| `image_2d` | 67 | 二维图像或多波段栅格，可带文本或框提示 | [SegFormer-B0](registry/segmentation/nvidia__segformer-b0-finetuned-cityscapes-1024-1024/model.json)、[CLIPSeg](registry/segmentation/CIDAS__clipseg-rd64-refined/model.json) |
| `volume_3d` | 2 | 三维体数据 | [NV-Segment-CT](registry/segmentation/nvidia__NV-Segment-CT/model.json) |
| `video` | 1 | 视频帧和首帧提示掩码 | [MedSAM2](registry/segmentation/wanglab__MedSAM2/model.json) |

## 推理与评测

默认示例使用 SegFormer-B0 和 Cityscapes 验证集。使用自己的图片时，参考[人像分割示例](#自有数据集示例)。**只做推理时，无需准备标注或运行评测。**

### 1. 设置环境

在项目根目录执行命令，配置中的相对路径以此为准。已有环境可直接激活。若使用 AOSS 环境包，首次使用时按实际挂载路径解压。

```bash
cd '/mnt/aoss/model inference for GPU adaptation/segmentation/segmentation_task_qiuchuangxin'
mkdir -p /opt/segmentation-env
tar -xzf environment/segmentation-venvs.tar.gz -C /opt/segmentation-env
```

| 用途 | 激活命令 |
| --- | --- |
| [常规模型推理与评测](environment/requirements-main.txt) | `source /opt/segmentation-env/venv/bin/activate` |
| [TensorFlow 模型推理](environment/requirements-tensorflow.txt) | `source /opt/segmentation-env/venv_tf/bin/activate` |

TensorFlow 模型包括 `Narsil/pet-segmentation`、`keras-io/semantic-segmentation` 和 `SerdarHelli/Segmentation-of-Teeth-in-Panoramic-X-ray-Image-Using-U-Net`。使用 `venv_tf` 时也需安装框架共用的 PyTorch、torchvision 和 cityscapesScripts 等依赖。

### 2. 配置并运行推理

编辑 [configs/inference.json](configs/inference.json)，核对以下字段。

| 字段 | 设置 |
| --- | --- |
| `model_id`、`model_path` | 填写注册表中的模型 ID 和包含 `weights/` 的模型目录，例如 `Xenova/modnet` 和 `model/Xenova__modnet` |
| `input` | 图片目录用 `image_dir`，遍历子目录加 `"recursive": true`。ZIP 用 `image_archive`，自定义 JSONL 清单用 `manifest`，固定数据划分用 `dataset_root`、`dataset` 和 `split` |
| `runtime` | `backend` 设为 `auto`，按模型选择 PyTorch、ONNX Runtime 或 TensorFlow。`device` 指定设备，`batch_size` 指定每批样本数 |
| `output.predictions` | 预测索引路径，建议命名为 `predictions.jsonl` |

```bash
python run_inference.py --config configs/inference.json
```

默认配置将预测索引和 `masks/` 写入模型的 `result/cityscapes-val/` 目录。图片目录和 ZIP 输入保留相对路径，只去掉最后一个扩展名生成 `sample_id`。例如 `frankfurt/a.jpg` 对应 `masks/frankfurt/a.png`。

取值在 0 至 65535 范围内的二维整数或布尔掩码保存为 PNG，其余保存为 NPY。

### 3. 配置并运行评测

编辑 [configs/evaluation.json](configs/evaluation.json)，设置 `task` 为 `segmentation`，`benchmark` 为数据集名称。沿用推理时的 `model_id`，将 `predictions` 指向推理生成的索引。

- `ground_truth` 指向标注索引。若索引不存在，填写 `ground_truth_source`，由评测器[转换原始标注](src/evaluation/segmentation/benchmarks/README.md)。
- `metrics` 可选 `IoU`（指定前景类别的交并比）和 `mIoU`（并集非空的各类别 IoU 的平均值）。实例分割先合并同类实例，全景分割按像素类别评测。
- 预测和标注按 `sample_id` 配对，掩码尺寸、轴顺序和类别编号须一致。`predictions.mask` 和 `target.mask` 分别相对于各自的索引目录解析。

```bash
python evaluate.py --config configs/evaluation.json
```

在 `output` 指定的 `results.json` 中查看总体指标（`metrics`）、各类别 IoU（`per_class_iou`）和样本覆盖情况（`coverage`）。

## 自有数据集示例

以 [Xenova/modnet](registry/segmentation/Xenova__modnet/model.json) 为例，将照片放在 `../../dataset/MyPortrait/images/`。如需评测，将同名、同尺寸的灰度标注放在 `../../dataset/MyPortrait/alpha/`。例如 `images/portrait_001.jpg` 对应 `alpha/portrait_001.jpg`。

将以下配置分别保存到对应文件，然后运行上面的[推理](#2-配置并运行推理)和[评测](#3-配置并运行评测)命令。

**`configs/inference.json`**

```json
{
  "model_id": "Xenova/modnet",
  "model_path": "model/Xenova__modnet",
  "input": {"image_dir": "../../dataset/MyPortrait/images", "recursive": false},
  "runtime": {"backend": "auto", "device": "cuda:0", "batch_size": 1},
  "output": {"predictions": "model/Xenova__modnet/result/my_portraits/predictions.jsonl"}
}
```

**`configs/evaluation.json`**

`ppm100` 转换器读取标注目录顶层的 `*.jpg`，将灰度值除以 255 后，大于或等于 `0.5` 的像素记为前景。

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

## 项目结构与模型接入

```text
├── run_inference.py                   推理入口
├── evaluate.py                        评测入口
├── configs/                           运行配置
├── registry/                          模型注册表和各模型的 model.json
├── model/<模型目录>/                  weights/ 存放模型资源，result/ 存放输出
├── environment/                       环境依赖清单
└── src/
    ├── data/image_folder.py           图片读取与样本 ID 生成
    ├── pipeline/segmentation.py       输入分批与推理流程调度
    ├── lineages/segmentation/         三个谱系、共用流程及 components/
    ├── runtime/                       推理后端与设备管理
    └── evaluation/segmentation/       标注转换与指标计算
```

1. 将权重和配套资源放入 `model/<模型目录>/weights/`。
2. 在[模型注册表](registry/model_registry.json)中新增模型 ID，设置 `task` 为 `segmentation`，按输入选择 `lineage`，将 `recipe` 设为相对于 `registry/` 的 `segmentation/<模型目录>/model.json`。
3. 参考相近模型的 `model.json` 配置下列四个阶段。预处理和后处理按顺序执行，用 `type` 选择操作、`kwargs` 传参，设置 `"enabled": false` 可跳过该步骤。

| 配置字段 | 作用 | 共用组件 |
| --- | --- | --- |
| `checkpoint`、`network` | 加载权重、构建网络。`checkpoint.file` 相对于 `model_path` 解析 | [loaders.py](src/lineages/segmentation/components/loaders.py) |
| `preprocess` | 读取样本、转换颜色、缩放、归一化、处理提示及组批 | [preprocessors.py](src/lineages/segmentation/components/preprocessors.py) |
| `forward` | 选择后端和推理策略，支持 `direct`、`sliding_window`、`stateful` | [predictors.py](src/lineages/segmentation/components/predictors.py) |
| `postprocess` | 解码输出、还原尺寸、读写掩码和 JSONL 索引 | [postprocessors.py](src/lineages/segmentation/components/postprocessors.py) |

ONNX 模型的 `forward.backend` 使用 `onnx`，`select_output.kwargs.field` 填写图输出名。指定 `cuda:0` 或 `maca:0` 时，默认要求所有节点在指定后端运行。仅对需要 CPU 算子的模型（如 MODNet），在 `network.kwargs` 中设置 `"allow_cpu_nodes": true`。指定的加速器不可用时仍会报错。
