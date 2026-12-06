# GPU 图像分割推理与评测

本项目把图像分割模型的运行流程组织为可复用的任务、谱系和组件，供不同 GPU 环境接入同一套推理入口。首版注册 SegFormer-B0，使用本地权重和 Cityscapes 验证集。模型和数据路径在配置中指定，设备操作由运行时后端处理。

## 项目结构

```text
gpu_arc_segmentation_standardized/
├── run_inference.py                    推理入口
├── evaluate.py                         评测入口
├── configs/
│   ├── inference.json                  模型目录、图片目录、设备和预测输出
│   └── evaluation.json                 评测数据集、预测、标注和指标
├── registry/
│   └── models.json                      模型 ID 对应的任务、谱系、组件和加载选项
├── model/
│   └── <模型名>/
│       ├── README.md                    模型文件和运行说明
│       ├── config.json                  模型结构和类别映射
│       ├── preprocessor_config.json     图像预处理参数
│       ├── weights/                     本地模型权重
│       └── result/
│           └── cityscapes-val/           SegFormer-B0 的默认运行目录
│               ├── predictions.jsonl    推理生成的预测索引
│               ├── masks/               推理生成的像素类别 PNG
│               ├── ground_truth.jsonl   从数据集生成的标注索引
│               └── results.json         评测生成的指标
├── environment/                         项目 venv 所在位置
├── tests/                               推理、评测和目录迁移的测试
└── src/
    ├── config.py                        读取 JSON 配置并解析项目路径
    ├── registry.py                      查询模型注册项并创建谱系
    ├── data/
    │   └── image_folder.py              枚举和读取图片，生成 sample_id
    ├── pipeline/
    │   └── segmentation.py              分批推理并保存预测
    ├── lineages/
    │   └── segmentation/
    │       └── semantic_segmentation/
    │           ├── pipeline.py          组织加载、预处理、前向和后处理
    │           ├── contracts.py         定义四类组件的调用接口
    │           └── components/          各步骤的实现和组件注册表
    ├── runtime/
    │   └── torch_backend.py             模型和张量的设备放置、推理上下文
    └── evaluation/
        ├── registry.py                  按任务选择评测器
        └── segmentation/
            ├── benchmarks/
            │   ├── cityscapes.py        从 Cityscapes 原始掩码生成标注索引
            │   └── README.md            标注转换用法
            ├── ground_truth.py          写出统一的标注 JSONL
            ├── evaluator.py             按 sample_id 配对预测和标注
            ├── metrics.py               计算像素 IoU 和 mIoU
            └── region_ap.py              计算区域 Mask AP、AP50 和 AP75
```

- 推理入口读取配置和模型注册表。任务层负责读取图片、分批和保存结果。谱系调用四个组件，把一批图片转换成像素类别掩码。
- 标注转换从外部数据集读取掩码路径，单独生成 `ground_truth.jsonl`。索引中的路径相对于该 JSONL 所在目录。
- 评测入口读取 `predictions.jsonl` 和 `ground_truth.jsonl`，按 `sample_id` 配对两份掩码，再将指标写入 `results.json`。

## 运行环境

以下命令从本项目根目录执行。首次部署时，先用服务器上的 Python 3.10 创建 venv，再从指定归档恢复项目依赖。

```bash
python3.10 -m venv --without-pip environment/venv
SEGMENTATION_ARCHIVE=../qiuchuangxin/environment/segmentation-venvs.tar.gz
tar -xzf "$SEGMENTATION_ARCHIVE" -C environment \
  venv/lib/python3.10/site-packages
```

迁移后，在新服务器上执行上述命令，并将 `SEGMENTATION_ARCHIVE` 设为归档在该服务器上的位置。每次打开新终端时，先激活环境，再运行后续命令。

```bash
source environment/venv/bin/activate
```

归档中的核心版本包括 PyTorch 2.6.0+cu124、Transformers 5.15.1、NumPy 1.26.4、Pillow 12.3.0、cityscapesScripts 2.2.4 和 pycocotools 2.0.11。

## 推理

```bash
python run_inference.py --config configs/inference.json \
  --model-path model/nvidia__segformer-b0-finetuned-cityscapes-1024-1024
```

省略 `--model-path` 时，使用配置文件中的 `model_path`。传入相对路径时，以项目根目录为基准。

SegFormer-B0 的权重位于 `model/nvidia__segformer-b0-finetuned-cityscapes-1024-1024/weights/`。推理读取 Cityscapes `leftImg8bit/val` 图像。运行时默认使用 `cuda:0`，可以传入 `--device cpu` 切换设备。默认运行目录是该模型的 `result/cityscapes-val/`，其中保存预测 JSONL、标注 JSONL、预测掩码和评测指标。复跑时可用 `--output` 在该模型的 `result/` 下指定新的运行子目录。 [SegFormer-B0 模型说明](model/nvidia__segformer-b0-finetuned-cityscapes-1024-1024/README.md)

每张图保存一张原始尺寸的类别 ID PNG。预测行中的 `sample_id` 来自图片相对路径，去掉文件扩展名。掩码路径相对于所在的 JSONL。

```json
{"sample_id":"frankfurt/frankfurt_000000_000294_leftImg8bit","model_id":"nvidia/segformer-b0-finetuned-cityscapes-1024-1024","predictions":{"mask":"masks/frankfurt/frankfurt_000000_000294_leftImg8bit.png"}}
```

## 准备标注

Cityscapes 是 Cordts 等人在 CVPR 2016 发布的城市街景基准。使用全部 500 张精细标注验证图像，与该模型的 19 类街景语义分割任务对应。数据集从外部目录读取，转换器为现有 `*_gtFine_labelIds.png` 生成索引。预测可在转换标注之前或之后独立运行。 [Cityscapes 官方基准](https://www.cityscapes-dataset.com/benchmarks/)

```bash
python -m src.evaluation.segmentation.benchmarks.cityscapes \
  --labels-dir ../../dataset/Cityscapes/gtFine_trainvaltest/gtFine/val \
  --output model/nvidia__segformer-b0-finetuned-cityscapes-1024-1024/result/cityscapes-val/ground_truth.jsonl
```

标注行同样使用 `sample_id`，掩码路径相对于标注 JSONL。完整格式见 [标注样例]
(model/nvidia__segformer-b0-finetuned-cityscapes-1024-1024/result/cityscapes-val/ground_truth.jsonl)。

## 评测

```bash
python evaluate.py --config configs/evaluation.json
```

评测器按 `sample_id` 配对两个 JSONL。默认要求完整覆盖。检查少量图片时，推理可用 `--max-images`，评测可用 `--allow-partial`，指标结果会给出实际覆盖量。

`configs/evaluation.json` 的 `metrics` 列表指定要报告的指标。Cityscapes 配置使用 `mIoU`、`Mask AP@[.50:.95]`、`AP50` 和 `AP75`。二值前景 IoU 的指标名是 `IoU`。

- Cityscapes 使用官方标签表把标注 ID 映射到模型的训练 ID，忽略未参与评测的像素，在全数据集上累计混淆矩阵后报告 mIoU 和各类别 IoU。
- 二值掩码可使用 `benchmark: "binary"`，配合同样格式的预测与标注 JSONL。两份掩码用 `0` 表示背景、`1` 表示前景，标注可用 `255` 表示忽略像素。主指标是前景交集除以前景并集。
- 区域 Mask AP、AP50、AP75 沿用旧项目口径。每图每类合并为一个掩码，预测区域的分数固定为 1，按 `sample_id` 固定同分排序，再交给 `COCOeval(iouType="segm")`。区域 AP 反映掩码重叠匹配，同分区域的排列可能影响结果。二值任务只纳入前景区域。指标以 0 到 1 的比例报告，无有效并集或无可评测区域时对应值为 `null`。

## 迁移到新服务器

复制项目目录时一并带上 `model/`。配置中的相对路径以项目根目录为基准。若 Cityscapes 在新服务器上的目录布局不同，修改 `configs/inference.json` 的 `input.image_dir`，并用对应的 `--labels-dir` 重新生成标注索引。预测和标注 JSONL 中的掩码路径均以各自的索引文件为基准。

## 接入模型与验证

接入新模型时，将 `model_path` 设为 `model/<模型名>`，把模型和预处理配置放在该目录下，把权重放到其 `weights/`，运行结果配置到对应的 `result/`。对于输入输出与现有组件匹配的语义模型，可在 `registry/models.json` 注册。模型的加载和后处理差异放在对应谱系的 `components/`。应用可调用 `src.registry.build_lineage()` 创建谱系，再用 `predict_batch()` 推理内存中的 RGB 图片。GPU 适配集中在 `src/runtime/`，其中 PyTorch 后端使用目标环境提供的设备。

```bash
python -m pytest -q
```

项目附带质量标准中的 Ruff 配置、pre-commit 钩子与 GitHub Actions 检查配置。
