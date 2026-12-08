# 掩码生成统一推理与评测

本项目接入 `掩码任务指标汇总.xlsx` 中的 16 个掩码生成模型，使用各自原有权重、预处理、提示类型和数据集。文件按分类项目的配置、注册表、任务流水线、谱系组件、运行后端和独立评测层组织。

## 目录与流程

```text
lirongfu/
├── README.md                            项目说明、环境激活与运行步骤
├── run_inference.py                     统一推理入口
├── evaluate.py                          统一评测入口，调用任务原有评测器
├── configs/
│   ├── inference.json                   默认单模型推理配置
│   └── evaluation.json                  默认单模型评测配置
├── environment/
│   ├── activate_env.py                  安装并激活项目环境
│   ├── mask-generation-venvs.tar.gz     环境归档，运行前放入此处
│   ├── requirements-main.txt            统一环境依赖版本
│   └── model_environment.csv            模型与环境清单
├── models/
│   └── <模型键>/                         16 个模型各自的本地资源目录
│       ├── weight/                      模型权重及模型配置
│       ├── _forward_native.py            模型原生前向适配
│       ├── inference.mjs                需要 Node.js 的模型前向入口
│       ├── README.md                     原模型说明
│       └── migration.json                模型资源迁移记录
├── registry/
│   ├── model_registry.json              模型 ID、任务、谱系和 recipe 索引
│   └── mask_generation/
│       └── <模型键>/model.json           单模型权重、数据集与组件配置
└── src/
    ├── __init__.py
    ├── config.py                        配置读取与项目相对路径解析
    ├── registry.py                      模型注册表加载和谱系构建
    ├── data/
    │   ├── __init__.py
    │   └── requests.py                  图像、视频及提示请求读取
    ├── pipeline/
    │   ├── __init__.py
    │   └── mask_generation.py            任务级推理与结果写出
    ├── runtime/
    │   ├── __init__.py
    │   └── torch_backend.py              Torch 与 CUDA 运行时
    ├── lineages/
    │   └── mask_generation/
    │       ├── components/               各谱系共用的组件契约、注册表和组件
    │       ├── pipeline.py               谱系组件的统一执行流程
    │       ├── prompted_image_segmentation/
    │       │   ├── pipeline.py
    │       │   └── components/           图像提示模型的加载、预处理、预测和后处理
    │       ├── text_guided_segmentation/
    │       │   ├── pipeline.py
    │       │   └── components/           文本提示模型的加载、预处理、预测和后处理
    │       └── video_object_segmentation/
    │           ├── pipeline.py
    │           └── components/           视频对象模型的加载、预处理、预测和后处理
    └── evaluation/
        ├── __init__.py
        ├── registry.py                   任务评测器注册入口
        └── mask_generation/
            ├── __init__.py
            ├── evaluator.py              预测与 GT 对齐及原评测器适配
            ├── metrics.py                掩码指标和分组汇总
            ├── ground_truth.example.jsonl GT 清单格式示例
            └── benchmarks/
                ├── __init__.py
                └── mask_benchmarks.py    16 个模型对应基准数据转换入口
```

`registry/model_registry.json` 保存模型 ID、任务、谱系和 recipe 路径。每个模型的 `registry/mask_generation/<模型键>/model.json` 保存权重、数据集、backend 及加载器、预处理器、预测器和后处理器配置。谱系共用 `src/lineages/mask_generation/components/` 的组件注册入口和 `pipeline.py`，模型族目录保存具体实现。SAM、MedSAM、Finegrain 和 ONNX 进入图像提示谱系，SAM3 与 Falcon 进入文本提示谱系，SAM2、SAM3.1、SeC 和 EdgeTAM 进入视频对象谱系。

```text
原始数据集 → benchmark 转换 → requests.jsonl + ground_truth.jsonl
configs/inference.json + registry/model_registry.json + model recipe + requests.jsonl
  → run_inference.py → 任务流水线 → 谱系与模型组件
  → predictions.jsonl + execution.json + inference_time.json
configs/evaluation.json + ground_truth.jsonl + predictions.jsonl
  → lirongfu/evaluate.py → src/evaluation/mask_generation/
  → ../evaluate.py 中已有的 evaluate() → metrics.json
```

根目录 `mask-generation/evaluate.py` 提供原有 mIoU 计算。`lirongfu/evaluate.py` 提供与分类项目同形式的配置入口，负责标准化记录和样本对齐，然后调用根目录评测器。二值掩码采用 IoU，文本实例集合采用 Hungarian 匹配并惩罚未匹配掩码，视频按对象分组平均，SACo-Gold 按子集分组平均。

## 模型资源与数据

模型注册表保存 16 个模型 ID、谱系、组件、原生选项、权重目录和数据目录。权重包解包至 `models/<模型键>/weight/`，模型源码和运行依赖位于同一模型目录，各模型的架构源码、Node 依赖和原生推理配套资源与权重一同存放。解包时校验包内 SHA256。原始数据集位于 `mask-generation_local_legacy/Dataset/`。

模型名单、模型与数据集对应关系及历史指标以 `../../掩码任务指标汇总.xlsx` 为准。模型 recipe 中的 benchmark 配置与本地数据目录按该对应关系设置。

| 模型 ID | 数据集 | 谱系 |
| --- | --- | --- |
| `OpenIXCLab/SeC-4B` | `SeCVOS` | `video_object_segmentation` |
| `Xenova/slimsam-77-uniform` | `SA-1B-val` | `prompted_image_segmentation` |
| `Zigeng/SlimSAM-uniform-77` | `SA-1B-val` | `prompted_image_segmentation` |
| `facebook/sam-vit-base` | `COCO-2017` | `prompted_image_segmentation` |
| `facebook/sam-vit-huge` | `COCO-2017` | `prompted_image_segmentation` |
| `facebook/sam-vit-large` | `COCO-2017` | `prompted_image_segmentation` |
| `facebook/sam2-hiera-large` | `DAVIS-2017` | `video_object_segmentation` |
| `facebook/sam2-hiera-tiny` | `DAVIS-2017` | `video_object_segmentation` |
| `facebook/sam2.1-hiera-large` | `DAVIS-2017` | `video_object_segmentation` |
| `facebook/sam3` | `SACo-Gold` | `text_guided_segmentation` |
| `facebook/sam3.1` | `DAVIS-2017` | `video_object_segmentation` |
| `finegrain/finegrain-box-segmenter` | `finegrain-product-masks-lite` | `prompted_image_segmentation` |
| `onnx-community/sam3-tracker-ONNX` | `COCO-2017` | `prompted_image_segmentation` |
| `tiiuae/Falcon-Perception` | `PBench` | `text_guided_segmentation` |
| `wanglab/medsam-vit-base` | `FLARE22Train` | `prompted_image_segmentation` |
| `yonigozlan/EdgeTAM-hf` | `DAVIS-2017` | `video_object_segmentation` |

## 运行环境

所有模型使用统一环境。Python 依赖版本见 [`environment/requirements-main.txt`](environment/requirements-main.txt)，模型环境对应表见 [`environment/model_environment.csv`](environment/model_environment.csv)。环境压缩包由项目维护者放在 `environment/mask-generation-venvs.tar.gz`。

```bash
eval "$(python environment/activate_env.py)"
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4
export MASK_NODE_BINARY="$(command -v node)"
export TMPDIR=../../测试临时文件/掩码运行缓存/tmp
export XDG_CACHE_HOME=../../测试临时文件/掩码运行缓存/cache
export HF_HOME="$XDG_CACHE_HOME/huggingface"
export TORCH_HOME="$XDG_CACHE_HOME/torch"
export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
export TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/inductor"
export CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
mkdir -p "$TMPDIR" "$HF_HOME" "$TORCH_HOME" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$CUDA_CACHE_PATH"
```

在项目根目录执行环境激活命令。脚本读取项目内的环境压缩包，将环境解压到 `/opt/mask-generation-env`，完成环境修复后输出激活命令。ONNX 模型还需要 Node.js 20 或更新版本。ONNX 模型使用项目 recipe 指定的 ONNX Runtime 后端，Python 入口会为 Node 子进程加入当前环境中 NVIDIA CUDA 动态库目录。配置 `runtime.device` 使用 `cuda:0`。视频原生加载器使用 CUDA。GPU 执行环境需要具备 NVIDIA 设备访问权限。

## 准备本项目示例

默认模型为 `facebook/sam-vit-base`，使用 COCO-2017 中原项目的 LVIS 验证标注和内部点提示。在 `lirongfu` 下执行。

```bash
python -B -m src.evaluation.mask_generation.benchmarks.mask_benchmarks \
  --model-id facebook/sam-vit-base \
  --output outputs/facebook__sam-vit-base/prepared \
  --max-samples 2
python -B run_inference.py --config configs/inference.json
python -B evaluate.py --config configs/evaluation.json
```

准备器会创建输出目录。推理入口会创建预测文件的父目录，评测入口会创建指标文件的父目录。默认配置将结果放在 `lirongfu/outputs/facebook__sam-vit-base/`。本次验证通过临时配置将所有测试结果指向 `../../测试临时文件/掩码GPU验证/`。

全量准备时省略 `--max-samples` 和 `--max-frames`。前者对点提示、文本查询和 Finegrain 表示请求数，对视频表示视频数，对 MedSAM 表示病例数。`--max-frames` 限制视频帧数或 MedSAM 非空切片数，适用于连通测试。视频评测跳过每个对象标注范围的首尾帧，医学掩码按病例内器官三维体积汇总。完整 SACo-Gold 导出七个子集和三个标注者。

准备后的 `requests.jsonl` 仅包含图片、文本、点、框或视频初始化掩码等推理输入。GT 单独保存在 `ground_truth.jsonl`。点、框和初始掩码依照原基准提示协议生成。可自行编写同格式输入用于自己的图片和视频。

## 切换模型与数据

从 `registry/model_registry.json` 选择模型，再由 `recipe` 指向的模型配置提供谱系、组件和路径。运行时填写推理配置中的 `model_id`、`model_path`、`input.manifest`，并使用相应模型 ID 导出对应数据。评测配置中的 `benchmark`、`ground_truth`、`predictions`、`output` 设置为该次运行值。

```bash
python -B run_inference.py --config <本次推理配置.json>
python -B evaluate.py --config <本次评测配置.json>
```

入口支持 `--model-id` 与 `--model-path` 同时切换模型，`--input-manifest`、`--output` 和 `--max-samples` 可覆盖本次运行参数。`runtime.batch_size` 控制任务层每批读取的请求数量，SAM 图像点提示按同图像分组批量解码，并缓存最近图像的编码结果。其他适配器调用各自原生前向。每个进程加载一次模型，视频之间重置传播状态。

```bash
python -B run_inference.py --config <Falcon推理配置.json>
```

## 结果文件

| 文件 | 内容 |
| --- | --- |
| `prepared/requests.jsonl` | 推理输入与提示 |
| `prepared/ground_truth.jsonl` | 按 `sample_id` 标识的标准 GT |
| `prepared/preparation.json` | 数据集、请求数、评测记录数及限制范围 |
| `predictions.jsonl` | `sample_id`、`model_id`、`group` 和 RLE 掩码预测 |
| `metrics.json` | 原评测器 mIoU、分组数、掩码对数和输入记录数 |
| `execution.json` | 设备、GPU、Torch/CUDA、模型加载时间、前向时间、推理总时间、吞吐量与显存 |
| `inference_time.json` | 前向耗时、每预测单元平均前向毫秒、流水线耗时和吞吐量 |
| `runtime/` | 原生视频 PNG、Node 通信文件和前向计时记录 |

二维掩码使用 COCO RLE，文本查询使用 RLE 实例列表，医学三维掩码使用逐切片 RLE 与三维形状。评测严格核对预测与 GT 的样本集合，缺失、多余和重复样本均报错。

`forward_seconds` 统计原生前向执行时间，`inference_wall_seconds` 包含输入读取、预处理和结果写出。平均前向时间的分母为输出评测记录数，视频的每对象每帧和医学的每病例每器官各算一个记录。Torch 显存统计覆盖 Python 进程，ONNX 子进程另记录 `native_worker_gpu_memory_bytes`。推理时长与工作簿内历史速度受硬件、样本范围和批次影响。


