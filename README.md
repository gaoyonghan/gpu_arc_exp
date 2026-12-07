# 国产 GPU 关键点检测统一推理框架

本项目通过模型注册表和 JSON 配置组织人体姿态估计与图像特征匹配。推理写出预测包，离线评测读取预测包。

## GPU 平台

| GPU 型号 | 本项目统一入口的验证状态 |
| --- | --- |
| 摩尔线程 S5000 | ViTPose Base Simple 和 LightGlue DISK 已通过小样本推理和评测 |
| 沐曦 C500 | 待接入运行环境并验证 |
| 昇腾 910B | 待接入运行环境并验证 |
| 寒武纪 MLU590 | 设备选择支持 `mlu:N`，统一入口待验证 |

推理配置通过 `runtime.backend` 和 `runtime.device` 选择后端与设备。当前样例使用 `torch` 和 `musa:0`。新平台的设备选择与同步在 [src/runtime/](src/runtime/) 中接入，评测入口和配置按任务共用。

## 1. 准备 S5000 镜像和数据

在本仓库根目录使用 Bash。将 `S5000_ASSETS` 指向已有模型权重与数据的项目目录。默认值为 `/mnt/data/model inference for GPU adaptation`。镜像为 `zhangqiao-keypoint-s5000:1.0`。已导入时可跳过下面的命令。

```bash
export S5000_ASSETS="/mnt/data/model inference for GPU adaptation"
(
  cd "$S5000_ASSETS/Keypoint_Detection/zhangqiao/environment" &&
  sha256sum -c s5000-keypoint-1.0.tar.gz.sha256 &&
  sudo docker load -i s5000-keypoint-1.0.tar.gz
)
```

镜像基于 MUSA SDK 5.2.0，包含 Python 3.10、PyTorch/torch_musa 2.11.0.post2、Transformers 4.57.6、Kornia 0.8.2、OpenCV 4.11 和 pycocotools 2.0.11。S5000 的宿主机需要兼容驱动、Docker 和 MT Container Toolkit。资产目录在容器内挂载到 `/assets`，权重和数据路径可在配置里调整。

## 2. 运行推理

每个任务共用一份推理配置。姿态估计使用 `configs/pose/inference.json`，图像特征匹配使用 `configs/matching/inference.json`。配置包含默认模型、`input.dataset`、`runtime` 和 `output.predictions`。用 `--model-id` 切换已注册模型，权重默认从注册表读取，也可用 `--model-path` 指定。

先用 `mthreads-gmi` 查找空闲物理卡。容器内使用 `musa:0`。

```bash
GPU=6
bash environment/run-s5000.sh "$GPU" infer --config configs/pose/inference.json
bash environment/run-s5000.sh "$GPU" infer --config configs/matching/inference.json
```

两份默认配置分别取前 10 张有可评测 GT 人框的图和前 10 对图像。预测路径由 `output.predictions` 决定，`{model_id}` 和 `{phase}` 会替换为本次运行的模型和阶段。每个结果目录同时保存预测文件、评测协议和完成记录。全量运行追加 `--phase full`。重复运行可用 `--output` 指定新的结果目录或预测文件路径。

## 3. 独立评测

两份评测配置使用相同字段。用 `task` 和 `benchmark` 选择评测协议，用 `run_dir` 和 `predictions` 指定预测包和文件，用 `ground_truth` 指定 COCO 标注文件或 HPatches 数据目录。用 `metrics` 选择要输出的指标，用 `output` 指定评分文件。配置中的预测文件名和评分文件名相对于本次结果目录。

```bash
bash environment/run-s5000.sh cpu evaluate --config configs/pose/evaluation.json
bash environment/run-s5000.sh cpu evaluate --config configs/matching/evaluation.json
```

评测其他模型或全量结果时，用 `--run-dir` 覆盖配置的结果目录。也可用 `--predictions`、`--ground-truth`、`--output` 覆盖具体路径。已有预测包可以继续使用 `evaluate.py --run-dir <结果目录> --dataset <数据集目录>` 评测。

| 模型 | 评测数据与选用理由 | 指标与计时 |
|---|---|---|
| ViTPose Base Simple | Microsoft COCO 2017 验证集。5,000 张图像、6,352 个可评测 GT 人框。使用标准 COCO 人体关键点标注隔离姿态网络误差。 | 官方 pycocotools 的 OKS AP；同步网络前向 ms/人。 |
| LightGlue DISK | HPatches（Balntas 等，CVPR 2017）。沿用历史对比协议排除 8 个序列，评测 108 个序列的 540 对图像。光照、视角分组和真实单应矩阵用于核对匹配的几何一致性。 | 单应性 AUC@5 px；同步 DISK 和 LightGlue 前向 ms/对。 |

HPatches 的排除列表在 `src/data/hpatches.py`。两模型均使用单卡 FP32。姿态按 32 人批次运行，匹配逐对运行并预热 5 次。小样本只用于检查流程。

`registry/model_registry.json` 记录模型的任务、推理谱系和 `recipe` 路径。各模型的 `model.json` 放在 `registry/pose/` 或 `registry/matching/` 下，记录权重、网络、预处理、前向参数和输出格式。两个任务的运行配置仍分别放在 `configs/pose/` 和 `configs/matching/`。推理调度和结果保存位于 `src/pipeline/`，模型加载和预测位于 `src/lineages/`。MUSA 选择、同步和兼容处理在 `src/runtime/`，数据集适配位于 `src/data/`。评测入口通过 `src/evaluation/registry.py` 分发，`pose/` 和 `matching/` 分别维护标注核验、评分流程和指标计算。
