# MLU590 图像分类

350 个分类模型。统一使用镜像 `mlu590-classification:2.0` 和容器内的 `pytorch` 环境。切换模型只需更换 `MODEL`，无需重新创建容器或安装依赖。

## 1. 进入容器

在 MLU590 服务器终端执行。当前服务器已有 `mlu-classification-shao`，可直接进入。

```bash
docker exec -it -w /workspace mlu-classification-shao bash
```

如果容器已停止，先执行 `docker start mlu-classification-shao`，再执行上面的命令。用 `docker ps -a --filter name=mlu-classification-shao` 查看状态。

### 首次创建容器

仅在容器尚未创建时执行。先用 `cnmon` 查看空闲卡，用 `docker image inspect mlu590-classification:2.0` 确认镜像已在本机。示例使用物理卡 0，容器内设备为 `mlu:0`。选择其他空闲卡时修改 `CARD`，配置文件里的设备编号保持不变。

```bash
BASE='/data1/model inference for GPU adaptation'
PROJECT="$BASE/mlu590_arc_exp-classification-task-shao"
CARD=0
IMAGE=mlu590-classification:2.0

docker run -dit --name mlu-classification-shao --shm-size=8g \
  --device /dev/cambricon_ctl \
  --device "/dev/cambricon_dev${CARD}:/dev/cambricon_dev0" \
  --device "/dev/cambricon_ipcm${CARD}:/dev/cambricon_ipcm0" \
  --mount "type=bind,src=$PROJECT,dst=/workspace" \
  --mount "type=bind,src=$BASE/dataset,dst=/datasets,readonly" \
  --mount "type=bind,src=/root/Datasets,dst=/published-datasets,readonly" \
  -w /workspace "$IMAGE" bash
```

创建后执行本节开头的 `docker exec` 命令。以上命令适用于有 Docker 权限的账号，其他账号可在 `docker` 前加 `sudo`。

| 容器路径 | 用途 |
|---|---|
| `/workspace` | 项目代码、配置、权重和输出。结果直接保存到服务器项目目录 |
| `/datasets` | 数据盘上的共享数据集，当前 322 个模型使用 |
| `/published-datasets` | 服务器上的 `/root/Datasets`，当前 28 个模型使用 |

模型权重已集中在 `weights/classification/<模型目录名>/`，无需再挂载个人模型目录。迁移项目时保留整个模型目录，包括配套源码。

## 2. 激活环境并选择模型

以下命令在容器内用 Bash 执行。每次打开新的容器终端都要激活环境。使用 `ls configs/saved` 查看模型目录名。

```bash
cd /workspace
source /torch/venv3/pytorch/bin/activate
set -o pipefail

MODEL=microsoft_resnet-18
CONFIG_DIR="configs/saved/$MODEL"
OUT="outputs/$MODEL"
```

例如运行 AIM-3B 时，将 `MODEL` 改为 `apple_AIM-3B`，同时重新执行 `CONFIG_DIR` 和 `OUT` 两行。模型名称区分大小写。推理配置指定权重、数据集和 batch size，评测配置指定标注和指标。部分旧配置中的 `runtime.image` 仅记录原实验环境。

## 3. 全量推理并评测

在同一个终端继续执行。以下命令会替换该模型原有的预测、计时、指标和日志，保留 `ground_truth.jsonl`。需要保留旧结果时，先将 `OUT` 改为 `OUT=$(mktemp -d "outputs/$MODEL/review.XXXXXX")`，标注仍由评测配置读取。

```bash
mkdir -p "$OUT" &&
FORWARD_TIMING_JSON="$OUT/forward_timing.json" \
python -u -B run_inference.py \
  --config "$CONFIG_DIR/inference.json" \
  --output "$OUT/predictions.jsonl" 2>&1 | tee "$OUT/run.log" &&
python -u -B evaluate.py \
  --config "$CONFIG_DIR/evaluation.json" \
  --predictions "$OUT/predictions.jsonl" \
  --output "$OUT/metrics.json" 2>&1 | tee -a "$OUT/run.log"
```

推理成功后才会开始评测。已有完整预测时，可以只运行下面的评测命令。

```bash
python -u -B evaluate.py \
  --config "$CONFIG_DIR/evaluation.json" \
  --predictions "$OUT/predictions.jsonl" \
  --output "$OUT/metrics.json" 2>&1 | tee -a "$OUT/run.log"
```

## 4. 查看结果

默认每个模型在 `outputs/<模型目录名>/` 下保存以下文件。

| 文件 | 内容 |
|---|---|
| `ground_truth.jsonl` | 评测标注。重新推理前请保留此文件 |
| `predictions.jsonl` | 逐样本预测 |
| `forward_timing.json` | 总前向耗时、计时图像数和平均前向耗时（毫秒/图） |
| `metrics.json` | 按模型配置计算的 Top-1、Top-5 或分属性指标 |
| `run.log` | 推理和评测的终端输出 |

```bash
wc -l "$OUT/predictions.jsonl"
cat "$OUT/forward_timing.json" "$OUT/metrics.json"
```

平均前向耗时等于前向总秒数乘以 1,000，再除以实际计时图像数。参与评分的样本数以 `metrics.json` 为准，部分评测只覆盖有标注的样本。

模型注册表在 `registry/model_registry.json`，模型结构、预处理和后处理配置在 `registry/classification/`。Tanneru 的 FER2013 替代评测沿用原项目标签口径，模型标签语义映射仍待核对。

