# MLU590 目标检测

项目已注册 105 个检测模型，每个模型都有独立的推理和评测配置。分类和检测共用镜像 `mlu590-vision:1.0`。

## 1. 创建并进入容器

首次使用时，在服务器上运行 `cnmon` 查看空闲卡，将下方 `CARD` 改为实际卡号。容器内统一使用 `mlu:0`。已有同名容器可跳过创建步骤。

```bash
BASE='/data1/model inference for GPU adaptation'
PROJECT="$BASE/mlu590_arc_exp-detection-task-shao"
CARD=0
IMAGE=mlu590-vision:1.0

docker run -dit --name mlu-vision-detection-shao --shm-size=8g \
  --device /dev/cambricon_ctl \
  --device "/dev/cambricon_dev${CARD}:/dev/cambricon_dev0" \
  --device "/dev/cambricon_ipcm${CARD}:/dev/cambricon_ipcm0" \
  --mount "type=bind,src=$PROJECT,dst=/workspace" \
  --mount "type=bind,src=$BASE/dataset,dst=$BASE/dataset,readonly" \
  -e YOLO_CONFIG_DIR=/tmp/yolo -e YOLO_AUTOINSTALL=false \
  -w /workspace "$IMAGE" bash
```

每次进入容器时在服务器上执行以下命令。容器已停止时，先运行 `docker start mlu-vision-detection-shao`。

```bash
docker exec -it -w /workspace mlu-vision-detection-shao bash
```

## 2. 激活环境并选择模型

以下命令均在容器内执行。使用 `vision-python` 运行脚本，镜像会根据模型配置选择依赖版本。

```bash
source /torch/venv3/pytorch/bin/activate
set -o pipefail
ls configs/saved
```

以 CourtSide 为例。切换模型时，将 `MODEL` 改为上面列出的目录名，再执行整个代码块。

```bash
MODEL=Davidsv--CourtSide-Computer-Vision-v1
CONFIG_DIR="configs/saved/$MODEL"
OUT="outputs/$MODEL"
```

权重和模型辅助文件位于 `weights/detection/$MODEL/`。图片路径由 `inference.json` 指定，数据集目录需按上面的绝对路径挂载。

## 3. 全量推理

默认会覆盖同名预测和日志。要保留旧结果，先执行 `OUT=$(mktemp -d "outputs/$MODEL/review.XXXXXX")`。

```bash
test -f "$CONFIG_DIR/evaluation.json" &&
mkdir -p "$OUT" &&
vision-python -u -B run_inference.py \
  --config "$CONFIG_DIR/inference.json" \
  --output "$OUT/predictions.jsonl" 2>&1 | tee "$OUT/run.log"
```

## 4. 评测

推理成功后执行。已有完整预测时，可直接运行本节命令。评测从 `evaluation.json` 读取标注路径，请保留原目录中的 `outputs/$MODEL/ground_truth.json`。

```bash
vision-python -u -B evaluate.py \
  --config "$CONFIG_DIR/evaluation.json" \
  --predictions "$OUT/predictions.jsonl" \
  --output "$OUT/metrics.json" 2>&1 | tee -a "$OUT/run.log"
```

## 5. 查看结果

结果保存在 `$OUT` 中。

| 文件 | 内容 |
|---|---|
| `predictions.jsonl` | 每张图的检测框、类别和置信度 |
| `forward_timing.json` | 前向总耗时、计时图像数和平均耗时（毫秒/图） |
| `metrics.json` | 评测图像数、AP 和 AP50 |
| `run.log` | 推理和评测日志 |
