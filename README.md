# MLU590 图像分类

使用 `run_inference.py` 运行推理，使用 `evaluate.py` 计算指标。当前注册表收录两个来源中有推理结果的 235 个模型。各模型的推理和评测配置在 `configs/saved/`，模型结构、预处理及后处理配置在 `registry/classification/`。

## 启动容器

在 MLU590 服务器上先用 `cnmon` 查看空闲卡。以下示例使用物理卡 0，在容器内对应 `mlu:0`。

```bash
BASE='/data1/model inference for GPU adaptation'
PROJECT="$BASE/mlu590_arc_exp-classification-task-shao"
CARD=0
IMAGE=zhangqiao-mlu590-classification:1.0

docker run --rm -it --shm-size=8g \
  --device /dev/cambricon_ctl \
  --device "/dev/cambricon_dev${CARD}:/dev/cambricon_dev0" \
  --device "/dev/cambricon_ipcm${CARD}:/dev/cambricon_ipcm0" \
  --mount "type=bind,src=$PROJECT,dst=/workspace" \
  --mount "type=bind,src=$BASE/Image_Classification/zhangqiao/models,dst=/models,readonly" \
  --mount "type=bind,src=$BASE/Image_Classification/liubingxin/models,dst=/models-liubingxin,readonly" \
  --mount "type=bind,src=$BASE/dataset,dst=/datasets,readonly" \
  -w /workspace "$IMAGE" bash
```

以下两个模型按其 `inference.json` 的 `runtime.image` 选择镜像。

| 配置目录 | 镜像 |
| --- | --- |
| `Anzhc_Race-Classification-FairFace-YOLOv8` | `liubingxin-mlu590-classification-ultralytics:8.4.155` |
| `aalonso-developer_vit-base-patch16-224-in21k-clothing-classifier` | `liubingxin-mlu590-classification-h5py:3.15.1` |

## 推理与评测

在容器内运行，可以将 `MODEL` 换成 `configs/saved/` 中的其他模型目录名。

```bash
source /torch/venv3/pytorch/bin/activate
MODEL=microsoft_resnet-18
CONFIG_DIR="configs/saved/$MODEL"
RUN_DIR="outputs/$MODEL/runs/$(date +%Y%m%d_%H%M%S)"
mkdir -p "$RUN_DIR"

FORWARD_TIMING_JSON="$RUN_DIR/forward_timing.json" \
python -B run_inference.py --config "$CONFIG_DIR/inference.json" \
  --output "$RUN_DIR/predictions.jsonl" &&
python -B evaluate.py --config "$CONFIG_DIR/evaluation.json" \
  --predictions "$RUN_DIR/predictions.jsonl" --output "$RUN_DIR/metrics.json"
```

已完成的历史推理和评测记录保存在 `outputs/`。各模型沿用原评测配置中的数据划分、标注和指标。

Tanneru 的 FER2013 替代评测沿用原项目标签口径，模型标签语义映射仍待核对。
