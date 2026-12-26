# MLU590 推理与评测

## 1. 导入镜像

将工程和 `Project/{environment,weights,datasets}` 拷到同一根目录下，按实际路径修改 `BASE`。校验显示 OK 且镜像导入成功后再继续。

```bash
BASE='/data1/model inference for GPU adaptation'
(
  set -e
  cd "$BASE/Project/environment"
  sha256sum -c mlu590-vision-1.5.tar.gz.sha256
  docker load -i mlu590-vision-1.5.tar.gz
)
cnmon
```

## 2. 启动容器

将 `CARD` 改为 cnmon 显示的空闲卡号。容器内使用 `mlu:0`。

```bash
BASE='/data1/model inference for GPU adaptation'
PROJECT="$BASE/mlu590_arc_exp-detection-task-shao"
CARD=0
docker run --pull=never -dit --name mlu-vision-shao-v15 --shm-size=8g \
  --device /dev/cambricon_ctl \
  --device "/dev/cambricon_dev${CARD}:/dev/cambricon_dev0" \
  --device "/dev/cambricon_ipcm${CARD}:/dev/cambricon_ipcm0" \
  --mount "type=bind,src=$PROJECT,dst=/workspace" \
  --mount "type=bind,src=$BASE/Project/datasets,dst=/datasets,readonly" \
  --mount "type=bind,src=$BASE/Project/weights,dst=/weights,readonly" \
  -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0 \
  -e YOLO_CONFIG_DIR=/tmp/yolo -e YOLO_AUTOINSTALL=false \
  -w /workspace mlu590-vision:1.5 bash
docker exec -it -w /workspace mlu-vision-shao-v15 bash --norc
```

再次进入时，若容器已停止，先执行 `docker start mlu-vision-shao-v15`，再执行上面最后一行。

## 3. 推理与评测

在 1.5 容器中直接执行以下命令。使用 `configs/saved/` 下的 MLU 配置。以下命令会更新配置指定的正式预测和指标，如需保留原结果，请直接使用第 4 步。

```bash
cd /workspace
python run_inference.py --config configs/inference.json
python evaluate.py --config configs/evaluation.json
```
