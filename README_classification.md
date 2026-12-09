# S5000 分类模型部署（54个模型已跑通）

### 创建容器

在宿主机上准备 MUSA 驱动、Docker 和 MT Container Toolkit。首次运行时导入分类离线镜像。如果镜像包放在其他位置，替换下面的文件路径。

```bash
sudo docker load -i "/mnt/data/model inference for GPU adaptation/classification/zhangqiao/environment/s5000-classification-unified-1.0.tar.gz"
```

在宿主机运行 `mthreads-gmi` 查看空闲 GPU。下面以物理卡 6 为例。在新机器上，把 `cd` 后的路径替换为实际的代码仓库路径，把 `ASSETS` 改为存放权重和数据集的根目录。现有配置通过容器内的 `/assets` 读取这些文件。

```bash
cd "/home/ecs-user/gpu_arc_exp-classification-task-gaoyonghan1"
ASSETS="/mnt/data/model inference for GPU adaptation"
GPU=6
GROUPS_ARGS=()
for group in video render; do
  if entry="$(getent group "$group")"; then
    IFS=: read -r _ _ gid _ <<< "$entry"
    GROUPS_ARGS+=(--group-add "$gid")
  fi
done

sudo docker run -it --name s5000-classification --runtime=mthreads \
  --network none --shm-size=8g --user "$(id -u):$(id -g)" "${GROUPS_ARGS[@]}" \
  -e "MTHREADS_VISIBLE_DEVICES=$GPU" -e MUSA_VISIBLE_DEVICES=0 \
  -e MTHREADS_DRIVER_CAPABILITIES=compute,utility \
  -e HOME=/tmp -e USER=s5000 -e LOGNAME=s5000 -e HF_HOME=/tmp/huggingface \
  -e TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor \
  -v "$(pwd -P):/workspace" -v "$ASSETS:/assets:ro" -w /workspace \
  zhangqiao-classification-s5000-unified:1.0 bash
```

如果容器已创建，可启动并重新进入。容器沿用创建时的 GPU 和挂载路径。

```bash
sudo docker start s5000-classification
sudo docker exec -it -w /workspace s5000-classification bash
```

### 填写推理配置

以下命令均在容器内执行。两份示例配置都使用 `musa:0`、batch size 32 和 ImageNet-1K 的验证目录 `/assets/dataset/imagenet-1k/val`。权重目录按表中路径放在 `/assets` 下。

| 模型 | `CONFIG` | `MODEL_DIR` | 权重目录（相对于 `/assets`） |
| --- | --- | --- | --- |
| `microsoft/resnet-34` | `resnet34` | `microsoft--resnet-34` | `classification/zhangqiao/models/microsoft_resnet-34/weights` |
| `facebook/convnext-small-224` | `convnext-small-224` | `facebook--convnext-small-224` | `classification/zhangqiao/models/facebook--convnext-small-224/weights` |

要运行其他已注册分类模型，从 [模型注册表](registry/model_registry.json) 选取 `model_id`，在推理配置中填写对应的 `model_path`、`input.image_dir` 和 `output.predictions`。评测配置中的 `predictions` 需指向同一个预测文件。

### 运行推理

以 ResNet-34 为例。试跑 ConvNeXt Small 时，将 `CONFIG` 和 `MODEL_DIR` 一起替换为表中对应值。

```bash
CONFIG=resnet34
MODEL_DIR=microsoft--resnet-34
python run_inference.py --config "configs/${CONFIG}.inference.json" --max-images 32
```

去掉 `--max-images 32` 即可运行全量推理。预测结果写入配置中的 `output.predictions`，示例路径为 `outputs/classification/<MODEL_DIR>/predictions.jsonl`。

### 填写评测配置

示例评测配置已设置 `task=classification`、`benchmark=imagenet1k` 和 `metrics=["top1_accuracy"]`。使用项目自带的转换脚本，将数据集根目录下的 `hf_labels.csv` 和 `imagenet1k_synsets.txt` 转为配置所需的 GT JSONL。

```bash
python -m src.evaluation.classification.benchmarks.imagenet1k \
  --labels-csv /assets/dataset/imagenet-1k/hf_labels.csv \
  --synset-mapping /assets/dataset/imagenet-1k/imagenet1k_synsets.txt \
  --output "outputs/classification/${MODEL_DIR}/ground_truth.jsonl"
```

### 运行评测

```bash
python evaluate.py --config "configs/${CONFIG}.evaluation.json"
```

在 `outputs/classification/<MODEL_DIR>/metrics.json` 查看 `top1_accuracy` 和 `scored_samples`。例如，`top1_accuracy` 为 `0.75` 表示 Top-1 为 75%。
