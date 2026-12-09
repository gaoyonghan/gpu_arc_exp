# S5000 关键点检测（8个模型已跑通）

### 创建容器

用 `mthreads-gmi` 查看空闲 GPU，将 `GPU=6` 改成实际卡号。首次使用时，先导入离线镜像。

```bash
sudo docker load -i "/mnt/data/model inference for GPU adaptation/Keypoint_Detection/zhangqiao/environment/s5000-keypoint-1.0.tar.gz"
```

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
sudo docker run -it --name s5000-keypoint --runtime=mthreads \
  --network none --shm-size=8g --user "$(id -u):$(id -g)" "${GROUPS_ARGS[@]}" \
  -e "MTHREADS_VISIBLE_DEVICES=$GPU" -e MUSA_VISIBLE_DEVICES=0 \
  -e MTHREADS_DRIVER_CAPABILITIES=compute,utility \
  -e HOME=/tmp -e USER=s5000 -e LOGNAME=s5000 -e HF_HOME=/tmp/huggingface \
  -e TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor \
  -v "$(pwd -P):/workspace" -v "$ASSETS:/assets:ro" -w /workspace \
  zhangqiao-keypoint-s5000:1.0 bash
```

若容器已创建，启动后进入容器。

```bash
sudo docker start s5000-keypoint
sudo docker exec -it -w /workspace s5000-keypoint bash
```

### 填写 inference.json

在 `configs/inference.json` 中填入 `model_id`、`model_path` 和 `input.image_dir`。模型 ID 见 [注册表](registry/model_registry.json)，权重和数据使用容器里的 `/assets/` 路径，设备填 `musa:0`。每次推理在 `output.predictions` 中指定一个新的运行目录和预测文件。

| 任务 | 数据目录 | Batch size | 预测文件 |
| --- | --- | ---: | --- |
| 人体姿态估计 | `/assets/dataset/coco2017` | 32 | `predictions.json` |
| 图像特征匹配 | `/assets/dataset/hpatches-sequences-release` | 1 | `predictions.jsonl` |

`ASSETS` 指向宿主机的资产根目录，只需按上面的路径结构放置模型权重和数据集。LiteHRNet 的上游实现及网络配置、MediaPipe 的上游实现及 `anchors_pose.npy` 已随代码仓库交付，位置为 `src/lineages/keypoint_detection/pose/qualcomm/vendor/`。

### 运行推理

```bash
python run_inference.py --config configs/inference.json
```

在 `output.predictions` 指定的位置查看预测。小样本试跑可加 `--max-images 10`，姿态估计取 10 张图像，特征匹配取 10 对图像。

### 填写 evaluation.json

在 `configs/evaluation.json` 中将 `task` 设为 `keypoint_detection`，`predictions` 填入本次预测文件路径，`output` 填入指标文件路径。数据集和主指标按任务填写。

| 任务 | `benchmark` | `ground_truth` | `metrics` |
| --- | --- | --- | --- |
| 人体姿态估计 | `coco2017` | `/assets/dataset/coco2017/annotations/person_keypoints_val2017.json` | `["AP"]` |
| 图像特征匹配 | `hpatches` | `/assets/dataset/hpatches-sequences-release` | `["homography_auc"]` |

### 运行评测

```bash
python evaluate.py --config configs/evaluation.json
```

在 `output` 指定的文件查看 OKS AP 或单应性 AUC。AUC@5 px 对应 `overall.homography_auc["5"]`。
