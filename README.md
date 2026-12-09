# 昇腾 910B 分类示例

本示例仅在已分配昇腾 910B 的 Linux 容器中，用 `Ahmed9275/Vit-Cifar100` 跑通 CIFAR-100 推理和评分。自建容器可使用 CANN 8.5.0、Ubuntu 22.04、Python 3.11 基础镜像，按宿主机配置映射 NPU 和驱动。已有兼容容器可直接使用。[华为 AscendHub 镜像与启动说明](https://www.hiascend.com/developer/ascendhub/detail/17da20d1c2b6493cb38765adeba85884)

## 1. 克隆仓库

在容器内任意可写目录执行。示例固定到已发布的 910B 分类快照，分支后续更新后仍可复现。[GitHub 提交 `907b936`](https://github.com/gaoyonghan/gpu_arc_exp/commit/907b936dabc85cb8ab4a3167a04528ec857d5d06)

```bash
git clone --single-branch --branch depth-estimation-task-chenzehong \
  https://github.com/gaoyonghan/gpu_arc_exp.git
cd gpu_arc_exp
git switch --detach 907b936dabc85cb8ab4a3167a04528ec857d5d06
source /usr/local/Ascend/cann-8.5.0/set_env.sh
```

接着任选路线 A 或 B，保持在仓库根目录。只暴露一张卡时使用容器内逻辑设备 `npu:0`。

## 2A. 从公开来源准备环境、数据和权重

```bash
python3.11 -m venv .venv-910b
source .venv-910b/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu \
  torch==2.7.1 torchvision==0.22.1
python -m pip install torch-npu==2.7.1.post2 numpy==1.26.4 pillow==11.1.0 \
  pyarrow==21.0.0 transformers==4.50.0 timm==1.0.15 peft==0.14.0 \
  h5py==3.13.0 accelerate==1.6.0 safetensors==0.5.3 huggingface-hub==0.29.3 psutil==7.2.2

RUN=outputs/cifar100-public
mkdir -p assets/weights assets/cifar100 "$RUN"
curl -fL --retry 3 -o assets/weights/pytorch_model.bin \
  https://huggingface.co/Ahmed9275/Vit-Cifar100/resolve/33677f4f54c5cf3b0057dd374e6de24dafdd67df/pytorch_model.bin
curl -fL --retry 3 -o assets/cifar100/test.parquet \
  https://huggingface.co/datasets/uoft-cs/cifar100/resolve/aadb3af77e9048adbea6b47c21a81e47dd092ae5/cifar100/test-00000-of-00001.parquet
sha256sum -c <<'EOF'
54c46d0ba2771f074f9809f6af604d49c22dcaff4e833285a4508fb851bd11f8  assets/weights/pytorch_model.bin
98776c529bb146a9c791229df74a5cf076be9b43d82dbbd334b6a7788d73dc68  assets/cifar100/test.parquet
EOF
python -m src.evaluation.classification.benchmarks.cifar100 \
  --shards assets/cifar100/test.parquet --export-images "$RUN/images" \
  --output "$RUN/ground_truth.jsonl"
```

生成两份配置，路径对应上面准备的资产。容器无法访问 Hugging Face 时，可在其他机器下载这两个文件，再传到示例指定的位置并校验。

```bash
cat > "$RUN/inference.json" <<'EOF'
{
  "model_id": "Ahmed9275/Vit-Cifar100",
  "model_path": "assets/weights",
  "input": {"image_dir": "outputs/cifar100-public/images", "recursive": true},
  "runtime": {"backend": "torch", "device": "npu:0", "batch_size": 8, "top_k": 5},
  "output": {"predictions": "outputs/cifar100-public/predictions.jsonl"}
}
EOF
cat > "$RUN/evaluation.json" <<'EOF'
{
  "task": "classification",
  "benchmark": "cifar100",
  "predictions": "outputs/cifar100-public/predictions.jsonl",
  "ground_truth": "outputs/cifar100-public/ground_truth.jsonl",
  "metrics": ["top1_accuracy", "top5_accuracy"],
  "output": "outputs/cifar100-public/metrics.json"
}
EOF
```

## 2B. 从独立 checkout 复用 AFS

AFS 挂载在 `/data` 时，资产根目录为 `/data/lijianxu`。代码仍使用第 1 步克隆的仓库，图片、标注和结果均写到自己的 checkout 下。挂载点变更时改 `AFS_ROOT`，环境及共享依赖须保留原相对布局。

```bash
AFS_ROOT=/data/lijianxu
source "$AFS_ROOT/env/gaoyonghan/classification/npu-e07/bin/activate"
WEIGHTS="$AFS_ROOT/classification/gaoyonghan/models/Ahmed9275--Vit-Cifar100/weights"
RUN=outputs/cifar100-afs
mkdir -p "$RUN/python-deps"
# 现有 npu-e07 通过共享环境补充 PEFT，保留 CANN 已设置的 PYTHONPATH。
ln -sfn "$AFS_ROOT/env/shared/npu-m05-feature4/lib/python3.11/site-packages/peft" "$RUN/python-deps/peft"
export PYTHONPATH="$PWD/$RUN/python-deps${PYTHONPATH:+:$PYTHONPATH}"
python -m src.evaluation.classification.benchmarks.cifar100 \
  --shards "$AFS_ROOT"/dataset/cifar100_set/test/*.arrow \
  --export-images "$RUN/images" --output "$RUN/ground_truth.jsonl"
```

```bash
cat > "$RUN/inference.json" <<EOF
{
  "model_id": "Ahmed9275/Vit-Cifar100",
  "model_path": "$WEIGHTS",
  "input": {"image_dir": "outputs/cifar100-afs/images", "recursive": true},
  "runtime": {"backend": "torch", "device": "npu:0", "batch_size": 8, "top_k": 5},
  "output": {"predictions": "outputs/cifar100-afs/predictions.jsonl"}
}
EOF
cat > "$RUN/evaluation.json" <<'EOF'
{
  "task": "classification",
  "benchmark": "cifar100",
  "predictions": "outputs/cifar100-afs/predictions.jsonl",
  "ground_truth": "outputs/cifar100-afs/ground_truth.jsonl",
  "metrics": ["top1_accuracy", "top5_accuracy"],
  "output": "outputs/cifar100-afs/metrics.json"
}
EOF
```

## 3. 推理和评分

两条路线使用同一组命令。`RUN` 沿用所选路线的值。

```bash
python -B run_inference.py --config "$RUN/inference.json" --max-images 8 &&
  python -B evaluate.py --config "$RUN/evaluation.json"
```

查看 `$RUN/metrics.json`，小样本运行的 `scored_samples` 应为 8。全量运行时去掉 `--max-images 8`，再执行评分，`scored_samples` 应为 10000。重复使用同一组配置会覆盖对应的预测和评分文件。
