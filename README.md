# 昇腾 910B 推理与评测

图像分类示例使用 `Ahmed9275/Vit-Cifar100` 和 CIFAR-100，深度估计示例使用 `vinvino02/glpn-nyu` 和 NYUv2。两项任务共用 `run_inference.py` 和 `evaluate.py`，各自生成推理与评分 JSON。对两类任务我们分别提供两种数据准备方式: A 从全新的环境中准备相关资产， B 复用容器挂载的AFS上的现有资产 。

## 1. 准备仓库与容器

在已分配 910B 的 Linux 容器内，从任意可写目录开始。自建容器可使用 AscendHub 的 CANN 8.5.0、Ubuntu 22.04、Python 3.11 基础镜像，按宿主机配置映射 NPU 与驱动。[昇腾镜像与启动说明](https://www.hiascend.com/developer/ascendhub/detail/17da20d1c2b6493cb38765adeba85884)

若在云平台新建 910B 容器则在镜像选择页依次选择 **自定义镜像 → ccr-shenligong → 910b_cann8_5_0 → v0_1-20260911T071011Z**。**最后再将AFS挂载至 /data **，这是当前项目的私有镜像，需要相应访问权限。挂载项目目录、数据和需要复用的环境，启动后先执行 `npu-smi info` 确认设备可见。

```bash
git clone --single-branch --branch depth-estimation-task-chenzehong \
  https://github.com/gaoyonghan/gpu_arc_exp.git
cd gpu_arc_exp

# CANN 安装在其他位置时，修改初始化脚本路径。
CANN_ENV=/usr/local/Ascend/ascend-toolkit/set_env.sh
source "$CANN_ENV"
```

保持在仓库根目录，选择下方任一任务，再按 A（公开下载）或 B（共享资产）准备资产。后续命令在同一个 Bash 会话中执行。容器只有一张可见卡时用 `npu:0`，使用其他可见卡时修改推理 JSON 的 `runtime.device`。切换任务时建议开启新的 Bash 会话并重新加载 CANN，避免两套 Python 环境交叉。

每个示例会覆盖 `configs/inference.json` 和 `configs/evaluation.json`。切换任务时运行对应的配置块，也可以直接编辑这两个文件。

## 2. 图像分类 · ViT / CIFAR-100

### 分类 A · 公开环境、权重和测试集

```bash
python3.11 -m venv .venv-910b
source .venv-910b/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu \
  torch==2.7.1 torchvision==0.22.1
python -m pip install torch-npu==2.7.1.post2 numpy==1.26.4 pillow==11.1.0 \
  pyarrow==21.0.0 transformers==4.50.0 timm==1.0.15 peft==0.14.0 \
  h5py==3.13.0 accelerate==1.6.0 safetensors==0.5.3 huggingface-hub==0.29.3 psutil==7.2.2

# 分类结果目录，配置中的输出路径会使用这个值。
RUN=outputs/cifar100-public
# 更换下载目录时，同步修改下载、校验、转换命令及 JSON 中的 model_path。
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
# cat > 覆盖下方配置文件。单独一行 EOF 结束输入。
cat > "configs/inference.json" <<EOF
{
  "model_id": "Ahmed9275/Vit-Cifar100",
  "model_path": "assets/weights",
  "input": {"image_dir": "$RUN/images", "recursive": true},
  "runtime": {"backend": "torch", "device": "npu:0", "batch_size": 8, "top_k": 5},
  "output": {"predictions": "$RUN/predictions.jsonl"}
}
EOF
# cat > 覆盖下方配置文件。单独一行 EOF 结束输入。
cat > "configs/evaluation.json" <<EOF
{
  "task": "classification",
  "benchmark": "cifar100",
  "predictions": "$RUN/predictions.jsonl",
  "ground_truth": "$RUN/ground_truth.jsonl",
  "metrics": ["top1_accuracy", "top5_accuracy"],
  "output": "$RUN/metrics.json"
}
EOF
```

### 分类 B · 共享环境、权重和测试集

AFS 挂载在 `/data` 时，资产根目录为 `/data/lijianxu`。代码仍使用第 1 步克隆的仓库，图片、标注和结果均写到自己的 checkout 下。挂载点变更时改 `AFS_ROOT`，环境及共享依赖须保留原相对布局。

```bash
# AFS 挂到其他位置时，修改这一行。
AFS_ROOT=/data/lijianxu
source "$AFS_ROOT/env/gaoyonghan/classification/npu-e07/bin/activate"
# 权重另行存放时，将 WEIGHTS 改成含 pytorch_model.bin 的目录。
WEIGHTS="$AFS_ROOT/classification/gaoyonghan/models/Ahmed9275--Vit-Cifar100/weights"
# 分类结果目录，配置中的输出路径会使用这个值。
RUN=outputs/cifar100-afs
mkdir -p "$RUN/python-deps"
# 现有 npu-e07 通过共享环境补充 PEFT，保留 CANN 已设置的 PYTHONPATH。
ln -sfn "$AFS_ROOT/env/shared/npu-m05-feature4/lib/python3.11/site-packages/peft" "$RUN/python-deps/peft"
export PYTHONPATH="$PWD/$RUN/python-deps${PYTHONPATH:+:$PYTHONPATH}"
# 数据另行存放时，修改 --shards 后的 Arrow 路径。
python -m src.evaluation.classification.benchmarks.cifar100 \
  --shards "$AFS_ROOT"/dataset/cifar100_set/test/*.arrow \
  --export-images "$RUN/images" --output "$RUN/ground_truth.jsonl"
```

```bash
# cat > 覆盖下方配置文件。单独一行 EOF 结束输入。
cat > "configs/inference.json" <<EOF
{
  "model_id": "Ahmed9275/Vit-Cifar100",
  "model_path": "$WEIGHTS",
  "input": {"image_dir": "$RUN/images", "recursive": true},
  "runtime": {"backend": "torch", "device": "npu:0", "batch_size": 8, "top_k": 5},
  "output": {"predictions": "$RUN/predictions.jsonl"}
}
EOF
# cat > 覆盖下方配置文件。单独一行 EOF 结束输入。
cat > "configs/evaluation.json" <<EOF
{
  "task": "classification",
  "benchmark": "cifar100",
  "predictions": "$RUN/predictions.jsonl",
  "ground_truth": "$RUN/ground_truth.jsonl",
  "metrics": ["top1_accuracy", "top5_accuracy"],
  "output": "$RUN/metrics.json"
}
EOF
```

### 分类推理与评分

两条路线使用同一组命令。`RUN` 沿用所选路线的值。

```bash
python -B run_inference.py --config "configs/inference.json" --max-images 8 &&
  python -B evaluate.py --config "configs/evaluation.json"
```

查看 `$RUN/metrics.json`，小样本运行的 `scored_samples` 应为 8。全量运行时去掉 `--max-images 8`，再执行评分，`scored_samples` 应为 10000。重复使用同一组配置会覆盖对应的预测和评分文件。

## 3. 深度估计 · GLPN / NYUv2

### 深度 A · 公开环境、权重和测试集

```bash
python3.11 -m venv .venv-depth-910b
source .venv-depth-910b/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu \
  torch==2.7.1 torchvision==0.22.1
python -m pip install torch-npu==2.7.1.post2 transformers==5.17.0 \
  numpy==2.1.3 Pillow==11.0.0 safetensors==0.8.0
PYTHON="$PWD/.venv-depth-910b/bin/python"

# 权重下载位置。已有权重时改此行并跳过下载。
WEIGHTS="$PWD/assets/weights/glpn-nyu"
# NYUv2 整理后的目录，包含 filename_list_test.txt。
NYU_ROOT="$PWD/assets/NYUv2"
# 改为本次运行的新目录，推理和评分配置自动使用该路径。
RUN="$PWD/outputs/glpn-nyu-public"
hf download vinvino02/glpn-nyu --revision cb8ce03174424af9a3315da175ead88667f0578c config.json preprocessor_config.json model.safetensors \
  --local-dir "$WEIGHTS"
```

无外网时，可在能联网的机器下载 HF 模型文件并复制到 `WEIGHTS`。 [GLPN 权重与配置](https://huggingface.co/vinvino02/glpn-nyu/tree/cb8ce03174424af9a3315da175ead88667f0578c)

#### 整理 NYUv2 并生成配对清单

1. 将标注文件 `nyu_depth_v2_labeled.mat` 和测试划分文件 `splits.mat` 放到仓库根目录的 `assets/nyu-source/`。前者包含 `images` 和 `rawDepths`，后者的 `testNdxs` 给出 654 个测试样本的 MATLAB 索引。 [NYUv2 标注数据](https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html) · [NYU 测试划分文件](https://cs.nyu.edu/~silberman/datasets/nyu_depth_v2/splits.mat)
2. 在 MATLAB 中将当前文件夹切到仓库根目录，运行下方代码。下载文件另存时修改 `sourceDir` 或对应文件名。导出位置另选时，将 `root` 与 Bash 中的 `NYU_ROOT` 指向同一个目录。若在另一台机器导出，将整个导出目录复制到容器中的 `NYU_ROOT`。
3. 脚本按 `testNdxs` 的顺序，用同一个索引取出 RGB 和原始深度。RGB 保存为 PNG，原始深度从米换算成毫米，保存为 16 位单通道 PNG。无效深度写为 0。两张图导出后，将这对路径写入清单。

```matlab
% 输入目录，存放下载的两个 MAT 文件。
sourceDir = 'assets/nyu-source';
% 输出目录，对应 Bash 中的 NYU_ROOT。
root = 'assets/NYUv2';

D = load(fullfile(sourceDir, 'nyu_depth_v2_labeled.mat'), 'images', 'rawDepths');
S = load(fullfile(sourceDir, 'splits.mat'), 'testNdxs');
indices = S.testNdxs(:);
assert(numel(indices) == 654 && numel(unique(indices)) == 654);

if ~isfolder(root)
    mkdir(root);
end
list = fopen(fullfile(root, 'filename_list_test.txt'), 'w');
assert(list >= 0, 'Cannot open filename_list_test.txt for writing');
for i = indices'
    sample = sprintf('%06d', i);
    folder = fullfile(root, 'test', sample);
    if ~isfolder(folder)
        mkdir(folder);
    end
    imwrite(D.images(:, :, :, i), fullfile(folder, 'rgb.png'));
    depth = D.rawDepths(:, :, i);
    depth(~isfinite(depth) | depth <= 0) = 0;
    imwrite(uint16(round(depth * 1000)), fullfile(folder, 'depth.png'));
    % 清单内用 /，路径相对于 NYU_ROOT。
    fprintf(list, 'test/%s/rgb.png test/%s/depth.png -\n', sample, sample);
end
fclose(list);
```

`filename_list_test.txt` 位于 `NYU_ROOT` 根目录，全量应有 654 行。每行用空格分隔三列，依次是 RGB 相对路径、深度图相对路径和占位符 `-`。下方以样本索引 42 为例，实际目录名以导出的索引为准。

```text
test/000042/rgb.png test/000042/depth.png -
```

回到仓库根目录的 Bash 会话，可以先检查全量清单。以下命令会检查每行引用的两个文件，并在临时目录生成框架的推理和评分清单。两份输出都应有 654 行。

```bash
CHECK_DIR="$(mktemp -d)"
"$PYTHON" -B -m src.evaluation.depth_estimation.benchmarks.nyuv2 \
  --root "$NYU_ROOT" --output-dir "$CHECK_DIR/input" &&
  wc -l "$CHECK_DIR/input/images.txt" "$CHECK_DIR/input/ground_truth.jsonl"
```

### 深度 B · 共享环境、权重和测试集

AFS 挂载在 `/data` 时使用下列路径。解释器、模型权重和数据直接从共享盘读取，清单与结果写入自己的 checkout。

```bash
# AFS 挂载位置变化时，修改资产根目录。
AFS_ROOT=/data/lijianxu
# 环境、权重或数据单独挂载时，修改下方对应变量。
PYTHON="$AFS_ROOT/env/shared/npu-m03-depth/bin/python"
WEIGHTS="$AFS_ROOT/depth-estimation/zehong/models/vinvino02--glpn-nyu/weights"
NYU_ROOT="$AFS_ROOT/dataset/NYUv2"
# 每次使用新的输出目录。
RUN="$PWD/outputs/glpn-nyu-afs"
```

### 深度数据清单与配置

从任一路线继续。示例默认用两张图验证链路。若做全量，将 `LIMIT=(--max-images 2)` 改成 `LIMIT=()`，并把 `RUN` 改成新的目录名。准备脚本会同时生成相同样本的图片清单和 GT 清单。

```bash
# 全量运行时改为 LIMIT=()，这会同时扩展推理和评分清单。
LIMIT=(--max-images 2)
mkdir -p "$RUN"
"$PYTHON" -B -m src.evaluation.depth_estimation.benchmarks.nyuv2 \
  --root "$NYU_ROOT" --output-dir "$RUN/input" "${LIMIT[@]}"

# cat > 覆盖下方配置文件。单独一行 EOF 结束输入。
cat > "configs/inference.json" <<EOF
{
  "model_id": "vinvino02/glpn-nyu",
  "model_path": "$WEIGHTS",
  "input": {"image_dir": "$NYU_ROOT", "image_list": "$RUN/input/images.txt"},
  "runtime": {"backend": "torch", "device": "npu:0", "batch_size": 1, "warmup_batches": 1},
  "output": {"predictions": "$RUN/inference/predictions.jsonl"}
}
EOF

# cat > 覆盖下方配置文件。单独一行 EOF 结束输入。
cat > "configs/evaluation.json" <<EOF
{
  "task": "depth_estimation",
  "benchmark": "nyuv2_test",
  "predictions": "$RUN/inference/predictions.jsonl",
  "ground_truth": "$RUN/input/ground_truth.jsonl",
  "metrics": ["abs_rel", "delta1"],
  "output": "$RUN/metrics.json"
}
EOF
```

### 深度推理与评分

```bash
"$PYTHON" -B run_inference.py --config "configs/inference.json" &&
  "$PYTHON" -B evaluate.py --config "configs/evaluation.json" &&
  cat "$RUN/metrics.json"
```

两图运行的 `samples` 应为 2，NYUv2 全量应为 654。每次推理使用新的 `RUN`。评分可以在另一台 CPU 主机执行，配置需指向实际可读的预测、GT 清单及其引用的文件。

预测图与索引位于 `$RUN/inference/`，指标保存在 `$RUN/metrics.json`。
