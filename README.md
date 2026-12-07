# A100 单图深度估计工具

给定一张或一批 RGB 图片，工具在 A100 上运行选定的深度模型，为每张原图保存同尺寸的浮点深度图。有像素级深度真值时，可对已保存的预测计算 AbsRel 和 δ1。当前支持 22 个公开权重、NYUv2 和 DIODE 两种评分协议。

| 我想做什么 | 从哪里开始 |
|---|---|
| 看自己的照片会预测出什么 | 按下方快速开始准备一个权重和图片目录 |
| 复现指定模型的公开数据集结果 | [运行配置](configs/README.md)选择模型与输入，[数据准备](src/evaluation/depth_estimation/benchmarks/README.md)生成评分清单 |
| 连续测试几组模型与数据集 | 用[批量任务计划](configs/README.md#批量任务计划)列出要运行的组合 |
| 增加公开权重或接入自己的模型 | [模型注册指南](registry/README.md)对应加载、预处理、调用、后处理和输出含义 |
| 让自己的有标注数据集参与评分 | [数据集接入指南](src/evaluation/depth_estimation/README.md#接入新的有标注数据集)定义样本配对、单位和有效像素 |

## 安装和准备权重

从仓库根目录在 Linux 上执行。A100 需要支持 CUDA 11.8 的 NVIDIA 驱动。以下示例选择 Intel DPT-Large。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
hf download Intel/dpt-large --revision bc15f29aa3a80d532f2ed650b5e16ac48d8958f9 --local-dir assets/models/Intel/dpt-large
```

切换模型时按清单取得对应版本。GitHub 原生模型还需要上游源码，DepthCrafter 另需基础管线快照。各项下载和环境要求见[权重与源码清单](assets/model-sources.md)。

## 用自己的图片预测

将 JPEG 或 PNG 图片放入 `my_images/`，运行以下命令。`--recursive` 包含子目录，每次推理使用新的输出目录。

```bash
python run_inference.py --config configs/inference.json --image-dir my_images --recursive --output outputs/my_images/predictions.jsonl
```

打开 `outputs/my_images/predictions.jsonl`，每行对应一张输入图。`sample_id` 标识原图，`prediction_path` 指向同目录下的 NumPy 数组。用 `numpy.load` 读取该文件即可取得逐像素的深度值。`prediction_type` 为 `metric_depth` 时数值单位为米，相对深度和相对逆深度的数值含义见[评分说明](src/evaluation/depth_estimation/README.md)。

## 复现一次评测

默认两份配置选择 DPT-Large 和 NYUv2 测试集。先按[数据准备说明](src/evaluation/depth_estimation/benchmarks/README.md)准备 NYUv2 公开预处理包和测试划分，生成 images.txt 和 ground_truth.jsonl，再运行：

```bash
python run_inference.py --config configs/inference.json
python evaluate.py --config configs/evaluation.json
```

结果写入 `outputs/dpt-large/metrics.json`。先核对 `samples`，DIODE 完整验证集为 771 张，NYUv2 测试集为 654 张。已有预测时可以单独执行第二条命令。切换到 DIODE 的设置见[配置指南](configs/README.md)，已验证的权重和基线见[A100 评测记录](evaluation-record.md)。

## 适用范围与代码分工

当前版本处理相互独立的图片。DA3 以单视图调用，DepthCrafter 以单帧调用。连续视频的时间一致性和同场景多视图重建需要各自的数据组织与评分协议。推理摘要记录调用范围和实际批量，比较两次运行耗时时应同时核对这两项。

运行配置选择本次输入和输出，[注册器](src/README.md)按模型 ID 查配方，[任务入口](src/pipeline/depth_estimation.py)读图和落盘，[单图谱系](src/lineages/depth_estimation/README.md)组装模型计算，[评分器](src/evaluation/depth_estimation/README.md)读取独立的 GT。A100 共享环境已完成 22 个权重的 NYUv2 全量评测；独立环境安装验证另行记录。
