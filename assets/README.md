# 资源目录

以下路径均相对于仓库根目录。首次使用时，按本次运行的模型和数据集准备相应文件。

| 目录 | 内容 | 对应配置 |
|---|---|---|
| `assets/models/<组织>/<模型名>/` | 官方完整快照，保留权重、模型配置、预处理配置及上游子目录。默认模型为 `Intel/dpt-large`。 | `inference.json` 的 `model_path` |
| `assets/datasets/DIODE/` | 解压后的 `val/` 和准备脚本生成的 `ground_truth.jsonl`。 | `input.image_dir` 指向 `val/`，`evaluation.json` 的 `ground_truth` 指向标注清单 |
| `assets/datasets/NYUv2/` | 公开预处理包解压内容、测试划分，以及准备脚本生成的 `images.txt` 和 `ground_truth.jsonl`。 | `input.image_dir` 指向数据集根目录，`input.image_list` 和 `ground_truth` 分别指向两份生成的清单 |

三个目录随仓库提供，下载和生成的内容由各目录的 Git 忽略规则排除。模型版本和下载命令见[权重说明](model-sources.md)，解压布局和建索引命令见[数据准备说明](../src/evaluation/depth_estimation/benchmarks/README.md)。
