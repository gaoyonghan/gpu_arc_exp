# 准备评测数据

以下命令从仓库根目录执行。两种数据布局分别使用 [diode.py](diode.py) 和 [nyuv2.py](nyuv2.py) 建索引，生成文件用于[推理和评分配置](../../../../configs/README.md)。

## DIODE

从 [DIODE 官方页](https://diode-dataset.org/) 获取 Depth Validation 包（MD5 为 5c895d09201b88973c8fe4552a67dd85），解压后使 val/indoors 和 val/outdoor 位于 assets/datasets/DIODE 下的 val 目录。验证集包含 325 张室内和 446 张室外图片，带米制深度和传感器有效像素掩码，适合检查室内外相对深度预测。

```bash
python -m src.evaluation.depth_estimation.benchmarks.diode --val-dir assets/datasets/DIODE/val --output assets/datasets/DIODE/ground_truth.jsonl
```

每张 RGB 图按文件名配对深度数组和有效掩码，生成 GT 索引。

## NYUv2

NYUv2 提供室内 RGB 和配对深度，适合评估单张图像的深度估计。这里使用 Marigold 发布的预处理包及654 张公开测试清单。清单来自 Lotus 固定提交，可用于不同模型。视频模型在此协议下评估单帧深度。原始数据说明见 [NYU Depth V2](https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html)。

在仓库根目录使用 Bash 执行：

```bash
set -e
mkdir -p assets/datasets/NYUv2
curl -fL --retry 3 -C - -o assets/datasets/NYUv2/nyu_labeled_extracted.tar \
  'https://share.phys.ethz.ch/~pf/bingkedata/marigold/evaluation_dataset/nyuv2/nyu_labeled_extracted.tar'
tar -xf assets/datasets/NYUv2/nyu_labeled_extracted.tar -C assets/datasets/NYUv2
curl -fL --retry 3 -o assets/datasets/NYUv2/filename_list_test.txt \
  'https://raw.githubusercontent.com/EnVision-Research/Lotus/b737e12238d2a41fc582ee8c6c6b1104d318d799/datasets/eval/depth/data_split/nyu/labeled/filename_list_test.txt'
python - <<'PY'
from pathlib import Path

root = Path("assets/datasets/NYUv2")
rows = [line.split() for line in (root / "filename_list_test.txt").read_text().splitlines() if line.strip()]
assert len(rows) == len({row[0] for row in rows}) == 654, "Unexpected NYUv2 test split"
for row in rows:
    rgb, depth, filled = row
    for name in (rgb, depth, filled):
        if not (root / name).is_file():
            raise FileNotFoundError(root / name)
print("Verified 654 NYUv2 RGB, depth and filled-depth file triplets")
PY
```

三列分别指向 RGB、原始深度和填充深度。nyuv2_test 读取第二列毫米 PNG，转换为米，按 [45:471, 41:601] 裁剪并取 0.001–10 m 有效范围。与 DIODE 共用逐图对齐和指标实现。准备脚本由同一清单生成 RGB 输入索引及 GT 索引。

```bash
python -m src.evaluation.depth_estimation.benchmarks.nyuv2 --root assets/datasets/NYUv2
```
