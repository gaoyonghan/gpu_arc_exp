# 从数据集生成分类 GT

选择正在评测的数据集，运行同名模块，把 `--output` 指定的 JSONL 路径填入 `configs/evaluation.json` 的 `ground_truth`。`predictions` 填推理输出路径。下面以 PlantVillage 为例，在项目根目录运行。

```bash
python -m src.evaluation.classification.benchmarks.plantvillage \
  --split-file /data/PlantVillage/splits/color_test.txt \
  --output outputs/plantvillage_gt.jsonl
python evaluate.py --config configs/evaluation.json
```

每条记录包含 `sample_id` 和 `target`。默认图片输入使用相对图片根目录的路径作为 `sample_id`，去掉最后一个扩展名，保留子目录。PlantVillage 的输入根目录是 `raw/color`。单标签的 `target` 是类别编号，多属性任务则按属性名分别保存编号。详见[分类 GT 示例](../ground_truth.example.jsonl)。

**用自选子集时沿用同一份 GT。** 从原始数据生成一次 GT，再选取需要推理的图片并保留相对路径。例如只跑某个类别的 20 张图，图片仍保留原来的类别编号。评测按 `sample_id` 配对，结果中的 `scored_samples` 应等于打算评测的样本数。Parquet 若要挑选单张图片，可先用 `--export-images` 导出，再选择图片。重写 Parquet 行号或改图片名都会改变样本 ID。

**类别编号的含义要一致。** 转换脚本使用数据集发布的编号。只有文件夹名或文本类别的发布格式，由同名脚本给出固定顺序。对于权重输出顺序不同的模型，接入方需要在评分前将预测编号对齐到数据集的编号。评测器只比较整数，无法从编号猜出类别含义。

## 根据原始标注选择入口

每个 `.py` 文件对应一个数据集。在下面的命令中替换数据集名称可查看该入口需要哪些原始文件。

```bash
python -m src.evaluation.classification.benchmarks.fairface --help
```

| 手头的数据 | 入口和用法 |
| --- | --- |
| ImageNet-1K 验证集 | `imagenet1k` 读取 `--labels-csv` 和 `--synset-mapping`。对已按 WNID 整理的图片，改传 `--image-dir` 和同一份 `--synset-mapping`。 |
| ImageNet-21K / 22K，按 WNID 解包的图片 | 分别使用 `imagenet21k`、`imagenet22k`。`--image-dir` 指向保留 WNID 子目录的图片树，`--synsets` 指向当前发布版本完整、有序的 WNID 词表，每行首列是 WNID。只选部分类仍使用完整词表。 |
| FairFace、CelebA、De-Factify | 传 `--shards`。`--attributes` 指定发布数据中的字段，例如 FairFace 的 `race` 或 `age gender race`。 |
| 以 Parquet 发布的其他数据 | 运行对应的数据集模块并传 `--shards`，例如 `stanford_cars`、`stanford_dogs`、`cifar100` 或 `imagein`。`--export-images` 可同时导出 `<分卷名>/<行号>.png`。需要 `pyarrow`。 |
| CIFAR-10、Fashion-MNIST | `cifar10 --batches` 读取原版 Python 批次；`fashion_mnist --labels` 读取 IDX 标签，导出图片时同时传 `--images` 和 `--export-images`。 |
| DeepFashion、MIT Indoor67、RVL-CDIP | `deepfashion --root` 读取 `Anno` 和 `Eval`，推理图片根目录为 `img`。`mit_indoor67` 和 `rvl_cdip` 读取 `--split-file`，图片根目录分别为 `Images` 和 `images`。 |
| 原始类别目录 | 选择同名入口并传 `--image-dir`，例如 `kvasir_v2`、`house_rooms`、`architectural_styles`。ZIP 发布包先解压，指向具体图片划分，推理使用同一目录并启用递归。 |
| 原始投票、属性、来源 | `ferplus` 读原始 FER 行与投票表，`streetscapes` 按图片 UUID 连接城市标注，`animedl_2m` 读发布的分组 JSON。同一个数据集有多种任务时，选择对应原始标注字段或 `--task`。 |

添加数据集时，在此目录新增 `数据集名称.py`，从它的原始标注生成项目规定的 JSONL。沿用统一写出函数 `write_gt`，并在模块里写明原始文件、类别含义和推理图片的相对路径。若数据集没有所需属性的标注，例如要用 COCO 图片评估 AI 生成识别，计算该指标还需要为这些图片提供真实的来源标注。
