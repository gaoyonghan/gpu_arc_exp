# 准备分类评测的真实标签

在[模型清单](models.md)中找到模型，按对应评测集生成 GT。多个模型可以复用同一份 GT，前提是评测图片、样本 ID 和模型输出的类别编号相同。GT 的每一行记录一张图片。例如 `{"sample_id":"cat/001","target":0}` 对应推理输入目录下的 `cat/001.jpg`。多属性模型的 `target` 按分类头保存，例如 `{"age":3,"gender":1,"race":1}`。

从项目根目录运行转换命令，`--output` 指定 GT 的保存位置。例如 CIFAR-100 的测试集标签是 `fine_label`。下例同时导出推理图片，让图片名与 GT 的 `sample_id` 对齐。

```bash
python -m src.evaluation.classification.benchmarks.parquet_images \
  --shards /project/dataset/datasets_171_200/cifar100/raw/cifar100/test*.parquet \
  --image-column img --labels fine_label \
  --export-images outputs/cifar100/images --output outputs/cifar100/gt.jsonl
```

在推理配置中填写 `input.image_dir` 为上述 `images` 目录并设 `recursive: true`。在 `configs/evaluation.json` 中把 `ground_truth` 填为 `outputs/cifar100/gt.jsonl`，把 `predictions` 填为本次推理的输出路径，再运行 `python evaluate.py --config configs/evaluation.json`。全量评测时，核对 `scored_samples` 与所选评测范围的图片数。

- **Parquet、FER 和 HVPD** 的 `--export-images` 参数可以在第一次准备数据时导出图片。在已按相同命名规则导出图片时，只需生成 GT。Parquet 转换使用 `pyarrow`。
- **ImageNet-1K** 原始 CSV 使用不带扩展名的图片名。使用平铺的验证图片目录。若模型输出 21K 或 22K 类，按模型清单使用相应的标签映射或已有标注。
- **Oxford-IIIT Pet** 的七个二分类模型使用 `species`，即猫为 0、狗为 1。**SPIDER** 使用 `metadata.json` 的中心切块名，同 `src.data.spider_tiles` 选择相同的 split。
- **旧交付包的标注**可以来自标注索引 `indices/*.jsonl` 或 `annotations.json`。转换只读真实标签。用 `--image-dir` 检查输出 ID 与本次推理的图片是否一致。对于 `dataset/foo/test/cat/123.jpg`，若输入根目录是 `test`，添加 `--strip-prefix dataset/foo/test`。对于 Parquet 行号、经过旋转或重新命名的图片，使用导出图片时记录的 CSV，表头为 `source_id,file_name`，然后添加 `--id-map files.csv`。`file_name` 相对推理输入目录，例如 `cat/123.png`。原始行号对应哪张图片应由导出数据的流程确定。

清单中的样本数反映 MX 上该次交付的具体划分，有些是小样本或替代评测集。新建 benchmark 时，可用本目录已有的同格式转换器，或实现原始标签读取并输出相同的 JSONL。[分类 GT 样例](../ground_truth.example.jsonl)
