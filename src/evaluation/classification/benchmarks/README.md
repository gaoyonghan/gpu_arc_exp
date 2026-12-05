# 从数据集生成分类 GT

每个数据集对应一个同名 Python 模块。先在[模型清单](models.md)里找到模型，按该行指定的测试划分和类别顺序生成 GT。`--output` 决定文件的保存位置。

例如，下面的命令从 PlantVillage 的彩色测试清单生成 GT，供使用同一类别顺序的三个模型共用。

```bash
python -m src.evaluation.classification.benchmarks.plantvillage \
  --split-file /project/dataset/PlantVillage/splits/color_test.txt \
  --output outputs/plantvillage_gt.jsonl
```

图片的 `sample_id` 是相对推理输入目录的路径，去掉扩展名。PlantVillage 使用 `类别目录/文件名`。准备推理输入时，按 `color_test.txt` 选取图片并保留类别目录。对于 Parquet、FER 和 HVPD，可以使用转换脚本的 `--export-images <目录>` 导出与 GT 匹配的推理图片。Parquet 需要 `pyarrow`，导出有子目录的图片时应在推理配置中启用 `recursive`。

在 `configs/evaluation.json` 中填写生成的 `ground_truth` 路径和推理生成的 `predictions` 路径，然后运行 `python evaluate.py --config configs/evaluation.json`。同一数据集在不同模型中使用不同类别顺序时，清单会列出相应的转换参数。[分类 GT 样例](../ground_truth.example.jsonl)
