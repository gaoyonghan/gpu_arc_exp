# 从数据集生成分割 GT

在项目根目录激活 venv，运行对应数据集的标注转换脚本。把 `--output` 指定的 JSONL 路径填入 `configs/evaluation.json` 的 `ground_truth`，把推理生成的 JSONL 路径填入 `predictions`。以下命令使用 SegFormer-B0 和 Cityscapes 验证集的默认路径。 [评测配置](../../../../configs/evaluation.json)

```bash
python -m src.evaluation.segmentation.benchmarks.cityscapes \
  --labels-dir ../../dataset/Cityscapes/gtFine_trainvaltest/gtFine/val \
  --output model/nvidia__segformer-b0-finetuned-cityscapes-1024-1024/result/cityscapes-val/ground_truth.jsonl
python evaluate.py --config configs/evaluation.json
```

每条记录包含 `sample_id` 和 `target.mask`。`sample_id` 与推理图片相对于输入根目录的路径一致，保留子目录并去掉扩展名。Cityscapes 转换器将 `city/xxx_gtFine_labelIds.png` 对应到 `city/xxx_leftImg8bit`。`target.mask` 是原始标注 PNG 相对于 `ground_truth.jsonl` 所在目录的路径。 [分割 GT 示例](../ground_truth.example.jsonl)

**用自选子集时可沿用同一份 GT。** 保留推理图片相对于输入根目录的路径，评测时传入 `--allow-partial`，只对两个 JSONL 中共有的 `sample_id` 评分。结果中的 `coverage.scored_samples` 表示实际配对的样本数。

**类别编号应与预测对齐。** Cityscapes 的 GT 索引引用官方 `labelIds` 掩码。评测读取掩码时将原始 ID 映射到模型使用的 `trainId`，例如道路从 7 映射到 0，忽略像素映射为 255。 [Cityscapes 标签映射](cityscapes.py)

## 根据原始标注选择入口

```bash
python -m src.evaluation.segmentation.benchmarks.cityscapes --help
```

| 手头的数据 | 入口和用法 |
| --- | --- |
| Cityscapes 精细标注 | 使用 `cityscapes`。将 `--labels-dir` 指向 `gtFine` 下的具体划分，例如 `gtFine/val`。脚本递归查找 `*_gtFine_labelIds.png`，并保留城市子目录。推理使用对应划分的 `leftImg8bit` 图片。 |

接入新的数据集时，在本目录添加对应的标注转换模块，复用 `write_gt()` 写出标准 JSONL。说明模块读取的原始文件、`sample_id` 如何与推理图片对应，以及类别编号和忽略像素的约定。若数据集使用不同的像素标签规则，在评测入口中接入对应的标签映射。 [统一写出函数](../ground_truth.py)
