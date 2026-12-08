# 从数据集生成分割 GT

在项目根目录激活 venv，运行对应数据集的标注转换脚本。把 `--output` 指定的 JSONL 路径填入 `configs/evaluation.json` 的 `ground_truth`，把推理生成的 JSONL 路径填入 `predictions`。以下命令使用 SegFormer-B0 和 Cityscapes 验证集的默认路径。 [评测配置](../../../../configs/evaluation.json)

```bash
python -m src.evaluation.segmentation.benchmarks.cityscapes \
  --labels-dir ../../dataset/Cityscapes/gtFine_trainvaltest/gtFine/val \
  --output model/nvidia__segformer-b0-finetuned-cityscapes-1024-1024/result/cityscapes-val/ground_truth.jsonl
python evaluate.py --config configs/evaluation.json
```

从项目根目录运行时，省略 `--labels-dir` 会使用上面的 Cityscapes 验证集路径。后续接入数据集时，标注目录参数和示例命令使用从项目根目录出发的 `../../dataset/<数据集名>/<标注目录>`。

每条标注记录包含 `sample_id` 和 `target.mask`。推理对应使用 `predictions.mask`。两个字段都指向相对于各自 JSONL 所在目录的 JSON 文件。`sample_id` 取图片相对于输入目录或 ZIP 内的路径，保留子目录并去掉扩展名。Cityscapes 转换器把 `city/xxx_gtFine_labelIds.png` 对应到 `city/xxx_leftImg8bit`。[Cityscapes GT 示例](../../../../model/nvidia__segformer-b0-finetuned-cityscapes-1024-1024/result/cityscapes-val/ground_truth.jsonl)

标注掩码直接写到 `ground_truth_masks/` 下，文件路径沿用 `sample_id` 的目录结构，例如 `ground_truth_masks/frankfurt/xxx_leftImg8bit.json`。

预测和标注转换共用 `sample_id()` 生成样本 ID。普通文件名和子目录沿用数据集原名。Roboflow 导出名去掉 `.rf.<哈希>` 后缀，PPM-100 的 Flickr 命名保留数字照片 ID。目录或文件名尾部的 UUID 和长十六进制后缀同样会去掉，完整的 UUID 或长哈希名缩为 `sample_` 加前 8 个字符。样本名简化后仍须在同一子目录内唯一。

像素掩码 JSON 带有 `encoding: "zlib+base64"`、`shape`、`axes`、`dtype`、`order` 和 `data`。实例掩码 JSON 带有 `encoding: "coco_rle"`、`shape` 和 `instances`，每个实例保留类别、RLE 掩码和面积。标注实例带有 `iscrowd`，预测实例带有 `score`。

**用自选子集时可沿用同一份 GT。** 保留推理图片相对于输入根目录的路径，在评测配置中添加 `"allow_partial": true`。评测只对两个 JSONL 中共有的 `sample_id` 评分，结果中的 `coverage.scored_samples` 表示实际配对的样本数。

**类别编号应与预测对齐。** Cityscapes 转换时将官方 `labelIds` 映射到模型使用的 `trainId`，例如道路从 7 映射到 0，忽略像素映射为 255。[Cityscapes 标签映射](cityscapes.py)

## 根据原始标注选择入口

```bash
python -m src.evaluation.segmentation.benchmarks.cityscapes --help
```
基于冻结清单的数据集从 `ground_truth_source.dataset_root` 读取 `evaluation_samples.jsonl`，并按 `split` 与 `protocol` 转换标签。先手动填写 `configs/evaluation.json` 中的 `benchmark`、`ground_truth` 和 `ground_truth_source`，再用 `--config` 传入该文件。

| 标注类型 | benchmark 模块 |
| --- | --- |
| 多类语义 | `ade20k`、`atr`、`celebamask_hq`、`cityscapes`、`fashion`、`oxford_iiit_pet`、`semanticdrone` |
| 二值、抠图和提示分割 | `animeseg`、`busi`、`casia2`、`chase_db1`、`cvc_clinicdb`、`df2023`、`dis5k`、`p3m_10k`、`phrasecut`、`ppm100`、`teeth`、`toonout`、`uki_flood` |
| 实例与全景 | `coco`、`manga109`、`pcb_defect`、`pothole` |
| 体数据与时序 | `camus`、`msd_task09_spleen`、`octa` |

```bash
python -m src.evaluation.segmentation.benchmarks.ade20k --config configs/evaluation.json
```

多维掩码的 `axes` 为 `ZYX` 或 `TYX`。COCO 全景掩码保留分区 ID、`segments_info`、投影到类别的掩码及实例列表。带真实标签提示的 BUSI 和 CAMUS 模型按各自配置读取框提示或舒张末期掩码。评测仍读取独立生成的 GT。

接入新的数据集时，在本目录添加对应的标注转换模块，复用 `write_gt()` 写出掩码 JSON 和标准 JSONL。说明模块读取的原始文件、`sample_id` 如何与推理图片对应，以及类别编号和忽略像素的约定。标签映射在对应的转换脚本中完成。[统一写出函数](../ground_truth.py)
