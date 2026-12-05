# DETR 检测示例

将 `inference.json` 中的 `model_path` 指向包含权重、`config.json` 和处理器配置的本地 DETR 模型目录。将 `input.image_dir` 指向待检测的图片。在项目根目录运行以下命令。

```bash
python run_inference.py --config configs/detection/inference.json
```

`score_threshold` 控制保留分数高于多少的框。示例使用 0.0 以保留 AP 评测需要的候选框。预测文件每张图一行，`file_name` 是相对输入目录的图片路径。`detections` 中的每个框包含模型原生 `class_id`、置信分数 `score` 和原图像素坐标 `bbox_xyxy`（左、上、右、下）。没有检测框的图片保留一行，`detections` 为空列表。

需要评测时，将 `evaluation.json` 的 `ground_truth` 指向这批图片的 COCO instances JSON，然后运行评测入口。

```bash
python evaluate.py --config configs/detection/evaluation.json
```

评测按 `file_name` 对齐，覆盖 GT 中的全部图片。类别使用模型类别编号。这个 DETR 权重的有效 COCO 类别编号与 COCO 2017 GT 一致。使用其他标注时，先将类别编号对齐，并令 `images[].file_name` 与预测文件中的相对路径一致。评测器只对 GT 定义的类别打分，输出 COCO 边界框 AP 与 AP50，范围为 0 到 1。
