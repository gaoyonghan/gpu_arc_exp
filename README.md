# 目标检测推理与评测

[模型注册表](registry/models.json)列出 61 个检测模型。每条记录指向模型自己的 `model.json`。其中 `lineage` 选择执行流程，其他字段声明网络、输入处理和输出解码。权重和评测图片由用户提供。

在相应模型的运行环境中，按 [inference.json](configs/inference.json) 填入模型、权重路径和图片目录后运行推理。需要评测时，在 [evaluation.json](configs/evaluation.json) 中填入 COCO bbox 标注路径和类别映射，并将 `predictions` 指向上一步的输出。示例使用 Table Transformer，类别映射需与实际标注一致。

```bash
python run_inference.py --config configs/inference.json
python evaluate.py --config configs/evaluation.json
```

检测组件在 `src/lineages/detection/components/` 中实现。每个谱系的 `pipeline.py` 负责初始化模型，并规定一批图片如何从输入变成检测框。

| 谱系 | 模型数 | 调用流程 |
| --- | ---: | --- |
| `multiscale_detection` | 32 | 多尺度检测头生成候选框，按配置解码、筛选并还原坐标。 |
| `query_box_detection` | 20 | 对每个查询或检测 token 的类别分数与框一起解码。 |
| `prompt_conditioned_detection` | 3 | 将图片和文本提示一起送入网络，将输出与提示类别对齐。 |
| `shared_image_template_boxes` | 5 | 每批只编码一次图像和生成一次候选框，逐模板计算类别分数，再合并。 |
| `geometry_detection` | 1 | 准备图像和相机内参，按提示运行含几何分支的网络，输出二维评测所需的框。 |

标准 DETR 由加载组件组装主干、查询嵌入、编码器、解码器和检测头。三个 Nemotron 模型由加载组件组装 YOLOX 的特征金字塔和检测头。其余架构按配置调用相应的网络构造器，或从整模型权重和已导出的计算图恢复。Transformers 配置在 `model.json` 的 `network` 字段中。`weights.binding` 声明权重如何绑定。其中 11 个模型逐键严格加载本地权重，16 个模型使用发布方的绑定方法处理其参数命名和共享权重。ONNX 文件已经包含计算图，运行时直接加载。普通图片输入使用 `input.image_dir`。如需从多个目录或 zip 包读取图片，可将 `input.image_manifest` 设为 JSONL 路径，每行指定图像键和像素来源，例如：

```jsonl
{"file_name":"001.jpg","path":"/data/images/001.jpg"}
{"file_name":"002.jpg","archive":"/data/images.zip","member":"images/002.jpg"}
```

使用原生矩形验证配置的 YOLO 模型会按图像宽高比分批，批大小影响填充尺寸。复现归档协议时，4、7、18、20、21、29、33、60 号使用 `runtime.batch_size=16`，12、34、46、47 号使用 1。模型只读取图片。若原数据加载器使用了重命名文件，可在清单的 `sort_key` 中保留原排序文件名，便于在宽高比相等时重建同一批。

推理结果每图一行，`detections` 中每个框包含模型的 `class_id`、`score` 和原图像素坐标 `bbox_xyxy`。图文模型在 `request.categories` 中接收有序提示词。OWL 模型对一批图像计算一次图像特征和候选框，再用七个模板的分类结果平均 logits。WildDet3D 可在 `request.intrinsics` 接收 3×3 相机内参，按类执行 NMS 时可用 `request.prompt_batch_size` 控制每次送入模型的提示词数。ONNX 模型使用 `runtime.backend="onnxruntime"`，其余模型使用 `torch`。

`evaluate.py` 在推理结束后读取 COCO bbox 标注和预测。检测评测配置包含 `task`（`detection`）、`benchmark`、`ground_truth`、`predictions`、`metrics`（如 `["AP", "AP50"]`）和指标 `output` 路径。评测器按 `file_name` 对齐图片，检查重复或缺失的预测行。模型类别与数据集编号不同时，`category_mapping` 显式指定模型编号到 COCO 类别编号的映射。空预测图也须保留一行。
