# 检测模型配置与执行契约

`registry/models.json` 将模型 ID 映射到任务和配置路径。`src/registry.py` 读取 `model.json` 中的 `lineage`，再实例化谱系。`src/pipeline/detection.py` 负责读图、分 Batch 和写 JSONL。谱系负责组织张量、候选索引和几何信息。组件负责各自的计算。

组件用 `{"type": "函数名", "kwargs": {...}}` 声明。`components/registry.py` 的 `bind_operation` 检查实参并绑定配置。`configured_steps` 用于单值顺序操作。`bind_slots` 用于 Boxes、Scores、Indices 等需要多个参数的具名调用位置，由谱系规定其输入、输出和执行顺序。现有扁平步骤参数仍可读取。`kwargs` 与同层扁平参数混用会报错。注册入口拒绝未声明的顶层字段，也拒绝同时配置 `weights` 和 `checkpoint`。

| 字段 | 消费者与用途 |
| --- | --- |
| `lineage` | `src/registry.py:build_lineage` 选择谱系。 |
| `components` | Multiscale 的 `load_runtime`、`bind_preprocessor` 和 `bind_postprocessor` 选择处理契约。Query 的 `onnx_detr` 选择固定 Batch 图路径。Prompt 的 `text_detector` 定义文本提示接口。 |
| `network` | `load_configured_network` 绑定构造器。HF 走 `from_config`。组装 DETR 走 `QueryDetector`。YOLOv10 张量权重模型走 `build_yolov10`。Nemotron 保留特征金字塔和检测头组装，WildDet3D 保留其本地网络配置。 |
| `weights`、`checkpoint` | `bind_checkpoint` 依次执行 `reader`、`extract`、`transforms`、`bind`。`weights` 保持现有张量权重配方兼容，YOLOv10 张量路径通过 `checkpoint` 绑定传入的单一文件。 |
| `serialized` | 可信序列化 YOLO 和 YOLOE 的本地工件摘要。恢复前比对 SHA-256。YOLOE 分别读取检测、文本和对齐工件，并绑定词表和融合检测头。 |
| `preprocess`、`batch` | 图像步骤由 `configured_steps` 或 `bind_slots` 绑定。Batch 由对应谱系调用，负责构造张量、像素 Mask、矩形批尺寸等。 |
| `batch_policy` | Multiscale 的原生 Batch、按宽高比分组、逐图图执行策略。 |
| `text`、`fixed_inputs`、`geometry_network` | Prompt 与 OWL 的模板和 tokenizer 配置，ONNX DETR 固定输入，WildDet3D 几何网络配置。 |
| `forward` | `components/predictors.py` 的 `forward`、`run_graph` 或特定公开调用函数。 |
| `postprocess` | 候选提取、激活、筛选、NMS、反变换和结果格式的具名位置。谱系保留相关候选框、分数、标签与索引的对应关系。 |
| `options` | ONNX DETR 导出图的相对路径。Multiscale 的 Torch 包装器也可读取 `half`。 |

Geometry 的图像尺寸按 `(height, width)`，填充边按 `(left, top, right, bottom)`。`preprocessors.Geometry` 保存原尺寸、Resize 后尺寸、画布、Pad 及原生 `ratio_pad`。各谱系通过其准备阶段交付坐标还原所需的信息。YOLOv5 Rect、普通 YOLO 和 ONNX YOLO 的原生逆变换有不同的比例和取整约定，保留各自实际计算出的比例与偏移。

| 谱系 | 数量 | 共享流程 |
| --- | ---: | --- |
| `multiscale_detection` | 32 | Tensor 或 ONNX 图，矩形或固定画布，按原生输出布局提取候选。 |
| `query_box_detection` | 20 | Query 分数与归一化框，支持逐 query 选类、全局 Top-K、Mask 或阅读顺序。 |
| `prompt_conditioned_detection` | 3 | 将文本与图像同时送入模型，对齐提示类别并还原检测框。 |
| `shared_image_template_boxes` | 5 | 同一批图片共享视觉特征和框，按模板产生分数并合并。 |
| `geometry_detection` | 1 | 使用相机及深度相关中间数据，输出原图坐标下的二维检测结果。 |

可运行的完整 `model.json` 可从注册目录选取。五个谱系分别可参考 `Ultralytics/YOLOv8`、`facebook/detr-resnet-50`、`IDEA-Research/grounding-dino-tiny`、`google/owlv2-base-patch16`、`allenai/WildDet3D`。特殊加载参考 `jameslahm/yolov10n`、`jameslahm/yoloe`、`nvidia/nemotron-page-elements-v3`、`unity/inference-engine-yolo` 和 `Xenova/detr-resnet-50`。

接入新模型时，先核对现有谱系的网络输入与输出是否可用，再新增注册项和 `model.json`。输入图片、模型工件路径、设备、Batch、置信度阈值和用户提示属于 `inference.json`。GT、Benchmark、类别映射和输出指标属于 `evaluation.json`。Torch 与 ONNX 共用请求中的设备语义。ONNX GPU 请求遇到缺失或无法初始化的 Provider 会明确失败。部分 ORT 版本仍可能在同一个 GPU session 中分配 CPU 节点。Unity 图后处理需要 CPU PyTorch/Torchvision，Xenova 的图后处理使用 NumPy。
