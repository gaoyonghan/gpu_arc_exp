# 检测框架首版结构

## 目标

本目录是在分类项目的 `classification-task-gaoyonghan` 分支基础上建立的检测开发分支。任务入口、模型注册、运行配置、运行时和评测入口沿用同一个项目；检测单独实现 task pipeline、lineage pipeline、四类组件和检测评测器。

模型记录中的 `task` 决定进入哪个任务入口，`lineage` 决定使用哪种原始 Forward 输出契约。模型差异由 `model.json` 中的组件类型和参数表达。组件不检查模型 ID，也不根据仓库名选择完整流程。

## 目录与调用关系

```text
run_inference.py
  └─ registry/model_registry.json: task=detection, lineage=...
      └─ src/pipeline/detection.py                 # 文件枚举、批处理、结果写出
          └─ src/lineages/detection/pipeline.py    # 统一阶段顺序
              ├─ components/loaders.py             # 构造/加载模型和权重
              ├─ components/preprocessors.py       # 配置驱动的图像/提示输入
              ├─ components/predictors.py          # 调用 Forward 或生成接口
              └─ components/postprocessors.py      # 从原始输出形成预测

evaluate.py
  └─ src/evaluation/registry.py                    # task=detection 路由
      └─ src/evaluation/detection/evaluator.py     # 独立评测预测文件
```

```text
model.json ──选择四阶段组件与 kwargs──> lineage pipeline
inference.json ──提供权重目录、输入、设备、批量大小、输出──> task pipeline
predictions.jsonl ──独立交给 evaluation.json ──> 指标文件
```

分类与检测共用同一套 CLI、顶层推理配置字段和注册表入口。每个任务的模型组件配置内容可以不同，因为分类分数和检测框的中间数据契约不同；共同点是都由配置选择组件、Pipeline 负责阶段顺序。

## 四个首版谱系

首版按原始模型输出/执行契约划分，模型名称和架构商标不作为分支条件。

| 谱系 | 主要输出契约 | 首版示例 |
| --- | --- | --- |
| `query_set_detection` | 一组 query 对应类别分数与候选框 | `facebook/detr-resnet-50` |
| `dense_prediction` | 密集候选张量，需要按配置解码候选 | `Ultralytics/YOLOv8` |
| `sequence_grounding` | 模型生成文本序列，并由解析步骤映射到区域候选 | `omlab/VLM-FO1-3B-v01` |
| `three_d_detection` | 同时输出 2D/3D 框及其分数、类别 | `allenai/WildDet3D` |

同一个检测 Lineage Pipeline 类负责四个谱系的共同阶段调用。注册表仍然记录不同 lineage，便于模型归类、校验和后续独立演进。NMS、坐标变换、激活函数等属于配置选择的操作，不是新的谱系划分依据。

## 模型配置

模型配置位于 `registry/detection/<模型ID>/model.json`。每个配置声明 `loader`、`preprocessor`、`predictor`、`postprocessor`，其中像素和结果变换按 `steps` 顺序执行。新增模型优先复用现有操作，只添加注册项和 JSON 配置；确有一类模型可复用的新操作时，才增加公共组件。

检测和分类共用 `configs/inference.json` 与 `configs/evaluation.json`。注册表中的 `task` 路由到对应任务。模型默认阈值、候选数等算法参数放在相应的 `model.json`；用户本次提供的图片、提示文本和模型输入元数据放在共享推理配置的 `input` 字段。

推理入口示例：

```bash
python run_inference.py --config configs/inference.json
```

评测独立运行：

```bash
python evaluate.py --config configs/evaluation.json
```

推理配置中的 `model_path` 必须指向本机已准备好的权重目录或文件。代码仓库不包含模型权重或数据集。默认检测评测器当前支持 COCO bbox `AP`、`AP50`；其他任务的预测/标注协议还需要各自的 evaluator。

## 四个样例的边界

- DETR 样例使用 Transformers 加载器，配置声明 resize、归一化、batch padding、logit softmax、背景类移除、query 候选选择及坐标变换。
- YOLO 样例使用 Ultralytics 读取 checkpoint 中的 PyTorch 模型对象，预测阶段调用模型 Forward，不调用 Ultralytics 的完整 `predict()` 流程。
- VLM-FO1 样例需要调用方提供 prompt 和每张图对应的区域候选 `bbox_list`；它不负责产生候选区域。加载、预处理和文本输出解析依赖模型仓库提供的 Python 模块，因此需在包含这些模块和权重的环境验证。
- WildDet3D 样例依赖其官方构造与图像预处理接口，并按 batch size 1 处理。此样例先验证 lineage/组件接入边界，官方预处理内部尚未拆成通用像素操作。

因此，四个模型配置和组件绑定测试证明的是框架路由及组件配置能够构建，不等同于四个模型已通过真实权重推理或 AP 验收。真实运行还需要模型依赖、权重、输入数据，以及该模型对应的输入元数据。

## 当前验证范围

- 检测任务可通过共享入口根据注册表 `task` 路由。
- 四个 model.json 可加载，并可绑定四阶段组件。
- Query-set、dense-prediction 和 3D 格式化已用固定合成输出覆盖基础数据契约。
- 当前环境没有 PyTorch、Transformers、Ultralytics、ONNX Runtime 或 pycocotools，因此这里没有执行真实模型加载、推理或 COCO 评测。

下一步应在 MX 环境补齐各样例的真实依赖及权重路径后逐个跑端到端；根据结果再完善配置和通用操作，不提前声称其余检测模型已接入。
