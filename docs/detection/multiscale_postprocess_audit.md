# Multiscale 后处理基线核对

基线：`87aeb33`。本文件记录代码实际行为，不表示新机制或数值等价性已完成。模型逐项归组见下表。来源：`components/configured_yolo.py` 的 `decode_boxes`、`components/yolov5_rect.py` 的 `decode_image` / `decode_batch`，以及 `components/nemotron_boxes.py` 的 `decode`；具体操作参数以各模型 `model.json` 的 `postprocess.operations` 为准。

| 顺序 / 操作 | 输入 → 输出 | 调用及参数 | 覆盖范围与差异 |
|---|---|---|---|
| 1 输出解包 | batch tensor、tuple 或 dict → 预测 tensor；mask 路径还提取 prototypes | `output[0]`；one-to-one dict 取 `one2one`；mask 路径依返回结构取 prototypes | configured YOLO 27；YOLOv5 2 在 batch 解包；Nemotron 的 forward 已取首项 |
| 2 one-to-one 解码 | 非 6 列输出 → xyxy、score、label | 发布方 `v10postprocess`，`max_det`，再 `convert_boxes` | 3 个 one-to-one；6 列直接使用，不能重复解码或 NMS |
| 3 objectness 初筛 | 候选行及第 4 列 → 保留行 | `threshold_mask`，请求阈值 | objectness 1、YOLOv5 2；在类别得分相乘之前 |
| 4 合并分数 | class scores、objectness → 相乘分数 | `combine_objectness` | objectness 1、YOLOv5 2、Nemotron 3；Nemotron 先取每行最佳类别再相乘 |
| 5 选择候选 | 类别分数 → scores、候选索引、labels | `positive_candidates`（multi_label 由配置给出）；Nemotron 用 `best_per_query` 后按固定阈值筛选 | 非端到端 YOLO、YOLOv5、Nemotron；必须保留候选与 mask 系数的索引关系 |
| 6 转框 | cxcywh → xyxy | `convert_boxes`，由配置指定格式 | 非端到端路径；YOLO 在转换后转 float32，YOLOv5 在转换并按候选索引选择后转 float32 |
| 7 候选上限 | scores → 排序索引 → 对齐后的 boxes/scores/labels/indices | YOLO 超过 30000 时 descending argsort 截断；YOLOv5 使用配置 `rank_indices`、`max_candidates` | 非端到端 YOLO 和 YOLOv5；排序行为不同，不能无条件替换 |
| 8 NMS | boxes/scores/labels → keep 索引 | `class_nms`，IoU、类别偏移或 agnostic 由配置确定；再按 `max_det` 截断（Nemotron 不做该截断） | 非端到端 YOLO、YOLOv5、Nemotron；端到端和 one-to-one 不额外 NMS |
| 9 端到端筛选 | 已解码 rows → boxes/scores/labels | 可选 `threshold_mask`，再截取前 `max_det` | end-to-end 2、one-to-one 3；部分 one-to-one 不按请求阈值筛选 |
| 10 坐标还原、裁剪 | boxes、gain、pad、原图尺寸 → 原图 xyxy | YOLO/YOLOv5 `undo_letterbox` → `clip_xyxy`；Nemotron 按画布与原图尺寸计算 gain 后除以 gain → clip | 全部 32；两类 geometry 契约不同 |
| 11 mask 有效性 | 系数、prototypes、还原后的 boxes → masks → valid | `project_masks`、`native_mask_geometry`（调用发布方 scale/crop）、`nonempty_mask` | mask 路径 1；只保留非空 mask 对应的检测，输出本身不含 mask |
| 12 类别阈值和尺寸过滤 | boxes/scores/labels → 保留候选 | Nemotron 先过滤最小框尺寸，再按固定或逐类别阈值筛选 | Nemotron 3；与用户请求阈值分属不同阶段 |
| 13 阅读顺序 | boxes、labels、类别名称 → 排序索引 | 可选 `reorder_groups`；先归一化框，host 端排序后还原 | Nemotron 中配置该操作的模型；保持原分组和稳定顺序 |
| 14 导出 | boxes/scores/labels → JSON 行 | 部分模型先坐标取整；`round_export` 或 `.tolist()`，最后 `detection_rows`；Nemotron 最后按请求阈值筛选 | 全部 32；round_export 先转中心 xywh 并做 Python round，其结果不可用简单坐标 round 替代 |

## 模型覆盖清单

| 旧路径 | head | 数量 | 模型 ID |
|---|---|---:|---|
| yolo_boxes | class_scores | 20 | `AdamCodd/YOLOv11n-face-detection`, `Ultralytics/YOLO11`, `Ultralytics/YOLOv8`, `atalaydenknalbant/Yolov13`, `foduucom/plant-leaf-detection-and-classification`, `foduucom/product-detection-in-shelf-yolov8`, `foduucom/stockmarket-future-prediction`, `foduucom/stockmarket-pattern-detection-yolov8`, `foduucom/table-detection-and-extraction`, `foduucom/thermal-image-object-detection`, `iitolstykh/YOLO-Face-Person-Detector`, `jameslahm/yoloe`, `keremberke/yolov8m-protective-equipment-detection`, `keremberke/yolov8s-table-extraction`, `kittendev/YOLOv8m-smoke-detection`, `morsetechlab/yolov11-license-plate-detection`, `qihoo360/360LayoutAnalysis`, `tech4humans/yolov8s-signature-detector`, `ultralyticsplus/yolov8s`, `unity/inference-engine-yolo` |
| yolo_boxes | mask_scores | 1 | `Anzhc/Anzhcs_YOLOs` |
| yolo_boxes | end_to_end | 2 | `TommyNgx/YOLOv10-Fire-and-Smoke-Detection`, `Ultralytics/YOLO26` |
| yolo_boxes | one_to_one | 3 | `jameslahm/yolov10n`, `jameslahm/yolov10x`, `kadirnar/Yolov10` |
| rect_boxes | — | 2 | `keremberke/yolov5m-license-plate`, `keremberke/yolov5n-construction-safety` |
| yolo_boxes | objectness | 1 | `keremberke/yolov5n-license-plate` |
| yolox | — | 3 | `nvidia/nemotron-graphic-elements-v1`, `nvidia/nemotron-page-elements-v3`, `nvidia/nemotron-table-structure-v1` |

目前尚未迁移或验证新后处理。上述表格是静态代码审查，不是冻结输出对照。

## 专用脚本及生产引用（基线）

| 文件 | 当前功能 | 正式源码调用情况 |
|---|---|---|
| `configured_yolo.py` | `bind_box_operations`、`decode_boxes` | `multiscale_detection/pipeline.py` 直接导入并使用 |
| `yolov5_rect.py` | 序列化模型加载，以及 `bind_rect_boxes`、`decode_image`、`decode_batch` | Pipeline 动态导入后处理；加载实现也已存在于 `loaders.py`，本轮未判定两个实现能否删除 |
| `nemotron_boxes.py` | YOLOX 网络构造及 `bind_yolox_boxes`、`decode` | Pipeline 动态导入后处理；构造函数也存在于 `loaders.py`，本轮未判定旧实现是否可删除 |
| `onnx_yolo.py` | 图加载、图输出转 tensor | `src` 无直接导入引用；相应功能存在于 `loaders.py` 和 `predictors.py`，仍需核对外部使用与兼容性 |

`onnx_yolo` 作为 loader 标识仍由 Pipeline 使用；这不等于导入同名脚本。

## 87aeb33 之后的组件化结果

Pipeline 现在通过 `build_postprocessor(record["postprocess"])` 构建后处理器。32 份 Multiscale `model.json` 均新增 `postprocess.contract`，并在 `postprocess.operations` 中声明相应功能函数。旧的 `components.postprocessor` 字段已从这 32 份配置移除，因而 Pipeline 不再依赖 `yolo_boxes`、`rect_boxes`、`yolox` 这类旧阶段路由值。

| 配置契约 | 模型数 | 配置算子槽位与执行用途 | 保留的语义差异 |
|---|---:|---|---|
| `ultralytics_rows` | 27 | 输出头解包、分数选择、格式转换、阈值、候选排序、NMS、geometry restore/clip、mask 投影/几何/有效性、结果格式化；实际算子由各模型 `operations` 绑定 | class score、objectness、mask、end-to-end、one-to-one 的原生输出不同；end-to-end 不额外做 NMS，one-to-one 按发布方 `v10postprocess` 处理原始输出 |
| `rectangular_rows` | 2 | objectness 初筛、objectness 合分、类别选择、转换、全局候选排序、NMS、逆 letterbox、裁剪、round-export、格式化 | 保留矩形 batch 每图 geometry 和原脚本候选上限顺序 |
| `yolox_rows` | 3 | 类别取最大值、乘 objectness、初筛、box 转换、NMS、按画布比例还原、裁剪、最小尺寸过滤、类别阈值、可选阅读顺序、请求阈值、格式化 | Nemotron 的画布 geometry、最小尺寸/类别阈值顺序、归一化阅读顺序及最终请求阈值仍独立表达 |

目前算子配置采用有语义名称的输入输出槽位；槽位调用顺序由三个共享契约执行器中的数据依赖固定，配置选择每个槽位的组件和参数。执行顺序没有做成任意的 JSON 指令序列，因为候选索引、mask 系数、geometry 和 NMS keep 索引之间存在必须保持的对齐关系。若验收要求顺序也完全由配置重排，这一部分仍需后续接口设计；当前不会把“槽位可配置”误报为“任意顺序可配置”。

### 新旧对照测试

`tests/test_detection_multiscale_postprocessing.py` 使用固定随机种子构造各契约的合成张量，并通过隔离在 `tests/fixtures/multiscale_baseline/` 的 `87aeb33` 解码器逐个对照。32/32 配置均可绑定，32/32 合成输出与旧实现完全一致；覆盖检测框、分数、类别、候选筛选和排序、NMS、坐标还原、mask 有效性及输出行。该结果只证明这些合成输入上的新旧实现一致，不是 32 个真实模型输出或精度验收。

执行命令（使用本地 `object-detection-yolo-v2` 环境）：

```bash
python -B -m unittest discover -s tests -p 'test_detection_multiscale_postprocessing.py' -v
python -B -m unittest discover -s tests -p 'test_detection_multiscale.py' -v
python -B -m unittest discover -s tests -p 'test_detection_multiscale_preprocessing.py' -v
python -B -m unittest discover -s tests -p 'test_detection_postprocessors.py' -v
```

最近一次结果：后处理对照 2 项通过；Multiscale Pipeline 4 项通过；Multiscale 前处理回归 10 项通过；既有后处理组件测试 5 项通过。尚未使用真实模型权重或 GPU 输出进行验证。

### 当前调用关系与清理边界

- `multiscale_detection/pipeline.py` 直接调用共享 `build_postprocessor()`，不再导入或调用专用完整解码器。
- `configured_yolo.py` 的 `bind_box_operations()` / `decode_boxes()` 已无正式源码调用方。
- `yolov5_rect.py` 的 `bind_rect_boxes()` / `decode_image()` / `decode_batch()` 已无正式源码调用方。该文件仍包含历史模型加载实现，但 Pipeline 的加载路径由 `components/loaders.py` 及 `components/yolov5.py` 承担；本轮没有删除文件。
- `nemotron_boxes.py` 的 `bind_yolox_boxes()` / `decode()` 已无正式源码调用方。其模型构建调用已由 `components/loaders.py` 承担；本轮没有删除文件。
- `onnx_yolo.py` 本轮未改动；旧的预处理与图运行辅助仍保存在基线夹具作回归参考，正式 Pipeline 使用 `components/loaders.py`、`components/predictors.py`。
- 旧实现仅由新旧测试夹具调用，正式推理链不再调用。是否删除这些生产脚本及剩余加载兼容代码，留待专门清理任务确认。
