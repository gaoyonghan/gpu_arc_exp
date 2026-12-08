# 检测模型配置与执行契约

运行配置与模型配置各有用途。`configs/inference.json` 指定 `model_id`、本地权重目录、用户图片目录、设备、批量、分数阈值及 JSONL 输出。`registry/models.json` 把 ID 映射到独立的 `registry/detection/<组织>/<模型>/model.json`。加载模型时 `src/registry.py` 读取这两者，再按照 `lineage` 选择实现。评测标注不属于模型配置或推理输入；提示类别、相机信息等若为该模型所需，应作为推理请求提供。

下列字段按谱系使用。不能将某谱系的任意字段复制到另一谱系并假设相同效果。

| 字段 | 说明与实际消费者 |
|---|---|
| `lineage` | `src/registry.py:build_lineage` 选择负责建模、组装和调用顺序的类。|
| `network`、`geometry_network` | 模型构造参数；后者只用于 WildDet3D 几何网络。不属于图像张量处理步骤。|
| `weights` | 对声明通用绑定流程的网络，执行 `reader` → `extract` → `transforms`（列表顺序）→ `bind`。整网 checkpoint 或 ONNX 图使用对应加载入口。|
| `components.predictor` | 对声明并解析该字段的谱系，`forward` 调用张量模型，`run_graph` 调用 ONNX Session；两种输入契约不同。|
| `preprocess` | 列表中的每项以 `type` 指向预处理注册函数，其余键作为关键字参数，按列表顺序将前一步输出传给下一步。对象形式为对应谱系的几何、输入或归一化参数，不能当作步骤列表。|
| `pixel_mask`、`fixed_inputs` | 构造 batch 后的模型输入。Torch 的按图像生成有效区 mask 与导出图的固定 mask 是不同契约。|
| `text` | 需要提示的模型指定文本构造、模板或 tokenizer 参数；运行请求提供类别。多模板图像特征只提取一次。|
| `postprocess` | 有 `score_steps` 的谱系按声明顺序对分数操作，`select` 指定候选选择。坐标格式、阈值边界、NMS、阅读顺序等按谱系实际支持的字段提供；某些模型的候选已由导出图或原生检测头筛选。|
| `options` | 仅存放对应路径实际读取的模型参数，例如导出图相对路径或检测头的上限。运行设备、输入图片和评测数据不写在这里。|

**可复现的完整例子：** [Xenova/detr-resnet-50](../../registry/detection/Xenova/detr-resnet-50/model.json)。`onnx_detr` 打开 `options.weight` 指定的本地图。`resize_image` 保持宽高比，短边目标 800、长边上限 1333；然后 `rescale` 乘 `1/255`、按三个通道 `normalize`、`layout` 从 HWC 转 CHW。逐图运行，`fixed_inputs.pixel_mask` 是 `[1,64,64]` 的全一 `int64` 数组。`run_graph` 返回原生输出；根据 rank 与末维选择分数和框，对 logits 先 softmax、再去最后一列背景，再选每个 query 最优非背景类别。在原始图像像素坐标下输出 `bbox_xyxy`、`score`、`class_id`。改变去背景和 softmax 的先后会改变分母和筛选结果。

**怎样验证配置生效：** 运行 `python -m unittest discover -s tests -p test_detection_registry_contract.py`。测试检查注册是否遗漏、是否有多个 ID 误用同一配置文件、已登记的操作是否能接收声明的参数；另一个用例通过正式谱系构建及预测入口，以可控的图输出验证预处理参数、mask、后处理顺序、未知操作报错。此用例替换的是 ONNX session，不测权重或数值精度。

**接入边界：** 新模型只有在网络构建、权重绑定、模型输入输出以及处理顺序都与相应执行路径兼容时，才可仅添加一条注册记录和一个 `model.json`。配置检查通过不证明全部字段均被执行，也不证明最终预测、AP 或性能达标；应在同权重、同图像、同阈值下比较实际输出。
