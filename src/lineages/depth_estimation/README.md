# 单图深度预测

[pipeline.py](single_image_depth/pipeline.py) 构建一次模型，对独立 RGB 输入执行本地预处理、组批、上游调用和深度恢复。predict_batch 按原输入顺序交还二维数组。任务入口负责读图、预热、保存预测和计时摘要；benchmark 负责 GT、有效掩码和评分。

| 调用 | 权重数 | 输入输出及计时范围 |
|---|---:|---|
| tensor_forward | 13 | 9 个 HF 网络使用 pixel_values，原生 Depth Anything V1/V2 接受位置参数。计时单次网络前向。batch 模式按预处理张量形状分组。 |
| da3 | 3 | 每张图作为一个独立视图，分辨率传给 inference，计时包含上游内部处理。 |
| depth_pro | 1 | 原生 infer 估算焦距并返回米制深度。 |
| marigold | 3 | 每图独立生成器，ensemble 和尺寸选项传入完整 Diffusers 管线。 |
| lotus | 1 | Lotus 管线接收深度任务嵌入和固定时间步。 |
| depthcrafter | 1 | 专用 U-Net 与 SVD 基础管线组合，以单帧序列评测空间深度。时序一致性需另设视频任务。 |

任务层按注册索引选择 single_image_depth。谱系只组织独立 RGB 样本的执行顺序。组件按以下职责供谱系调用。

| 组件 | 配方字段与职责 |
|---|---|
| [loaders.py](components/loaders.py) | loader 选择构造函数。只导入所选模型的上游包，V1/V2 共用 checkpoint 装载。 |
| [preprocessors.py](components/preprocessors.py) | preprocess 指定顺序，将 RGB 转为模型所需输入。 |
| [predictors.py](components/predictors.py) | call 确定被调用的方法及其参数，并声明精度与计时范围。谱系在计时区间内执行该方法。 |
| [postprocessors.py](components/postprocessors.py) | postprocess 取出当前样本并恢复原图网格上的二维深度图。 |

DPT 的调用是一次网络前向。Marigold 的调用包含上游编码、迭代去噪和解码。DepthCrafter 的单帧模式将一幅 RGB 包装成长度为一的序列。这些模型共用外层流程，摘要仍分别标记测量范围。若要在项目内组织连续帧、联合多视图或跨阶段传递中间状态，需要为对应数据流增加谱系。

注册方法见[模型配置](../../../registry/README.md)，下载命令、公开 revision 和上游源码见[资产清单](../../../assets/model-sources.md)。独立图像、单次上游调用、每图一张输出的模型可以沿用此流程。需要跨图状态、前一帧输出或场景级联合结果时，应另行定义输入组织、状态生命周期和结果配对。
