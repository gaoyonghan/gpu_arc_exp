# 检测谱系与实际复用边界

`model_flow_matrix.csv` 每行一个唯一模型。读一行时先看配置与权重，再看该行小样本实际进入的项目函数（按首次调用排序，多次调用合并）；这不是第三方网络层的完整调用栈。`component_map.csv` 按函数定义位置和模型 ID 去重。同一模型跑多个用例仍只计一次，注册但在该输入上未执行的分支不计。源码行号对应本次工作副本。

|谱系（数目）|共同执行流程与保留理由|差异在哪里表达|
|---|---|---|
|multiscale_detection（32）|先组装原生网络或打开图，再分别绑定像素准备、一次原生执行、结果解码。批次策略决定逐图或成批。|`components` 选择四个阶段；`batch_policy`、检测头类型、坐标、阈值、NMS 等由配置控制。YOLOX 将金字塔和检测头组装；ONNX 直接运行图；整网 checkpoint 走发布方反序列化。|
|query_box_detection（20）|图像转像素和可选 mask，一次网络调用，按 query 分数及对应框解码。|张量模型与固定单图 ONNX 的输入接口不同；激活、去背景和候选选择以模型配置为准。|
|prompt_conditioned_detection（3）|运行时类别参与编码与前向；预测须结合提示文本才能解释。|处理 Grounding DINO 的 token/短语，或 OmDet 的任务、类别与候选；普通 query 解码无法代替。|
|shared_image_template_boxes（5）|图像特征和框只算一次，逐模板计算分类 logits 后聚合。|文本模板、特征、分数变换及候选选择；循环放在谱系内，不能对每个模板独立重复图像网络并拼接框。|
|geometry_detection（1）|图像、内参及文本一起进入几何预测；提示可分批，需保持跨分批的类别编号。|使用发布方几何模型和 predictor，项目负责输入构造、调度及选取二维输出；普通二维解码无法复用这条执行链。|

本次保留五个谱系。使用同一种权重格式、激活或 Resize 方法不是划分流程的理由。共用张量操作见 `components/preprocessors.py`、`postprocessors.py` 等；通用原生前向见 `components/predictors.py`。后处理不读取 GT；评测由独立 CLI 读取预测。多卡并发回归是每个进程使用单卡，不表示每种后端都支持单模型 DataParallel。
