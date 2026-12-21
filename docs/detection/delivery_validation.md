# MX 检测验收记录

统计时间为 2026-12-09 01:34（北京时间）。检测参考基线为 `8862f7a`。61 份模型配置全部迁移，五个谱系的规模分别为 32、20、3、5、1。逐模型证据、环境及组件在[模型清单](delivery_models.csv)。新旧 AP、AP50、墙钟耗时、吞吐及失败原因在[协议明细](delivery_protocols.csv)。

| 验证 | 结果 |
|---|---|
| MX e26 自动化测试 | 36/36 通过 |
| 真权重小样本推理与评测 | 66/66 条完成，覆盖 61/61 个模型 |
| 相同小样本的新旧 AP 和 AP50 均完全相等 | 49/66 条已完成协议 |
| 独立参数对照 | 29/29 条已取得相等结果，目标 29 个可直接对照的张量模型 |
| 完整数据新旧配对 | 21/66 条完成，21 条得到双版本 AP 和 AP50，17 条指标有差异 |
| 完整数据上的双版本吞吐样本 | 21/66 条 |
| 冻结前向输出对照 | 16 条已取证 |

小样本来自 66 条项目验证协议，每条包含两张图。旧版复跑 66 条均完成。矩阵中 `match` 和 `different` 比较的是与原历史包的逐预测值是否完全一致。上表的 AP/AP50 比较使用本轮复跑的旧版值。完整数据队列使用已有 63 份协议和 3 份按原 GT 重建的 manifest，66 条共 334,573 张图次，每个版本各运行一次。待运行、失败以及只完成小样本的条目在 CSV 中有各自状态。

| 整改项 | 实现位置与验证范围 |
|---|---|
| 配置及组件 | `components/registry.py` 用 `type` 和 `kwargs` 绑定函数，检查参数和具名位置。`src/registry.py` 拒绝未知顶层字段及冲突的权重块。已确认 61 份配置可读取。 |
| 权重 | `components/loaders.py` 严格绑定张量，保留原组装 DETR 和 Nemotron。两个 YOLOv10 使用显式构造和 Safetensors；YOLOE 分开生成、安装词表和融合。序列化对象恢复前校验 SHA-256。 |
| 前处理 | YOLO 矩形尺寸、Letterbox、图通道与比例，Query 图像链与像素 Mask，以及专用相机参数均由谱系协调已绑定操作。几何契约保留各原生坐标还原所需的取整及比例约定。 |
| 后处理 | 谱系组装框、分数、索引与几何信息。`model.json` 显式绑定候选策略、阈值、NMS、还原与结果格式。OWL 保留共享图像特征及多模板推理。 |
| Runtime | `src/runtime/onnx_backend.py` 检查请求 Provider，`TorchBackend.open_session` 兼容历史 Torch 图请求。Unity 的原协议选用 CPU，图后处理需要 Torch/Torchvision。Xenova 图后处理使用 NumPy，原协议请求 GPU。 |

完整数据运行另外采集 `predict_batch` 的计时。前两批用于预热，随后最多计 30 批。Torch GPU 在每次计时前后同步，记录 PyTorch 分配器的峰值字节数。吞吐包括内存中的前处理、Forward 和后处理，推理 CLI 墙钟另计，包含载入、图片 I/O 和写盘。ONNX session 的同步调用可计墙钟，ORT 显存栏为空。参数和精度沿用每条协议的配置，Python 封装及运算量受 Batch、dtype 和环境影响。

MX 保存了矩阵、原始日志、逐图片预测、指标和对照材料。位于 `/project/runs/mx-validation/detection-delivery-dec09`。`baseline` 是 `8862f7a`，`candidate6` 用于小样本及已启动的全量队列。`final-check` 对应正式功能提交 `6b4611b`，增加顶层配置校验，并在构造 Transformers 配置时复制嵌套参数。后者修复同一构造配置被二次使用时的报错。变更后的权重对照和单测使用 `final-check`。运行复现命令如下，输出路径请指定新的目录。

```bash
cd /project/runs/mx-validation/detection-delivery-dec09
cd final-check
/opt/model-envs/e26/bin/python -B -m unittest discover -s tests
cd ..
python3 replay.py matrix.json final-check smoke-recheck --cards 5,6,7
python3 full-tools/det_full_pair.py full-matrix.json baseline final-check full-recheck --cards 5,6,7
```

单模型运行可用指定协议目录的 `run_inference.json` 和 `evaluate.json`，将两个文件中的预测和指标输出换成新的可写路径，然后使用[使用说明](../../README.md)中的两条命令。单独验证 Transformers 权重时，使用对应环境运行 `python tests/verify_detection_weights.py <包含组织和模型子目录的权重根> <模型ID>`。独立权重对照原始结果见 MX 的 `weight-final.jsonl`、`weight-retry.jsonl` 和 `weight-more.jsonl`。

`10-1`、`16-1`、`30-1` 原清单引用迁移前的目录。分别确认 1,158、419、5,544 张原图存在后，仅在本次回归目录另存修正清单，图片顺序、文件 ID 和 GT 沿用原协议。`16-1` 的首次失败及原路径保留在 `full-paired`。修正后的补跑结果另存于 `full-retry-relocated`。

小样本新旧 AP/AP50 出现差异的协议有 `17-1`, `21-1`, `23-1`, `26-1`, `41-1`, `41-2`, `41-4`, `42-1`, `48-1`, `49-1`, `53-1`, `54-1`, `57-1`, `59-1`, `62-1`, `63-1`, `66-1`。精确数值见协议表。差异需要结合旧版复跑、各阶段张量及完整数据结果判断。

| 全量差异协议 | ΔAP（新减旧） | ΔAP50（新减旧） |
|---|---:|---:|
| 03-1 | -0.000041829 | -0.000066276 |
| 08-1 | +0.000190665 | +0.000076141 |
| 09-1 | -0.000000312 | -0.000000458 |
| 12-2 | -0.000671254 | +0.000000000 |
| 17-1 | +0.000258171 | +0.000006538 |
| 19-1 | +0.000006574 | +0.000027918 |
| 22-2 | -0.000000101 | +0.000000000 |
| 33-1 | -0.000000094 | +0.000000000 |
| 34-1 | -0.000368137 | +0.000036924 |
| 37-1 | +0.000207410 | -0.000004686 |
| 41-1 | +0.000130960 | +0.000250914 |
| 41-2 | +0.000059922 | -0.000212042 |
| 41-3 | -0.000006436 | -0.000021226 |
| 41-4 | -0.000573455 | +0.000321098 |
| 46-1 | -0.000054690 | -0.000123820 |
| 48-1 | -0.000142374 | -0.000092041 |
| 52-1 | -0.000018681 | +0.000000000 |

| 协议 | 前处理张量一致 | Geometry 一致 | 旧版两次 Forward 一致 | 新旧 Forward 一致 | 冻结旧输出后，最终预测一致 |
|---|---|---|---|---|---|
| 17-1 | True | True | False | False | True |
| 21-1 | True | True | False | False | True |
| 23-1 | True | True | False | False | True |
| 26-1 | True | True | False | False | True |
| 41-1 | True | True | False | False | True |
| 41-2 | True | True | False | False | True |
| 41-4 | True | True | False | False | True |
| 42-1 | True | True | False | False | True |
| 48-1 | True | True | False | False | True |
| 49-1 | True | True | False | False | True |
| 54-1 | True | True | False | False | True |
| 57-1 | True | True | False | False | True |
| 59-1 | True | True | False | False | True |
| 62-1 | True | True | False | False | True |
| 63-1 | True | True | False | False | True |
| 66-1 | True | True | False | False | True |

完整数据回归在 MX 的 5、6、7 卡运行。队列输出 `full-paired.log`，各协议结果分别写入 `full-paired`。

最终功能快照的 6 条追加小样本中，0/6 条已完成。Xenova 的独立 NumPy 冻结输出检查见 `stage-onnx/53-1`，截至本报告待运行。

WildDet3D 使用框架配置完成图片缩放、归一化、补边和内参变换。核对 MX e30 的 `wilddet3d/inference.py` 后确认，`WildDet3DPredictor.forward` 在调用网络后执行原生候选处理，将 2D 框去补边并还原、裁到原图。当前文本路径把内部 2D 和 3D 阈值设为 0，用户请求阈值由框架应用在返回分数上，坐标只还原一次。此路径仍由发布方 Predictor 组织内部批对象及 3D 输出。

正式提交 `6b4611b` 的全量复测另用目录 `full-6b4611b`；不把 `candidate6` 的成功计入正式版本。校验器已比对 111 份源码、注册表、配置及入口文件。队列先完成现有全量，随后依次运行六条追加小样本、Xenova 冻结输出、旧路径补测及正式版全量。调度日志为 `queue_handoff_dec09.log`。正式版只复用卡号和配置匹配的旧版成功结果，同时检查两侧预测的图片数量、顺序及计分图数。

在上述 MX 验证目录运行以下命令，可随时按正式版结果生成模型清单和协议明细。`metric_match` 仅代表 AP、AP50 精确相等；`metric_difference` 应进一步定位；`pending` 不计为完成。两份 CSV 位于 `release-tables`，其中 ORT 显存无采样值时为空。

```bash
python3 full-tools/report_detection_pairs.py full-matrix.json full-6b4611b release-tables
```

正式版协议表中的 `delta_inference_wall_s`、`delta_images_per_second`、`delta_torch_peak_bytes` 分别是新版本减去同协议基线的 CLI 推理秒数、采样吞吐和 PyTorch 分配器峰值。缺少任一侧测量时对应差值留空；单侧证据文件丢失或 AP 非有限数值时该协议记为 `error`，其他协议继续统计。
