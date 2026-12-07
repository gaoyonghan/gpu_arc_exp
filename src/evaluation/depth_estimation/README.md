# 离线深度评测

[evaluate.py](../../../evaluate.py) 根据 task 调用 [evaluator.py](evaluator.py) 的 evaluate(config)。它读取预测和 GT 两份 JSONL，按 sample_id 对齐，要求两边覆盖相同的样本，再根据 benchmark 查 TARGETS 读取真实深度和有效区域。数据清单由[两个 benchmark 工具](benchmarks/README.md)生成。

| benchmark | 真值与有效区域 |
|---|---|
| diode_val | 读取米制深度和传感器有效掩码，保留 0.6–350 m 的有限深度值。 |
| nyuv2_test | 读取公开清单第二列原始深度 PNG，从毫米转为米，采用行 45:471、列 41:601 的切片，保留 0.001–10 m。 |

[metrics.py](metrics.py) 在每张图的有效区域拟合尺度和偏移。relative_depth 在深度域拟合，relative_inverse_depth 在逆深度域拟合，按协议范围截断并换算到米。该口径用于相对预测。metric_depth 直接按米制值截断并评分，不使用 GT 拟合。当前验收关注 abs_rel 和 delta1。

| 字段 | 单张图的计算 | 解释 |
|---|---|---|
| abs_rel | 逐像素绝对误差除以真实深度，再求均值 | 越低越好 |
| delta1 | 预测与真值的比值及其倒数都小于 1.25 的有效像素占比 | 越高越好 |

结果按图等权平均，写入评测配置的 output。接入新数据集时，在 benchmarks 中提供可重建的清单转换，在 evaluator.py 登记 GT 读取和有效区域。新增误差指标时修改 metrics.py，并在 evaluation.json 的 metrics 中选用。

## 接入新的有标注数据集

以一个同时提供 RGB、米制 NPY 深度和有效像素掩码的数据集为例。假设 RGB 根目录是 `assets/datasets/MyDepth/rgb/`，其中一幅图的相对路径为 `room/a.png`。按以下步骤接入：

1. 在 `benchmarks/` 中增加一个索引生成脚本，按公开的测试划分枚举 RGB，检查配对标注存在。若自行划分，随脚本公开生成规则。由同一组样本生成 `images.txt` 和 `ground_truth.jsonl`。前者每行填写一个唯一的 RGB 相对路径；后者每行是一个 JSON 对象。例如，若清单位于 `assets/datasets/MyDepth/`，一行可以写成：

```json
{"sample_id":"room/a.png","depth_path":"depth/room/a.npy","mask_path":"mask/room/a.npy"}
```

2. 在 [evaluator.py](evaluator.py) 为新协议登记 `TARGETS["mydepth_test"]`。对应函数接收 `(root, row)`，其中 `root` 是 GT 清单所在目录。函数返回 `(depth_m, mask, min_depth, max_depth)`。深度以米计，深度与掩码在去除单元素维度后须与预测的二维像素网格一致。上下限、裁剪和掩码按新数据集的评测协议确定。可参考 `diode_target` 的 NPY 读取，或 `nyuv2_target` 的单位换算与裁剪。
3. 在 `inference.json` 将 `input.image_dir` 指向 RGB 根目录，`input.image_list` 指向生成的 RGB 清单；在 `evaluation.json` 填写新协议名、GT 清单及对应的预测清单。先在少量配对图像上验证单位、空间对齐和样本数，再运行完整划分。加入批量计划时，用同一协议名作为 `datasets` 的键和 job 的 `benchmark`。[运行配置](../../../configs/README.md)

没有像素级深度真值的数据仍可运行推理。只有点对远近标签或视频时序标签时，验收所需的输入和指标另行定义。
