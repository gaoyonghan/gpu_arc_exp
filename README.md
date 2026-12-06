# 分类推理：三个谱系

用户在 `configs/inference.json` 选择模型、权重位置、图片目录和设备。`registry/model_registry.json` 指向谱系和模型配方；每份 `model.json` 都包含 `checkpoint`、`network`、`preprocess`、`forward` 和 `postprocess`。权重和图片保留在外部目录。

| 谱系 | 配方中 `network` 的内容 | 每批执行 |
| --- | --- | --- |
| direct_score_classification | 一个分类网络 | 一次前向，取分数并排序 |
| shared_encoder_multi_head | 一个编码器、特征字段、具名分类头 | 编码一次，各头独立计算和排名 |
| dual_branch_feature_fusion | 两个具名输入及各自编码器、特征字段、融合操作、分类头 | 两条分支分别预处理和提取特征，融合后分类 |

前后处理按配方数组的顺序执行。图像解码和输出序列化在任务入口；预处理组件把多个样本组成张量，Runtime 管理设备。批处理无需再次加载权重。不同模型需要新的计算操作时，扩展对应组件；仅参数不同则改配方。

在可以访问配置中权重和图片路径的 MX e07 环境内，从本目录运行：

```bash
python -B run_inference.py --config configs/inference.json --max-images 8
python -B evaluate.py --config configs/evaluation.json
```

默认示例是 Ahmed CIFAR-100。`--max-images 8` 控制小样本数量；不传则读取完整输入目录。推理不使用 GT，评测按 `sample_id` 与 GT 对齐。
