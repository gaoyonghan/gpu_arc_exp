# SegFormer-B0 Cityscapes

`nvidia/segformer-b0-finetuned-cityscapes-1024-1024` 用于 Cityscapes 的 19 类语义分割。默认推理配置的 `model_path` 指向本模型目录。 [推理配置](../../configs/inference.json)

| 文件 | 用途 |
| --- | --- |
| [config.json](config.json) | `AutoConfig` 读取网络结构和类别 ID 映射。 |
| [preprocessor_config.json](preprocessor_config.json) | `AutoImageProcessor` 读取缩放、重采样和归一化参数。此模型将整图缩放到 512 × 512。 |
| `weights/pytorch_model.bin` | `AutoModelForSemanticSegmentation` 加载训练好的权重。 |

恢复项目 venv 后，在项目根目录先激活环境。 [环境恢复步骤](../../README.md#运行环境)

```bash
source environment/venv/bin/activate
```

在 `configs/inference.json` 中填写可访问的图片目录，然后运行：
```bash
python run_inference.py --config configs/inference.json --model-path model/nvidia__segformer-b0-finetuned-cityscapes-1024-1024
```

`--model-path` 指向包含两份 JSON 的模型目录。省略时，使用 `configs/inference.json` 中的 `model_path`。

推理生成 `result/cityscapes-val/predictions.jsonl` 和 `result/cityscapes-val/masks/`。评测读取同目录下独立生成的 `ground_truth.jsonl`，按 `sample_id` 配对并将指标写入 `results.json`。 [环境、标注转换与评测命令](../../README.md)
