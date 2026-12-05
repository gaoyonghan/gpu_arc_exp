# BEiT：`model_path` 目录示例

本例使用 [microsoft/beit-base-patch16-224 的固定版本](https://huggingface.co/microsoft/beit-base-patch16-224/tree/f02e8f77db4703e3fbd3766e3375a4619c5a4863)。`model_path` 填本目录。加载器从同一个目录读取三个文件：

| 文件 | 由谁读取 | 用途 |
| --- | --- | --- |
| `preprocessor_config.json` | `AutoImageProcessor.from_pretrained` | 定义图像缩放、归一化的均值和标准差。 |
| `config.json` | `AutoModelForImageClassification.from_pretrained` | 定义 BEiT 的结构、分类头及类别编号与名称的映射。 |
| `model.safetensors` | 同一次模型加载调用 | 提供网络权重。两份 JSON 已包含在示例中，权重从同版本的上游仓库下载。 |

从项目根目录运行一次，补齐权重：

```bash
curl --fail --location 'https://huggingface.co/microsoft/beit-base-patch16-224/resolve/f02e8f77db4703e3fbd3766e3375a4619c5a4863/model.safetensors' \
  --output examples/beit-base-patch16-224/model.safetensors
```

在 `configs/inference.json` 中填写可访问的图片目录，然后运行：

```bash
python run_inference.py --config configs/inference.json --model-path examples/beit-base-patch16-224
```

也可以直接把 `model_path` 配置为 `examples/beit-base-patch16-224`，省略命令行的 `--model-path`。推理从本地加载，不需要标注文件。
