# 检测推理与评测

本项目用五个谱系运行 61 个已登记的检测模型。用户提供本地模型和图片。推理输出每张图的检测框、置信度和类别 ID。评测独立读取预测与标注，计算 AP 和 AP50。

在 MX 上，先按验收表选择模型环境，然后在仓库根目录运行：

```bash
source /opt/model-envs/<环境名>/bin/activate
python run_inference.py --config configs/inference.json
python evaluate.py --config configs/evaluation.json
```

运行前填写 `configs/inference.json` 的 `model_id`、`model_path`、`input.image_dir` 或 `input.image_manifest`、`runtime.device` 和输出位置。当前目录下的示例路径需要替换成实际路径。Torch 使用 `runtime.backend: "torch"`。ONNX 计算图使用 `runtime.backend: "onnxruntime"`。`cuda:0` 表示进程可见的第 0 张卡。首次验证可以给推理命令加 `--max-images 2`。完整评测应指定和推理样本匹配的 GT。`configs/evaluation.json` 的 `predictions` 应指向上一步生成的 JSONL。

配置和代码的对应关系见[配置规范](docs/detection/model_config_spec.md)。逐模型的 MX 运行状态见[验收报告](docs/detection/delivery_validation.md)。
