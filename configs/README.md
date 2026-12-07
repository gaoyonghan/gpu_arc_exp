# 选择运行方式

| 配置文件 | 谁读取 | 一次运行产生什么 |
|---|---|---|
| [inference.json](inference.json) | `run_inference.py` | 一个模型在一组图片上的预测清单、深度图和推理摘要 |
| [evaluation.json](evaluation.json) | `evaluate.py` | 一份预测在一个 benchmark 上的样本数与指标 |
| [benchmarks.json](benchmarks.json)（可选） | `run_benchmarks.py` | 按 jobs 顺序运行的多组推理与评分，以及汇总表 |

以下命令从仓库根目录执行。配置中相对路径以仓库根目录为基准。RGB 清单中的路径相对 `image_dir`；GT 行内的深度路径相对 GT 清单目录；预测行内的数组路径相对预测清单目录。

## 单次推理与评分

`inference.json` 中的 `model_id` 选择注册配方，`model_path` 指向实际权重。扫描目录支持 PNG、JPG、JPEG，子目录用 `recursive`。当深度 PNG 和 RGB 混放时，使用 `image_list` 指定 RGB 清单，每行一个相对路径。Pillow 解码并转换为 RGB，模型配方负责尺寸和数值变换。

默认模型 DPT-Large 在 NYUv2 的 654 张测试图上运行。先按[数据准备说明](../src/evaluation/depth_estimation/benchmarks/README.md)生成 `assets/datasets/NYUv2/images.txt` 和 `ground_truth.jsonl`。推理按前者选取 RGB，评分按后者配对真实深度。

切换到 DIODE 时，准备验证包并生成 GT 索引，再调整以下字段。

| 配置 | 在 DIODE 上填写的字段 |
|---|---|
| inference.json | 将整个 `input` 替换为 `{"image_dir":"assets/datasets/DIODE/val","recursive":true}`，`output.predictions` 填 `outputs/dpt_diode/predictions.jsonl` |
| evaluation.json | `benchmark` 填 `diode_val`，`ground_truth` 填 `assets/datasets/DIODE/ground_truth.jsonl`，`predictions` 填上一步的预测清单，`output` 填 `outputs/dpt_diode/metrics.json` |

`task` 使用 `depth_estimation`，`metrics` 可选择 `abs_rel`、`delta1`。评分时预测与 GT 必须覆盖相同的样本 ID。`--max-images 2` 可用于推理试跑，若评分也限定为两张，应提供同一子集的 GT。

临时换模型时同时传入模型 ID 和权重目录，输出指向新运行目录：

```bash
python run_inference.py --config configs/inference.json --model-id prs-eth/marigold-depth-lcm-v1-0 --model-path assets/models/prs-eth/marigold-depth-lcm-v1-0 --output outputs/marigold/predictions.jsonl
```

`runtime.batch_size` 控制每批读取多少张图。`inference_summary.json` 中的 `max_images_per_call` 是实际一次模型调用最多处理的图数。`warmup_batches` 可省略，默认为 0。`timing_scope` 描述设备计时覆盖的调用，`precision_policy` 描述计算精度策略。

## 批量任务计划

需要连续比较多个模型或数据集时，运行：

```bash
python run_benchmarks.py --config configs/benchmarks.json
```

随仓库提供的计划有两个 job，分别为 DPT-Large × NYUv2、DPT-Large × DIODE。脚本只运行 `jobs` 显式列出的组合。`datasets` 把已支持的 benchmark 名映射到 RGB 根目录及 GT 清单。两个数据集均须提前准备。改为比较两个模型在 NYUv2 上的结果时，可将计划中的 **jobs 数组**替换为：

```json
[
  {"model_id": "Intel/dpt-large", "benchmark": "nyuv2_test"},
  {"model_id": "Intel/dpt-hybrid-midas", "benchmark": "nyuv2_test"}
]
```

每个 job 默认在 `assets/models/<model_id>` 查权重，也可加 `model_path`。`runtime` 和 `metrics` 由整份计划共用。每一对组合在同一计划中填写一次。`output` 选择新的运行根目录。

以第一个 job 为例，脚本从 NYUv2 GT 的 `sample_id` 生成 `images.txt`，再生成该任务的 `run_inference.json` 和 `evaluate.json`，分别传给两个常规入口。**编辑批量计划就足够**，两个单次入口的默认配置文件不参与这个过程。默认输出如下：

```text
outputs/benchmark-run/
├── summary.json
└── Intel/dpt-large/nyuv2_test/
    ├── images.txt
    ├── run_inference.json
    ├── evaluate.json
    ├── results/             # predictions.jsonl、maps/、inference_summary.json
    └── metrics.json
```

每完成一项就更新 `summary.json`。若某次推理或评分子进程失败，该项记录为 `failed`，错误详情见终端，队列继续处理后续项。用新的输出目录和失败项组成的 jobs 可重新运行。新增一种 GT 格式或评分协议时，先完成[数据集接入](../src/evaluation/depth_estimation/README.md#接入新的有标注数据集)，再将它列入计划。
