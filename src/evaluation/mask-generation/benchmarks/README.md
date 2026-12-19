# 掩码数据准备

从项目根目录运行与数据集同名的模块。输入路径和输出目录由本次命令指定，转换器无需读取模型注册表、权重或推理与评测配置。

```bash
python3 -m src.evaluation.mask-generation.benchmarks.davis2017 \
  --dataset-path ../mask-generation_local_legacy/Dataset/DAVIS-2017 \
  --output outputs/prepared/DAVIS-2017 --max-samples 1 --max-frames 4
```

也可选择统一转换入口，显式指定数据集名称。

```bash
python3 -m src.evaluation.mask-generation.benchmarks.mask_benchmarks \
  --benchmark DAVIS-2017 \
  --dataset-path ../mask-generation_local_legacy/Dataset/DAVIS-2017 \
  --output outputs/prepared/DAVIS-2017 --max-samples 1 --max-frames 4
```

两种命令任选其一。`--dataset-path` 直接指向所选数据集，`--output` 指向单独的生成目录。两者均以项目根目录为基准。省略数量限制可准备全量数据。视频和体积按序列和病例限制数量，其他任务按请求数限制。视频至少需要三帧。不同样本范围请使用不同的输出目录。

| 生成文件 | 使用方式 |
| --- | --- |
| `requests.jsonl` | 填入 [推理配置](../../../../configs/inference.json) 的 `input.manifest` |
| `ground_truth.jsonl` | 填入 [评测配置](../../../../configs/evaluation.json) 的 `ground_truth`，将 `benchmark` 填为相应数据集名称 |
| `preparation.json` | 核对数据集名称、请求数、评测记录数和样本范围 |

清单中的资源路径相对于项目根目录。多个模型可复用相同协议和范围的请求与标注。迁移后如果资源相对位置改变，请用新路径重新生成清单。

| 数据集 | 转换器 | 提示与标注 |
| --- | --- | --- |
| COCO-2017 | [coco2017](coco2017.py) | LVIS v1 验证标注，实例内部点 |
| SA-1B-val | [sa1b](sa1b.py) | 原始标注中的第一个点 |
| DAVIS-2017 | [davis2017](davis2017.py) | 首帧索引掩码，忽略像素 255 |
| SeCVOS | [secvos](secvos.py) | 各对象首个有效掩码 |
| SACo-Gold | [saco_gold](saco_gold.py) | 七个子集、三位标注者的文本查询 |
| FLARE22Train | [flare22train](flare22train.py) | 指定病例，逐切片器官框与三维掩码 |
| PBench | [pbench](pbench.py) | level_0 文本提示和实例集合 |
| finegrain-product-masks-lite | [finegrain](finegrain.py) | 商品框提示与二值掩码 |

新增数据集时，在本目录实现 `samples(data, output, spec, frames)`，逐条返回请求和对应的一条或多条标注。在 [catalog.json](catalog.json) 中登记转换模块。可选的 `count` 用于核对全量转换数量，默认按请求数计算，设置 `count_field` 为 `evaluation_records` 时按评测记录数计算。图片导出、点提示和视频处理函数见 [common.py](common.py)。
