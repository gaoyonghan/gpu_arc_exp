# 模型注册

在 `model_registry.json` 以公开模型 ID 登记 task、lineage 和相对 recipe 路径。当前独立 RGB 输入统一选择 single_image_depth。运行入口从 inference.json 取得模型 ID 和本地权重目录。每个 model.json 按如下五项描述从 RGB 到深度图的计算。

| 字段 | 接口及填写方式 |
|---|---|
| loader | type 选择权重加载器。checkpoint 相对 model_path，base_model 相对仓库根目录。network 仅用于需要显式构建网络的快照。 |
| preprocess | 按数组顺序执行本地图像变换。每步用 type 指定函数，其余字段是参数。上游 API 直接接收 RGB 时填空数组。 |
| call | type 选择实际模型调用。batch_mode 使用 single 或 batch。batch 表示可堆叠同形状张量。seed、处理分辨率等上游调用参数放在本对象。 |
| postprocess | 按数组顺序读取模型输出、选取样本、恢复原图尺寸。原始输出在整个过程中可用于读取辅助值，例如相机视场角。 |
| prediction_type | 输出米制深度填 metric_depth，相对深度填 relative_depth，相对逆深度填 relative_inverse_depth。评测器按此解释最终数值。 |

参考 [DPT-Large](depth_estimation/Intel--dpt-large/model.json) 配置本地像素变换和批量前向，参考 [DA3](depth_estimation/depth-anything--DA3-SMALL/model.json) 将输入分辨率传给上游接口。权重文件和固定版本见[公开模型清单](../assets/model-sources.md)。

新增记录时，分别选择已有加载器、调用和变换。像素处理的顺序、插值、数值域以及返回字段应与固定版本的上游实现核对。不同尺寸或 checkpoint 文件名可以直接通过已有操作配置。新操作在[推理组件](../src/lineages/depth_estimation/README.md)中接入。添加注册后，用已知 RGB 对照官方输出和原图网格，再通过 evaluate.py 检查深度含义。

## 从一个新权重开始

1. 取得上游快照，记录模型 ID、提交号和所需源码到[模型来源](../assets/model-sources.md)。从其推理示例确认输入布局、前向签名、返回字段、尺寸恢复和最终数值含义。
2. 在 `registry/depth_estimation/<组织>--<模型>/model.json` 写五项配方。若模型通过 Transformers 接收 `pixel_values` 并返回 `predicted_depth`，可从 [DPT-Large](depth_estimation/Intel--dpt-large/model.json) 开始。逐项核对新权重自己的缩放方式、归一化常数及插值参数。米制输出应登记为 `metric_depth`。
3. 在[总索引](model_registry.json)添加模型 ID。下面以占位 ID 展示条目格式，`recipe` 相对 `registry/`。

```json
{
  "my-org/my-depth": {
    "task": "depth_estimation",
    "lineage": "single_image_depth",
    "recipe": "depth_estimation/my-org--my-depth/model.json"
  }
}
```

4. 把权重放入 `assets/models/my-org/my-depth/`。按[单次推理](../configs/README.md)同时覆盖 `--model-id` 和 `--model-path`。先用同一张图与固定版本的上游实现比较深度图和尺寸，再在一套有 GT 的清单上检查 AbsRel、δ1 和样本数。

### 什么时候需要改 Python

已有变换顺序、数值和 checkpoint 文件名均可通过配方表达。遇到新的权重装配方式，增加加载函数并登记到 `LOADERS`；新的前向签名接入 `CALLS`；新的像素变换和输出恢复分别接入预处理与后处理组件。只要每张图独立输入并返回一张原图尺寸的深度图，就可以复用现有谱系。需要跨视图共享状态或按连续帧返回结果时，先定义新谱系的输入单元和结果配对规则，再在 `src/registry.py` 的 `LINEAGES` 登记。各组件的代码入口见[单图谱系说明](../src/lineages/depth_estimation/README.md)。
