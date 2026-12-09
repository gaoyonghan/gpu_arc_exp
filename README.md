# 国产 GPU 统一推理框架

## 项目概述

本项目为不同视觉任务在国产GPU生态上提供统一的推理框架和评测框架。选择模型、指定输入数据和运行设备后，框架会根据模型所属的任务调用相应的推理流程，并将预测写入文件。需要评测时，再用该任务的评测入口将预测与真实标注进行比较。
目前已适配的GPU：
| 目前已适配的GPU型号 | 沐曦 C500 | 昇腾 910B | S5000 | MLU590|


目前已接入分类与检测任务。统一模型注册表位于 [`registry/model_registry.json`](registry/model_registry.json)，每条记录通过 `task` 选择任务 Pipeline，并通过 `lineage` 选择对应谱系。检测模型配置位于 [`registry/detection/`](registry/detection/)。

## Requirement before start





### Benchmark

为维护统一的评测框架流程，我们要求benchmark的gt格式符合固定的格式要求。本项目已为常用的评测benchmark提供gt格式的转换脚本，如imagenet，分类具体格式要求见https://github.com/gaoyonghan/gpu_arc_exp/blob/single-image-lineage/src/evaluation/classification/ground_truth.example.jsonl，
imagenet的转换脚本见https://github.com/gaoyonghan/gpu_arc_exp/blob/single-image-lineage/src/evaluation/classification/benchmarks/imagenet1k.py。
若使用未注册的benchmark，应先对应该任务的gt格式要求做对应的gt格式转换脚本，然后使用我们的统一评测代码。




## Start

### 启动运行环境

以下 Docker 命令是 MX 旧环境的机器相关示例；镜像名和挂载路径需替换为目标机器实际配置。

sudo docker run -it --name mx-classification-new \  
	  --device /dev/dri --device /dev/mxcd --shm-size=16g \  
	  -v /mnt/data/shuaige/model_inference_for_adaptation:/project:ro \  
	  -v /mnt/data/shuaige/inference_architecture_experiment/gpu_arc_2:/workspace/gpu_arc_2 \  
	  -w /workspace/gpu_arc_2 \  
	  mx-model-envs:20261118 bash  
若已经创建：  
sudo docker start mx-classification-new  
sudo docker exec -it -w /workspace/gpu_arc_2 mx-classification-new bash  
### 填写推理配置

分类和检测分别参考 [`configs/inference.json`](configs/inference.json)、[`configs/detection_inference.example.json`](configs/detection_inference.example.json) 与 [`configs/detection_onnx_inference.example.json`](configs/detection_onnx_inference.example.json)。配置模型、权重目录、输入图片、运行设备及输出路径。注册表中的 `task` 会自动选择任务 Pipeline。检测模型需要类别提示或模型源码目录时，在推理配置中通过 `request` 提供，例如 `{"request":{"categories":["car","person"],"source_dir":"/project/model-source"}}`；普通闭集检测模型不需要该字段。不同谱系支持的 `request` 键可能不同，应按模型配方和谱系实现填写。

PyTorch 模型使用 `runtime.backend: "torch"`。ONNX 模型使用 `runtime.backend: "onnxruntime"`，并在 `runtime.device` 中填写 `cpu` 或 `cuda:0`。ONNX 图由 ONNX Runtime 执行。检测后处理依赖随谱系而异：Xenova DETR 使用 NumPy；ONNX YOLO 的输出适配使用 PyTorch，因此该路径还需要 PyTorch。选择的 ONNX Execution Provider 必须在目标环境中可用，GPU Provider 不可用时会明确报错。

### 运行推理

```bash
python run_inference.py --config configs/inference.json
```

也可以在命令行覆盖图片目录：`python run_inference.py --config <配置文件> --image-dir <图片目录>`。
推理结果写入 `output.predictions` 指定的位置。

### 填写评测配置

分类和检测分别参考 [`configs/evaluation.json`](configs/evaluation.json) 与 [`configs/detection_evaluation.example.json`](configs/detection_evaluation.example.json)。评测配置的 `task` 选择独立评测器；推理入口不读取 Ground Truth。

### 运行评测

```bash
python evaluate.py --config configs/evaluation.json
```



## Project Development and Maintenance

| 要接入什么 | 从哪里修改 |
| --- | --- |
| 新模型 | 在[统一模型注册表](registry/model_registry.json)登记任务和谱系，并在对应任务配置目录添加模型配方。复用已有组件；推理步骤的组织方式确实不同时，再新增谱系。 |
| 新评测集 | 在[对应任务的评测目录](src/evaluation/)提供标注转换脚本，生成该任务的标准标注。推理入口无需读取评测集标签。 |
| 新任务 | 定义任务的输入、预测和标注格式，实现任务 pipeline 与评测器，并接入推理、评测入口。 |
| 新 GPU | 先在目标设备的运行环境中验证已有后端。若设备放置或张量操作需要适配，从[运行时](src/runtime/)接入。



