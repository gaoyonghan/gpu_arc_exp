# 国产 GPU 统一推理框架

## 项目概述

本项目为不同视觉任务在国产GPU生态上提供统一的推理框架和评测框架。选择模型、指定输入数据和运行设备后，框架会根据模型所属的任务调用相应的推理流程，并将预测写入文件。需要评测时，再用该任务的评测入口将预测与真实标注进行比较。
目前已适配的GPU：
| 目前已适配的GPU型号 | 沐曦 C500 | 昇腾 910B | S5000 | MLU590|


目前已接入分类与检测任务。统一模型注册表位于 [`registry/model_registry.json`](registry/model_registry.json)，每条记录通过 `task` 选择任务 Pipeline，并通过 `lineage` 选择对应谱系。检测模型配置位于 [`registry/detection/`](registry/detection/)。

## Requirement before start
对于已适配的模型，整理好模型权重和数据集
### C500
模型权重
```bash
/mnt/data/shuaige/model_inference_for_adaptation/model_weights
```
数据集
```bash
/mnt/data/shuaige/model_inference_for_adaptation/evaluation_benchmarks_20261207
```

### MLU590
模型权重
```text
/data1/model inference for GPU adaptation/Project/weights
```
数据集
```text
/data1/model inference for GPU adaptation/Project/datasets
```

## Start

### 启动运行环境

#### C500:
拉取镜像：
```bash
scp -P 10002 -i <获授权的SSH私钥> \
shuaige@180.184.148.215:/mnt/data/shuaige/model_inference_for_adaptation/deliverables/20261227-514/mx-inference_stable-20261227-r4_docker-save.tar.zst .
```
加载镜像：
```bash
zstd -dc mx-inference_stable-20261227-r4_docker-save.tar.zst | sudo docker load
sudo docker run --rm -it --device=/dev/mxcd \
  --device=/dev/dri \
  --group-add video \
  -v /mnt/data/shuaige:/project \
  --entrypoint /bin/bash mx-inference:stable-20261227-r4 #将权重和数据集所在的文件目录挂载到镜像中，C500挂载目录为/mnt/data/shuaige
```

#### MLU590

拉取镜像
```bash
scp -P 10001 -i /path/to/authorized_key \
  "root@180.184.148.215:/data1/model inference for GPU adaptation/Project/environment/mlu590-vision-1.6.tar.gz" .
```

加载镜像
```bash
sudo docker load -i mlu590-vision-1.6.tar.gz
cnmon
```

将 `CARD` 改为空闲卡号，容器内统一使用 `mlu:0`。

```bash
BASE='/data1/model inference for GPU adaptation'
CARD=0
sudo docker run --rm -it --shm-size=8g \
  --device=/dev/cambricon_ctl \
  --device="/dev/cambricon_dev${CARD}:/dev/cambricon_dev0" \
  --device="/dev/cambricon_ipcm${CARD}:/dev/cambricon_ipcm0" \
  -v "$BASE/mlu590_arc_exp-detection-task-shao:/workspace:ro" \
  -v "$BASE/Project/weights:/weights:ro" \
  -v "$BASE/Project/datasets:/datasets:ro" \
  -v "$BASE/mlu590-results:/workspace/outputs" \
  -e ENABLE_FALLBACK_TO_CPU=0 -e ENABLE_MLU_FAIL_FALLBACK=0 \
  -w /workspace mlu590-vision:1.6 bash --norc
```

### 拉取项目代码

#### C500
```bash
git clone https://github.com/gaoyonghan/gpu_arc_exp.git
```

#### MLU590
```bash
git clone https://github.com/gaoyonghan/gpu_arc_exp.git
```

### 激活对应环境：
#### C500
```bash
source /opt/model-envs/<环境名称>/bin/activate #模型使用的具体环境见‘C500模型环境索引表‘
```

#### MLU590
```bash
cd /workspace
```
容器内直接使用 `python`，无需手动激活。

### 填写推理配置

#### C500
分类和检测共用 [`configs/inference.json`](configs/inference.json)。填写模型 ID、权重目录、输入和运行参数。

#### MLU590
分类和检测共用 [`configs/inference.json`](configs/inference.json)。填写模型 ID、权重目录、输入和运行参数。

### 运行推理

#### C500
```bash
python run_inference.py --config configs/inference.json 2>&1 | tee inf.log
```

也可以在命令行覆盖图片目录：`python run_inference.py --config <配置文件> --image-dir <图片目录>`。
推理结果写入 `output.predictions` 指定的位置。

#### MLU590
```bash
python run_inference.py --config configs/inference.json 2>&1 | tee inf.log
```

### 填写评测配置

#### C500
分类和检测共用 [`configs/evaluation.json`](configs/evaluation.json)。填写 `task`、benchmark、Ground Truth、指标及输出位置来选择对应评测器。

#### MLU590
分类和检测共用 [`configs/evaluation.json`](configs/evaluation.json)。填写 `task`、benchmark、Ground Truth、指标及输出位置来选择对应评测器。

### 运行评测

#### C500
```bash
python evaluate.py --config configs/evaluation.json 2>&1 | tee eva.log
```

#### MLU590
```bash
python evaluate.py --config configs/evaluation.json 2>&1 | tee eva.log
```



## Project Development and Maintenance

| 要接入什么 | 从哪里修改 |
| --- | --- |
| 新模型 | 在[统一模型注册表](registry/model_registry.json)登记任务和谱系，并在对应任务配置目录添加模型配方。复用已有组件；推理步骤的组织方式确实不同时，再新增谱系。 |
| 新评测集 | 在[对应任务的评测目录](src/evaluation/)提供标注转换脚本，生成该任务的标准标注。推理入口无需读取评测集标签。 |
| 新任务 | 定义任务的输入、预测和标注格式，实现任务 pipeline 与评测器，并接入推理、评测入口。 |
| 新 GPU | 先在目标设备的运行环境中验证已有后端。若设备放置或张量操作需要适配，从[运行时](src/runtime/)接入。



