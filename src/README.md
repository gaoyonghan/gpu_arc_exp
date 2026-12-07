# 公共配置与模型注册

以一次 DPT 推理为例，[公共入口](../run_inference.py)先通过 [config.py](config.py) 的 read_json 读取用户指定的配置，再把 Intel/dpt-large 交给 [registry.py](registry.py) 查找。

- **config.py 管文件读写。** ROOT 由源码位置确定，供调用方解析仓库相对路径。read_json 读取 UTF-8 JSON；write_json 创建父目录并写出指标或运行摘要。日常换模型、数据或目录，修改 [configs](../configs/README.md) 中的值即可。

registry.py 按 ID 读取模型配方，build_lineage 将其交给共享深度预测流程。字段和新增模型方法见[注册目录](../registry/README.md)。
