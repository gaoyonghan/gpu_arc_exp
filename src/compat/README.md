# ViT Hybrid 兼容依赖

使用项目原有的 run_inference.py 和 configs/saved/google_vit-hybrid-base-bit-384/inference.json 即可运行。该模型的命令行进程优先从同级 vit_hybrid 目录加载 transformers 4.57.1 和 huggingface_hub 0.36.2。复制项目时请保留此目录。其余模型使用容器自带依赖。

如需在新副本中重建缺失的 vit_hybrid 目录，在项目根目录激活原 PyTorch 环境后执行以下命令。现有镜像已安装 tokenizers 0.22.2。

```bash
python -m pip install --no-deps --no-compile --target src/compat/vit_hybrid transformers==4.57.1 huggingface_hub==0.36.2
```
