"""各推理谱系使用同一 CUDA 设备选择和事件计时方法，各自标记所测操作的起止位置。"""

from contextlib import contextmanager

import torch


class TorchBackend:
    def __init__(self, runtime):
        self.device = torch.device(runtime["device"])
        if runtime["backend"] != "torch" or self.device.type != "cuda":
            raise ValueError(
                "This edition requires the torch backend and a CUDA device"
            )
        torch.cuda.set_device(self.device)
        self.elapsed_ms = 0.0

    @contextmanager
    def measure(self):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        yield
        end.record()
        end.synchronize()
        self.elapsed_ms += start.elapsed_time(end)
