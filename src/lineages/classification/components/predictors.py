import atexit
import json
import os
from collections.abc import Mapping
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter

import torch


class _ForwardTiming:
    def __init__(self, devices):
        self.devices = [str(device) for device in devices]
        self.seconds = 0.0
        self.images = 0
        self.output = os.environ.get("FORWARD_TIMING_JSON")

    def report(self):
        result = {
            "devices": self.devices,
            "forward_seconds": self.seconds,
            "timed_images": self.images,
            "mean_forward_ms_per_image": self.seconds * 1000 / self.images,
        }
        print(
            f"Mean model forward: {result['mean_forward_ms_per_image']:.4f} ms/image "
            f"({self.images} images, {self.seconds:.6f} s total)"
        )
        if self.output:
            path = Path(self.output)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


def _synchronize(devices):
    for device in devices:
        if device.type != "cpu":
            backend = getattr(torch, device.type, None)
            synchronize = getattr(backend, "synchronize", None)
            if synchronize is not None:
                synchronize(device)


def forward(model, inputs, runtime, *, input_field=None, autocast_dtype=None, unpack_inputs=False,
            model_kwargs=None):
    model_kwargs = model_kwargs or {}
    context = (torch.autocast(runtime.device.type, dtype=getattr(torch, autocast_dtype))
               if autocast_dtype else nullcontext())
    batch = next(iter(inputs.values())) if isinstance(inputs, Mapping) else inputs
    image_count = batch.size(0)
    with context:
        if unpack_inputs:
            args, kwargs = (), dict(inputs, **model_kwargs)
        elif input_field:
            args, kwargs = (), {input_field: inputs, **model_kwargs}
        else:
            args, kwargs = (inputs,), model_kwargs
        if not hasattr(runtime, "_classification_forward_timing"):
            for _ in range(getattr(runtime, "warmup_batches", 0)):
                model(*args, **kwargs)
        _synchronize(runtime.devices)
        start = perf_counter()
        output = model(*args, **kwargs)
        _synchronize(runtime.devices)
        elapsed = perf_counter() - start

    timing = getattr(runtime, "_classification_forward_timing", None)
    if timing is None:
        timing = runtime._classification_forward_timing = _ForwardTiming(runtime.devices)
        atexit.register(timing.report)
    timing.seconds += elapsed
    timing.images += image_count
    return output
