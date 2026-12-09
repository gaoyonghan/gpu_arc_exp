from contextlib import nullcontext

import torch


def forward(model, inputs, runtime, *, input_field=None, autocast_dtype=None):
    context = (
        torch.autocast(runtime.device.type, dtype=getattr(torch, autocast_dtype))
        if autocast_dtype
        else nullcontext()
    )
    with context:
        return model(**{input_field: inputs}) if input_field else model(inputs)
