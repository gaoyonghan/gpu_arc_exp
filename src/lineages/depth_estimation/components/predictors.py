"""Bind the network's input signature from the depth recipe."""

from torch import stack


def tensor_forward(model, input_name=None):
    if not input_name:
        return model

    def forward(pixels):
        return model(**{input_name: pixels})

    return forward


def build_predictor(spec, model, backend):
    options = dict(spec)
    batch_mode = options.pop("batch_mode")
    if batch_mode not in {"single", "batch"}:
        raise ValueError(f"Unsupported depth batch mode: {batch_mode}")
    if options.pop("type") != "tensor_forward":
        raise ValueError("The single-image depth lineage requires a tensor forward")
    forward = tensor_forward(model, **options)

    def prepare_batch(tensors):
        return backend.move_batch(stack(tensors))

    return batch_mode, prepare_batch, forward
