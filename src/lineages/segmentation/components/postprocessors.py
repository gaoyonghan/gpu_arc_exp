from functools import partial

import numpy as np
import torch
from torch.nn.functional import interpolate


class SemanticMaskPostprocessor:
    def postprocess(self, model_output, target_sizes, *, mode="bilinear", size=None):
        dtype = torch.uint8 if model_output.shape[1] <= 256 else torch.uint16
        masks = []
        for logits, target_size in zip(model_output, target_sizes, strict=True):
            resized = interpolate(
                logits[None].float(),
                size=size or target_size,
                mode=mode,
                align_corners=False,
            )
            mask = resized.argmax(dim=1)[0].to(device="cpu", dtype=dtype)
            masks.append(mask.numpy())
        return masks


def select_output(output, _, *, field):
    return getattr(output, field)


def project_labels(masks, _, *, label_map):
    mapping = np.asarray(label_map, dtype=np.uint8)
    return [mapping[mask] for mask in masks]


def processor_semantic(output, target_sizes, *, processor):
    return [
        tensor.to(device="cpu", dtype=torch.uint8).numpy()
        for tensor in processor.post_process_semantic_segmentation(
            output, target_sizes=target_sizes
        )
    ]


def query_semantic(output, target_sizes, *, inputs, crop_padding=True):
    pixels = inputs["pixel_values"]
    query_masks = interpolate(
        output.masks_queries_logits.float(),
        size=pixels.shape[-2:],
        mode="bilinear",
        align_corners=False,
    )
    logits = torch.einsum(
        "bqc,bqhw->bchw",
        output.class_queries_logits.float().softmax(-1)[..., :-1],
        query_masks.sigmoid(),
    )
    mask = inputs.get("pixel_mask") if crop_padding else None
    results = []
    for index, size in enumerate(target_sizes):
        scores = logits[index : index + 1]
        if mask is not None:
            valid = mask[index].bool()
            height = int(valid.any(dim=1).sum())
            width = int(valid.any(dim=0).sum())
            scores = scores[..., :height, :width]
        results.extend(SemanticMaskPostprocessor().postprocess(scores, [size]))
    return results


POSTPROCESSORS = {
    "select_output": select_output,
    "semantic_mask": SemanticMaskPostprocessor().postprocess,
    "project_labels": project_labels,
    "processor_semantic": processor_semantic,
    "query_semantic": query_semantic,
}


def build_postprocessor(steps, processor=None):
    operations = []
    for step in steps:
        kind = step["type"]
        kwargs = dict(step.get("kwargs", {}))
        if kind == "processor_semantic":
            kwargs["processor"] = processor
        operations.append((kind, partial(POSTPROCESSORS[kind], **kwargs)))

    def postprocess(output, target_sizes, inputs=None):
        for kind, operation in operations:
            kwargs = {"inputs": inputs} if kind == "query_semantic" else {}
            output = operation(output, target_sizes, **kwargs)
        return output

    return postprocess
