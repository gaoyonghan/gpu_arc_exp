from pathlib import Path

import numpy as np

from src.lineages.segmentation.components.postprocessors import write_mask_manifest

try:
    from pycocotools import mask as mask_api
except ImportError:
    mask_api = None


def write_gt(rows, output):
    """Save normalized labels and an index pairing them with prediction IDs."""
    output = Path(output)
    return write_mask_manifest(rows, output, "target", f"{output.stem}_masks")


def instance_target(annotations, shape, classes):
    """Combine annotations within each category, retaining cross-category overlaps."""
    if mask_api is None:
        raise ImportError("Instance annotations require pycocotools")

    ids = sorted(classes)
    channels = {label: i for i, label in enumerate(ids)}
    masks = np.zeros((len(ids), *shape), dtype=np.uint8)
    for item in annotations:
        category = item["category_id"]
        segmentation = item.get("segmentation")
        if category not in channels or not segmentation:
            continue
        if isinstance(segmentation, list):
            segmentation = mask_api.merge(mask_api.frPyObjects(segmentation, *shape))
        elif isinstance(segmentation["counts"], list):
            segmentation = mask_api.frPyObjects(segmentation, *shape)
        masks[channels[category]] |= mask_api.decode(segmentation)
    if len(ids) == 1:
        return {
            "mask": masks[0],
            "axes": "YX",
            "foreground_id": 1,
            "categories": {0: "background", 1: classes[ids[0]]},
        }
    return {"mask": masks, "axes": "CYX", "categories": classes, "class_ids": ids}
