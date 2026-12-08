from functools import partial
from pathlib import Path

from .coco import encode_mask


def yolo_instances(result, _size, category_map):
    from ultralytics.utils.ops import scale_masks

    shape = result.orig_shape
    if result.masks is None:
        return []
    masks = result.masks.data
    if masks.shape[-2:] != shape:
        masks = scale_masks(masks[None].float(), shape)[0]
    masks = (masks > 0.5).cpu().numpy()
    instances = []
    for mask, box in zip(masks, result.boxes, strict=True):
        segmentation, area = encode_mask(mask)
        instances.append(
            {
                "category_id": category_map[str(int(box.cls.item()))],
                "score": float(box.conf.item()),
                "segmentation": segmentation,
                "area": area,
            }
        )
    return instances


def build_yolo(spec, model_path, runtime):
    from ultralytics import YOLO

    checkpoint, network = spec["checkpoint"], spec["network"]
    if checkpoint["type"] != "ultralytics" or network["type"] != "yolo":
        raise ValueError("YOLO requires an Ultralytics checkpoint and network")
    model = YOLO(Path(model_path) / checkpoint["file"], **network["kwargs"])
    (preprocess,) = spec["preprocess"]["pixels"]
    if preprocess["type"] != "ultralytics_letterbox":
        raise ValueError(f"Unknown YOLO preprocess stage {preprocess['type']}")
    # Ultralytics applies letterboxing inside predict, using the registered image size.
    forward_options = dict(preprocess["kwargs"], **spec["forward"])

    def predict(images):
        return model.predict(
            source=images, device=str(runtime.device), verbose=False, **forward_options
        )

    operations = {"coco_instances": yolo_instances}
    postprocess = tuple(
        partial(operations[step["type"]], **step.get("kwargs", {}))
        for step in spec["postprocess"]
    )
    return predict, postprocess
