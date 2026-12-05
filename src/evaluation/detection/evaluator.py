import json
from pathlib import Path


def evaluate(config):
    # Classification runs can use this project without the COCO evaluation dependency.
    from pycocotools.coco import COCO
    from .coco_metrics import ap_metrics

    gt = COCO(config["ground_truth"])
    ids_by_name = {image["file_name"]: image["id"] for image in gt.imgs.values()}
    mapping = config.get("category_mapping")
    if "yoloe_source_dir" in config:
        from .yoloe_categories import category_mapping
        mapping = category_mapping(config["yoloe_source_dir"])
    if mapping is not None:
        mapping = {int(label): int(category) for label, category in mapping.items()}
        if not set(mapping.values()) <= set(gt.cats):
            raise ValueError("Category mapping references an unknown ground-truth category")
    seen = set()
    detections = []
    with Path(config["predictions"]).open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            name = row["file_name"]
            if name in seen:
                raise ValueError(f"Duplicate prediction for {name}")
            image_id = ids_by_name[name]
            seen.add(name)
            for box in row["detections"]:
                category = box["class_id"]
                if mapping is not None:
                    category = mapping.get(category)
                if category not in gt.cats:
                    continue
                x1, y1, x2, y2 = box["bbox_xyxy"]
                detections.append({"image_id": image_id, "category_id": category,
                                   "bbox": [x1, y1, x2 - x1, y2 - y1], "score": box["score"]})
    if len(seen) != len(gt.imgs) or not seen:
        raise ValueError(f"Prediction coverage: {len(seen)} of {len(gt.imgs)} annotated images")
    if detections:
        detected = gt.loadRes(detections)
    else:
        detected = COCO()
        detected.dataset = {**gt.dataset, "annotations": []}
        detected.createIndex()
    values = ap_metrics(gt, detected)
    return {"benchmark": config["benchmark"], "scored_images": len(seen),
            **{key: float(values[key]) if values[key] >= 0 else None for key in config["metrics"]}}
