import json
from pathlib import Path


def evaluate(config):
    # Classification runs can use this project without the COCO evaluation dependency.
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    gt = COCO(config["ground_truth"])
    ids_by_name = {image["file_name"]: image["id"] for image in gt.imgs.values()}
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
    scoring = COCOeval(gt, detected, "bbox")
    scoring.evaluate()
    scoring.accumulate()
    scoring.summarize()
    values = dict(zip(("AP", "AP50"), scoring.stats[:2]))
    return {"benchmark": config["benchmark"], "scored_images": len(seen),
            **{key: float(values[key]) if values[key] >= 0 else None for key in config["metrics"]}}
