"""COCO bbox metrics for the normalized 2D detection prediction contract."""
import json
from importlib import import_module
from pathlib import Path


def _read_jsonl(path):
    with Path(path).open(encoding="utf-8") as source:
        for line in source:
            if line.strip():
                yield json.loads(line)


def evaluate(config):
    try:
        COCO = import_module("pycocotools.coco").COCO
        COCOeval = import_module("pycocotools.cocoeval").COCOeval
    except ImportError as error:
        raise RuntimeError("pycocotools is required for detection COCO evaluation") from error

    ground_truth_path = Path(config["ground_truth"])
    coco_gt = COCO(str(ground_truth_path))
    image_ids = {}
    for image in coco_gt.dataset["images"]:
        sample_id = image.get("sample_id", image.get("file_name"))
        image_ids[sample_id] = image["id"]

    category_ids = {int(category["id"]) for category in coco_gt.dataset["categories"]}
    category_name_to_id = {str(category["name"]): int(category["id"]) for category in coco_gt.dataset["categories"]}
    configured_mapping = {str(key): int(value) for key, value in config.get("category_mapping", {}).items()}
    results = []
    scored = set()
    for record in _read_jsonl(config["predictions"]):
        image_id = image_ids.get(record["sample_id"])
        if image_id is None:
            raise ValueError(f"Unknown image in predictions: {record['sample_id']}")
        if image_id in scored:
            raise ValueError(f"Duplicate predictions for image {image_id}")
        for prediction in record["predictions"]:
            if "score" not in prediction:
                raise ValueError("COCO AP requires a score per prediction")
            x1, y1, x2, y2 = prediction["bbox_xyxy"]
            category_id = configured_mapping.get(str(prediction.get("category_id")))
            if category_id is None and prediction.get("category_name"):
                category_id = category_name_to_id.get(str(prediction["category_name"]))
            if category_id is None and not prediction.get("category_name"):
                candidate_id = int(prediction["category_id"])
                category_id = candidate_id if candidate_id in category_ids else None
            if category_id not in category_ids:
                raise ValueError(
                    f"Prediction category {prediction.get('category_name', prediction.get('category_id'))!r} "
                    "does not map to a COCO ground-truth category"
                )
            results.append({
                "image_id": image_id,
                "category_id": category_id,
                "bbox": [x1, y1, x2 - x1, y2 - y1],
                "score": float(prediction["score"]),
            })
        scored.add(image_id)

    if not scored:
        raise ValueError("No detection predictions matched COCO ground truth")
    if results:
        coco_dt = coco_gt.loadRes(results)
    else:
        coco_dt = COCO()
        coco_dt.dataset = {"images": coco_gt.dataset["images"],
                           "categories": coco_gt.dataset["categories"], "annotations": []}
        coco_dt.createIndex()
    evaluator = COCOeval(coco_gt, coco_dt, "bbox")
    evaluator.params.imgIds = sorted(scored)
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    metrics = {"bbox_ap": float(evaluator.stats[0]), "bbox_ap50": float(evaluator.stats[1]),
               "scored_images": len(scored)}
    requested = config.get("metrics", ["bbox_ap", "bbox_ap50"])
    unknown = set(requested) - {"bbox_ap", "bbox_ap50"}
    if unknown:
        raise ValueError(f"Unsupported COCO detection metrics: {sorted(unknown)}")
    return {"benchmark": config["benchmark"], **{key: metrics[key] for key in requested},
            "scored_images": len(scored)}
