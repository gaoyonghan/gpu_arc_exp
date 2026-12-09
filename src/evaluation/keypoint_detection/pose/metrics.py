"""COCO OKS and keypoint localization metrics."""

import math

COCO_METRICS = (
    "AP", "AP50", "AP75", "AP_medium", "AP_large", "AR", "AR50", "AR75",
    "AR_medium", "AR_large",
)
METRICS = (*COCO_METRICS, "PCK_bboxmax_0.2")


def score_keypoints(annotation_path, annotation, predictions, image_ids,
                    joint_indices):
    """Evaluate the selected joint set using pycocotools and PCK."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    ground_truth = COCO(str(annotation_path))
    if len(joint_indices) != 17:
        for category in ground_truth.dataset["categories"]:
            if category["id"] == 1:
                category["keypoints"] = [
                    category["keypoints"][i] for i in joint_indices
                ]
                category["skeleton"] = []
        for target in ground_truth.dataset["annotations"]:
            points = target["keypoints"]
            target["keypoints"] = [
                v for i in joint_indices for v in points[3 * i:3 * i + 3]
            ]
            target["num_keypoints"] = sum(v > 0
                                          for v in target["keypoints"][2::3])
        ground_truth.createIndex()
    detections = ground_truth.loadRes(predictions)
    evaluator = COCOeval(ground_truth, detections, "keypoints")
    evaluator.params.imgIds = image_ids
    evaluator.params.catIds = [1]
    evaluator.params.kpt_oks_sigmas = evaluator.params.kpt_oks_sigmas[
        joint_indices]
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    metrics = {
        name: float(value) if value >= 0 else None
        for name, value in zip(COCO_METRICS, evaluator.stats)
    }
    hits, count = 0, 0
    original_lookup = {a["id"]: a for a in annotation["annotations"]}
    for prediction in predictions:
        target = original_lookup[prediction["annotation_id"]]
        scale = max(target["bbox"][2:])
        for destination, source in enumerate(joint_indices):
            tx, ty, visibility = target["keypoints"][source * 3:source * 3 + 3]
            if visibility > 0:
                px, py, _ = prediction["keypoints"][destination *
                                                    3:destination * 3 + 3]
                hits += math.hypot(px - tx, py - ty) <= 0.2 * scale
                count += 1
    metrics["PCK_bboxmax_0.2"] = hits / count if count else None
    return metrics
