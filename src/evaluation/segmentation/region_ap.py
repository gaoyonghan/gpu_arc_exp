import io
from contextlib import redirect_stdout

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from pycocotools.mask import area, encode

AP_METRICS = ("Mask AP@[.50:.95]", "AP50", "AP75")


def score_mask_ap(images, classes, targets, predictions):
    if not targets:
        return dict.fromkeys(AP_METRICS)
    headers = {
        "images": images,
        "categories": [
            {"id": class_id, "name": name} for class_id, name in classes.items()
        ],
    }
    with redirect_stdout(io.StringIO()):
        gt = COCO()
        gt.dataset = dict(headers, annotations=targets)
        gt.createIndex()
        detections = COCO()
        detections.dataset = dict(headers, annotations=predictions)
        detections.createIndex()
        evaluator = COCOeval(gt, detections, "segm")
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    return {
        name: float(value) if value >= 0 else None
        for name, value in zip(AP_METRICS, evaluator.stats[:3], strict=True)
    }


class RegionAveragePrecision:
    """Evaluate one mask per image and category using COCO mask matching."""

    def __init__(self, classes):
        self.classes = classes
        self.images = []
        self.targets = []
        self.predictions = []

    def add(self, prediction, target, valid):
        # The evaluator visits samples in sample_id order to resolve score ties.
        if not valid.any():
            return

        image_id = len(self.images) + 1
        height, width = target.shape
        self.images.append({"id": image_id, "height": height, "width": width})
        for mask, annotations in (
            (target, self.targets),
            (prediction, self.predictions),
        ):
            for class_id in np.unique(mask[valid]):
                if class_id not in self.classes:
                    continue
                region = np.asfortranarray((mask == class_id) & valid, dtype=np.uint8)
                rle = encode(region)
                annotations.append(
                    {
                        "id": len(annotations) + 1,
                        "image_id": image_id,
                        "category_id": int(class_id),
                        "segmentation": rle,
                        "area": int(area(rle)),
                        "iscrowd": 0,
                        "score": 1.0,
                    }
                )

    def scores(self):
        return score_mask_ap(self.images, self.classes, self.targets, self.predictions)
