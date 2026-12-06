import io
from contextlib import redirect_stdout

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from pycocotools.mask import area, encode

AP_METRICS = ("Mask AP@[.50:.95]", "AP50", "AP75")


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
        if not self.targets:
            return dict.fromkeys(AP_METRICS)
        headers = {
            "images": self.images,
            "categories": [
                {"id": class_id, "name": name}
                for class_id, name in self.classes.items()
            ],
        }
        with redirect_stdout(io.StringIO()):
            gt = COCO()
            gt.dataset = dict(headers, annotations=self.targets)
            gt.createIndex()
            predictions = COCO()
            predictions.dataset = dict(headers, annotations=self.predictions)
            predictions.createIndex()
            evaluator = COCOeval(gt, predictions, "segm")
            evaluator.evaluate()
            evaluator.accumulate()
            evaluator.summarize()
        return {
            name: float(value) if value >= 0 else None
            for name, value in zip(AP_METRICS, evaluator.stats[:3], strict=True)
        }
