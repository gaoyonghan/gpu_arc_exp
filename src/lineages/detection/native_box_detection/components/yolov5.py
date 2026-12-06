from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch


@contextmanager
def local_yolov5_weights(model_path):
    from yolov5.models import common
    from yolov5.utils import downloads

    weights = Path(model_path).resolve(strict=True)
    # Some yolov5-pip versions contact the Hub even for existing local weights.
    with ExitStack() as stack:
        for module in (common, downloads):
            for name in ("attempt_download_from_hub", "attempt_donwload_from_hub"):
                if hasattr(module, name):
                    stack.enter_context(patch.object(module, name, return_value=None))
        yield weights


class YoloV5Boxes:
    def __init__(self, model, image_size):
        self.model = model
        self.image_size = image_size

    @classmethod
    def from_weights(cls, weights, device, options):
        from yolov5 import load

        model = load(str(weights), device=str(device))
        model.iou = options["iou"]
        model.max_det = options["max_det"]
        if options.get("half"):
            model.model.half()
        return cls(model, options["imgsz"])

    def predict_batch(self, images, threshold):
        self.model.conf = threshold
        outputs = self.model(images, size=self.image_size, augment=False)
        return [[{'bbox_xyxy': row[:4], 'score': row[4], 'class_id': int(row[5])}
                 for row in predictions.detach().cpu().tolist()] for predictions in outputs.pred]
