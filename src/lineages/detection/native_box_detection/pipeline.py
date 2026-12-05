from pathlib import Path


def unpack_boxes(result):
    boxes = result.boxes.cpu()
    return [
        {"class_id": int(label), "score": score, "bbox_xyxy": coordinates}
        for label, score, coordinates in zip(
            boxes.cls.tolist(), boxes.conf.tolist(), boxes.xyxy.tolist(), strict=True
        )
    ]


class NativeBoxDetectionLineage:
    def __init__(self, predict, options, device):
        self.predict = predict
        self.options = options
        self.device = device

    @classmethod
    def from_record(cls, record, model_path, backend):
        if len(backend.devices) != 1:
            raise ValueError("The native prediction adapter expects one device per process")
        device = str(backend.device)
        options = record['options']
        loader = record.get('components', {}).get('loader', 'ultralytics')
        if loader == 'yoloe':
            from .yoloe import load_prompt_free
            return cls(load_prompt_free(model_path, record['request']['source_dir'], device, options['max_det']), options, device)
        if loader == 'yolov5':
            from yolov5 import load
            from contextlib import ExitStack
            from unittest.mock import patch
            from yolov5.models import common
            from yolov5.utils import downloads
            weights = Path(model_path).resolve(strict=True)
            # Some yolov5-pip versions contact the Hub even for an existing local file.
            with ExitStack() as stack:
                for module in (common, downloads):
                    for name in ('attempt_download_from_hub', 'attempt_donwload_from_hub'):
                        if hasattr(module, name):
                            stack.enter_context(patch.object(module, name, return_value=None))
                if options.get("rectangular_validation"):
                    from .yolov5_rect import YoloV5RectBoxes
                    return YoloV5RectBoxes(weights, backend.device, options)
                model = load(str(weights), device=device)
            model.iou = options['iou']
            model.max_det = options['max_det']
            if options.get('half'):
                model.model.half()
            return YoloV5Boxes(model, options['imgsz'])
        if loader == 'yolov10':
            from ultralytics import YOLOv10
            path = Path(model_path)
            model = (YOLOv10.from_pretrained(str(path.parent))
                     if path.suffix == '.safetensors' else YOLOv10(str(path)))
        else:
            from ultralytics import YOLO
            model = YOLO(str(model_path))
        if options.get('rectangular_validation'):
            from .ultra_rect import UltraRectBoxes
            return UltraRectBoxes(model.model, backend.device, options, loader)
        return cls(model.predict, options, device)

    def predict_batch(self, images, threshold):
        results = self.predict(source=images, conf=threshold, device=self.device,
                               verbose=False, save=False, **self.options)
        return [unpack_boxes(result) for result in results]


class YoloV5Boxes:
    def __init__(self, model, image_size):
        self.model = model
        self.image_size = image_size

    def predict_batch(self, images, threshold):
        self.model.conf = threshold
        outputs = self.model(images, size=self.image_size, augment=False)
        return [[{'bbox_xyxy': row[:4], 'score': row[4], 'class_id': int(row[5])}
                 for row in predictions.detach().cpu().tolist()] for predictions in outputs.pred]
