from pathlib import Path


def load_ultralytics_model(weights, loader):
    if loader == "yolov10":
        from ultralytics import YOLOv10

        path = Path(weights)
        if path.suffix == ".safetensors":
            return YOLOv10.from_pretrained(str(path.parent))
        return YOLOv10(str(path))

    from ultralytics import YOLO

    return YOLO(str(weights))


def unpack_boxes(result):
    boxes = result.boxes.cpu()
    return [
        {"class_id": int(label), "score": score, "bbox_xyxy": coordinates}
        for label, score, coordinates in zip(
            boxes.cls.tolist(), boxes.conf.tolist(), boxes.xyxy.tolist(), strict=True
        )
    ]


class UltralyticsBoxes:
    def __init__(self, predict, options, device):
        self.predict = predict
        self.options = options
        self.device = device

    def predict_batch(self, images, threshold):
        results = self.predict(source=images, conf=threshold, device=self.device,
                               verbose=False, save=False, **self.options)
        return [unpack_boxes(result) for result in results]
