from pathlib import Path
from ultralytics.nn.modules.block import Attention, C2fCIB, CIB, PSA, RepVGGDW, SCDown
from ultralytics.nn.modules.head import v10Detect
from torch import nn
from ultralytics.nn import modules, tasks
from ultralytics.yolo.utils import IterableSimpleNamespace
from ultralytics import YOLOv10 as factory
from ultralytics import YOLO as factory
from torch.serialization import safe_globals



def checkpoint_classes(profile):
    """Classes stored by the two supported legacy Ultralytics checkpoint formats."""

    common = [set, nn.Conv2d, nn.BatchNorm2d, nn.SiLU, nn.ModuleList, nn.Sequential,
              nn.MaxPool2d, nn.Upsample, modules.Bottleneck, modules.C2f, modules.DFL,
              modules.Concat, modules.Conv, modules.SPPF]
    if profile == "ultralytics_v8_legacy":

        return [*common, modules.Detect, tasks.DetectionModel, IterableSimpleNamespace]
    if profile == "ultralytics_v10":

        return [*common, nn.Identity, Attention, C2fCIB, CIB, PSA, RepVGGDW, SCDown,
                v10Detect, tasks.YOLOv10DetectionModel]
    raise ValueError(f"Unknown checkpoint format: {profile}")


def load_ultralytics_model(weights, loader, checkpoint_format=None):
    if loader == "yolov10":

        path = Path(weights)
        if path.suffix == ".safetensors":
            return factory.from_pretrained(str(path.parent))
    else:

    if checkpoint_format is None:
        return factory(str(weights))


    with safe_globals(checkpoint_classes(checkpoint_format)):
        return factory(str(weights))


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
