from pathlib import Path


def checkpoint_classes(profile):
    """Classes stored by the two supported legacy Ultralytics checkpoint formats."""
    from torch import nn
    from ultralytics.nn import modules, tasks

    common = [set, nn.Conv2d, nn.BatchNorm2d, nn.SiLU, nn.ModuleList, nn.Sequential,
              nn.MaxPool2d, nn.Upsample, modules.Bottleneck, modules.C2f, modules.DFL,
              modules.Concat, modules.Conv, modules.SPPF]
    if profile == "ultralytics_v8_legacy":
        from ultralytics.yolo.utils import IterableSimpleNamespace

        return [*common, modules.Detect, tasks.DetectionModel, IterableSimpleNamespace]
    if profile == "ultralytics_v10":
        from ultralytics.nn.modules.block import Attention, C2fCIB, CIB, PSA, RepVGGDW, SCDown
        from ultralytics.nn.modules.head import v10Detect

        return [*common, nn.Identity, Attention, C2fCIB, CIB, PSA, RepVGGDW, SCDown,
                v10Detect, tasks.YOLOv10DetectionModel]
    raise ValueError(f"Unknown checkpoint format: {profile}")


def load_ultralytics_model(weights, loader, checkpoint_format=None):
    if loader == "yolov10":
        from ultralytics import YOLOv10 as factory

        path = Path(weights)
        if path.suffix == ".safetensors":
            return factory.from_pretrained(str(path.parent))
    else:
        from ultralytics import YOLO as factory

    if checkpoint_format is None:
        return factory(str(weights))

    from torch.serialization import safe_globals

    with safe_globals(checkpoint_classes(checkpoint_format)):
        return factory(str(weights))
