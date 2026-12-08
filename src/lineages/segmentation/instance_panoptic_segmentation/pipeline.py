from functools import partial

from ..components.loaders import load_model
from ..components.predictors import forward
from ..components.preprocessors import build_preprocessor
from .coco import rf_detr_instances, universal_instances
from .panoptic import detr_panoptic, eomt_panoptic, universal_panoptic
from .yolo import build_yolo


def build_coco(spec, model_path, runtime):
    processor, preprocess = build_preprocessor(spec["preprocess"], model_path)
    model = load_model(spec, model_path, runtime)
    input_field = spec["forward"].get("input_field")

    def predict(images):
        for image in images:
            encoded = preprocess([image])
            if input_field:
                encoded = {input_field: encoded[input_field]}
            yield forward(model, runtime.move_batch(encoded))

    postprocessors = {
        "rf_detr_instances": partial(rf_detr_instances, processor=processor),
        "universal_instances": universal_instances,
        "detr_panoptic": partial(detr_panoptic, processor=processor),
        "eomt_panoptic": partial(eomt_panoptic, processor=processor),
        "universal_panoptic": universal_panoptic,
    }
    operations = []
    for step in spec["postprocess"]:
        kwargs = dict(step["kwargs"])
        if "category_map" in kwargs:
            kwargs["category_map"] = {
                int(label): category
                for label, category in kwargs["category_map"].items()
            }
        kwargs["thing_ids"] = set(kwargs["thing_ids"])
        operations.append(partial(postprocessors[step["type"]], **kwargs))
    return predict, operations


class InstancePanopticSegmentationLineage:
    def __init__(self, forward, postprocess):
        self.forward = forward
        self.postprocess = postprocess

    @classmethod
    def from_record(cls, record, model_path, runtime):
        spec = record["components"]
        build = build_yolo if spec["network"]["type"] == "yolo" else build_coco
        return cls(*build(spec, model_path, runtime))

    def predict_batch(self, images):
        images = list(images)
        predictions = []
        for image, output in zip(images, self.forward(images), strict=True):
            size = (image.height, image.width)
            for operation in self.postprocess:
                output = operation(output, size)
            predictions.append(output)
        return predictions
