from functools import partial
from pathlib import Path

from ..contracts import SegmentationStages


def _torch_stages(spec, model_path, runtime):
    from ..components.dinat import configure_dinat
    from ..components.loaders import load_model
    from ..components.postprocessors import build_postprocessor
    from ..components.predictors import forward, forward_dpt
    from ..components.preprocessors import build_preprocessor

    if spec.get("environment") == "dinat":
        configure_dinat()
    processor, preprocess = build_preprocessor(spec["preprocess"], model_path)
    forward_config = spec["forward"]
    predict = (
        forward_dpt
        if forward_config.get("type") == "dpt_rectangular"
        else partial(forward, **forward_config)
    )
    postprocess = build_postprocessor(spec["postprocess"], processor)

    def prepare_inputs(images):
        return runtime.move_batch(preprocess(images))

    def restore_masks(outputs, images, inputs):
        sizes = [(image.height, image.width) for image in images]
        return postprocess(outputs, sizes, inputs)

    return SegmentationStages(
        model=load_model(spec, model_path, runtime),
        preprocess=prepare_inputs,
        predict=predict,
        postprocess=restore_masks,
    )


def _keras_stages(spec, model_path, runtime):
    import numpy as np
    import tensorflow as tf
    import tf_keras

    def rescale(pixels, *, divisor):
        return pixels / divisor

    def semantic_mask(logits, *, axis, dtype):
        return np.asarray(logits).argmax(axis=axis).astype(dtype)

    checkpoint = spec["checkpoint"]
    network = spec["network"]
    loaders = {("keras_pets", "keras_h5"): tf_keras.models.load_model}
    with runtime.inference_context():
        model = loaders[network["type"], checkpoint["type"]](
            Path(model_path) / checkpoint["file"], **network["kwargs"]
        )
    preprocessors = {"resize": tf.image.resize, "rescale": rescale}
    pre_operations = [
        partial(preprocessors[step["type"]], **step["kwargs"])
        for step in spec["preprocess"]["pixels"]
    ]
    postprocessors = {"semantic_mask": semantic_mask}
    post_operations = [
        partial(postprocessors[step["type"]], **step["kwargs"])
        for step in spec["postprocess"]
    ]
    forward_options = spec["forward"]

    def preprocess(images):
        pixels = [np.asarray(image) for image in images]
        for operation in pre_operations:
            pixels = [operation(image) for image in pixels]
        return tf.stack(pixels)

    def predict(model, inputs):
        return model(inputs, **forward_options)

    def postprocess(output, _images, _inputs):
        for operation in post_operations:
            output = operation(output)
        return list(output)

    return SegmentationStages(model, preprocess, predict, postprocess)


class SemanticSegmentationLineage:
    def __init__(self, stages):
        self.stages = stages

    @classmethod
    def from_record(cls, record, model_path, runtime):
        spec = record["components"]
        build_stages = (
            _keras_stages if spec["network"]["type"] == "keras_pets" else _torch_stages
        )
        return cls(build_stages(spec, model_path, runtime))

    def predict_batch(self, images):
        images = list(images)
        inputs = self.stages.preprocess(images)
        outputs = self.stages.predict(self.stages.model, inputs)
        return self.stages.postprocess(outputs, images, inputs)
