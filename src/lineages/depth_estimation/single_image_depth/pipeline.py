"""Execute independent RGB samples and return one depth map per original image."""

from collections import defaultdict

from ..components.loaders import load_model
from ..components.postprocessors import restore
from ..components.predictors import CALLS
from ..components.preprocessors import build


class DepthPipeline:
    def __init__(self, recipe, model_path, backend):
        self.model = load_model(recipe["loader"], model_path, backend)
        options = dict(recipe["call"])
        self.batch_mode = options.pop("batch_mode")
        self.prepare_call, self.timing_scope, self.precision_policy = CALLS[
            options.pop("type")
        ]
        self.options = options
        self.backend = backend
        self.preprocess = build(recipe["preprocess"])
        self.postprocess = recipe["postprocess"]
        self.max_images_per_call = 0

    def predict_batch(self, images):
        groups = defaultdict(list)
        for index, image in enumerate(images):
            value = image
            for transform in self.preprocess:
                value = transform(value)
            key = index if self.batch_mode == "single" else tuple(value.shape)
            groups[key].append((index, value))

        maps = [None] * len(images)
        for group in groups.values():
            indices, values = zip(*group)
            fn, args, kwargs = self.prepare_call(
                self.model, values, self.backend.device, **self.options
            )
            with self.backend.measure():
                output = fn(*args, **kwargs)
            self.max_images_per_call = max(self.max_images_per_call, len(group))
            for item, index in enumerate(indices):
                maps[index] = restore(output, item, images[index], self.postprocess)
        return maps
