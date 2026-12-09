"""Run the batching and forward timing shared by single-image depth recipes."""

from collections import defaultdict
from time import perf_counter

import torch

from ..components.loaders import load_model
from ..components.postprocessors import build_postprocessor
from ..components.predictors import build_predictor
from ..components.preprocessors import build_preprocessor


class SingleImageDepthLineage:
    def __init__(self, recipe, model_path, backend):
        self.backend = backend
        self.preprocess = build_preprocessor(recipe["preprocess"])
        self.postprocess = build_postprocessor(recipe["postprocess"])
        model = load_model(recipe["loader"], model_path, backend)
        self.batch_mode, self.prepare_batch, self.forward = build_predictor(
            recipe["call"], model, backend
        )
        self.elapsed_ms = 0.0
        self.max_images_per_call = 0

    @classmethod
    def from_record(cls, record, model_path, backend):
        return cls(record["components"], model_path, backend)

    def synchronize(self):
        for device in self.backend.devices:
            if device.type != "cpu":
                getattr(torch, device.type).synchronize(device)

    def predict_batch(self, images):
        groups = defaultdict(list)
        for index, image in enumerate(images):
            tensor = self.preprocess(image)
            key = index if self.batch_mode == "single" else (tensor.shape, tensor.dtype)
            groups[key].append((index, tensor))

        maps = [None] * len(images)
        for group in groups.values():
            indices, tensors = zip(*group)
            pixels = self.prepare_batch(tensors)
            self.synchronize()
            start = perf_counter()
            output = self.forward(pixels)
            self.synchronize()
            self.elapsed_ms += (perf_counter() - start) * 1000
            self.max_images_per_call = max(self.max_images_per_call, len(group))
            for item, index in enumerate(indices):
                maps[index] = self.postprocess(output, item, images[index])
        return maps
