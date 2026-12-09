"""Shared image-pair preprocessing, synchronized forward and coordinate export."""

from time import perf_counter

import numpy as np
import torch
from PIL import Image

from src.lineages.keypoint_detection.runtime_utils import synchronize


class PairLineage:
    @classmethod
    def from_record(cls, record, model_path, backend):
        spec = record["components"]
        lineage = cls()
        lineage.backend = backend
        lineage.device = backend.device
        lineage.max_keypoints = spec["forward"]["max_keypoints"]
        lineage.resize = spec["preprocess"]["resize_long_edge_max"]
        lineage.color = spec["preprocess"].get("color", "rgb")
        lineage.model, lineage.loading_info = lineage.load_model(model_path, backend, spec["network"])
        return lineage

    def prepare(self, path):
        """Decode RGB and downscale the long edge while retaining actual scales."""
        with Image.open(path) as image:
            rgb = image.convert("RGB")
        width, height = rgb.size
        scale = min(1.0, self.resize / max(width, height))
        resized_width = max(1, round(width * scale))
        resized_height = max(1, round(height * scale))
        if (resized_width, resized_height) != (width, height):
            rgb = rgb.resize((resized_width, resized_height),
                             Image.Resampling.BILINEAR)
        if self.color == "grayscale_rgb":
            rgb = rgb.convert("L").convert("RGB")
        array = np.asarray(rgb).copy()
        tensor = self.backend.move_batch(torch.from_numpy(array).permute(2, 0, 1).float()[None]) / 255
        return tensor, np.array(
            [resized_width / width, resized_height / height])

    def forward(self, first, second):
        """Time extraction and matching with device synchronization."""
        synchronize(self.backend)
        start = perf_counter()
        first_features = self.extract(first)
        second_features = self.extract(second)
        synchronize(self.backend)
        middle = perf_counter()
        indices, scores = self.match(first_features, second_features,
                                first.shape[-2:], second.shape[-2:])
        synchronize(self.backend)
        end = perf_counter()
        return first_features, second_features, indices, scores, middle - start, end - middle

    def predict(self, image0, image1):
        """Decode two images and export predictions plus component forward times."""
        first, first_scale = self.prepare(image0)
        second, second_scale = self.prepare(image1)
        f0, f1, indices, scores, extraction, matching = self.forward(
            first, second)
        result = {
            "keypoints0":
            ((f0.keypoints.cpu().numpy() + 0.5) / first_scale - 0.5).tolist(),
            "keypoints1":
            ((f1.keypoints.cpu().numpy() + 0.5) / second_scale - 0.5).tolist(),
            "matches":
            indices.cpu().tolist(),
            "scores":
            scores.cpu().tolist(),
        }
        return result, extraction, matching
