"""DISK feature extraction and LightGlue pair prediction."""

from ..pipeline import PairLineage
from .components import extract, load_model, match


class DiskLightGlueLineage(PairLineage):
    load_model = staticmethod(load_model)

    def extract(self, image):
        return extract(self.model, image, self.max_keypoints)

    def match(self, first, second, shape0, shape1):
        return match(self.model, first, second, shape0, shape1)

    def protocol_settings(self):
        return {
            "color": "RGB; float32 [0,1]",
            "nms_window_size": 5,
            "detection_threshold": 0.0,
            "filter_threshold": self.model.filter_threshold,
            "depth_confidence": self.model.depth_confidence,
            "width_confidence": self.model.width_confidence,
            "attention": "eager",
            "timing_definition": "Synchronized DISK and LightGlue forward; excludes preprocessing, transfers and scoring",
        }
