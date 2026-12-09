"""Standalone SuperPoint with mutual nearest-neighbor matching."""

from transformers import SuperPointForKeypointDetection

from src.data.keypoint_detection.io import require

from ..components.superpoint import detector_settings, extract, mutual_nearest_neighbor
from ..pipeline import PairLineage


class SuperPointMNNLineage(PairLineage):
    @staticmethod
    def load_model(path, backend, network):
        model, info = SuperPointForKeypointDetection.from_pretrained(
            path, local_files_only=True, output_loading_info=True,
        )
        require(not any(info.values()), f"SuperPoint checkpoint mismatch: {info}")
        return backend.prepare_model(model.eval()), info

    def extract(self, image):
        return extract(self.model, image, self.max_keypoints)

    def match(self, first, second, shape0, shape1):
        return mutual_nearest_neighbor(first, second)

    def protocol_settings(self):
        return {
            **detector_settings(self.model),
            "matcher": {
                "name": "mutual_nearest_neighbor",
                "descriptor_normalization": "L2",
                "ratio_test": False,
                "descriptor_distance_threshold": None,
                "score": "(cosine_similarity + 1) / 2",
            },
            "timing_definition": "Synchronized SuperPoint forward and mutual nearest-neighbor matching; excludes preprocessing, transfers and scoring",
        }
