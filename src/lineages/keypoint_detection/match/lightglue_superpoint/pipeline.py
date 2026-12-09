"""SuperPoint extraction with the checkpoint's LightGlue matcher."""

from ..components.superpoint import detector_settings, extract
from ..disk_lightglue.pipeline import DiskLightGlueLineage


class LightGlueSuperPointLineage(DiskLightGlueLineage):
    def extract(self, image):
        return extract(self.model.keypoint_detector, image, self.max_keypoints)

    def protocol_settings(self):
        settings = super().protocol_settings()
        del settings["nms_window_size"]
        return {
            **settings,
            **detector_settings(self.model.keypoint_detector),
            "timing_definition": "Synchronized SuperPoint and LightGlue forward; excludes preprocessing, transfers and scoring",
        }
