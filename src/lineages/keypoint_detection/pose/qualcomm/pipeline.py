"""LiteHRNet heatmaps and MediaPipe detector-assisted landmarks."""

from pathlib import Path
from time import perf_counter

import torch
import torch.nn.functional as F

from src.data.keypoint_detection.io import file_hash, require
from src.lineages.keypoint_detection.runtime_utils import synchronize

from .components import crop_image, decode_lite, decode_media, load_lite, load_media, rotated_media_rois


class QualcommPoseLineage:
    @classmethod
    def from_record(cls, record, model_path, backend):
        spec = record["components"]["network"]
        project = Path(__file__).resolve().parents[5]
        source_dir = (project / spec["source_dir"]).resolve()
        packaged = Path(__file__).resolve().parent / "vendor" / spec["type"]
        require(source_dir == packaged, "Qualcomm pose assets must come from the packaged lineage")
        return cls(model_path, source_dir, backend, spec["type"])

    def __init__(self, weights, source_dir, backend, family):
        self.backend = backend
        self.family = family
        self.detector_seconds = 0.0
        self.roi_fallbacks = 0
        self.detector = None
        self.expert_index = None
        self.joint_count = 17 if family == "litehrnet" else 13
        self.input_size = {"height": 256, "width": 192 if family == "litehrnet" else 256}
        if family == "litehrnet":
            model = load_lite(weights, source_dir)
            filenames = ["litehrnet.py", "litehrnet_18_coco_256x192.py"]
        else:
            model, detector = load_media(weights)
            self.detector = backend.prepare_model(detector)
            anchors = source_dir / "anchors_pose.npy"
            self.detector.load_anchors(str(anchors))
            filenames = ["blazepose.py", "blazepose_landmark.py", "blazebase.py", "anchors_pose.npy"]
        self.model = backend.prepare_model(model)
        self.source_hashes = {name: file_hash(source_dir / name) for name in filenames}

    def predict_batch(self, images, boxes):
        crops, transforms = zip(
            *(crop_image(image, box[0], self.family) for image, box in zip(images, boxes, strict=True)),
            strict=True,
        )
        pixels = torch.stack(crops)
        if self.detector is not None:
            detector_pixels = self.backend.move_batch(
                F.interpolate(pixels, size=(128, 128), mode="bilinear", align_corners=False)
            )
            synchronize(self.backend)
            start = perf_counter()
            raw_outputs = self.detector(detector_pixels)
            synchronize(self.backend)
            self.detector_seconds += perf_counter() - start
            require(
                all(output.device == self.backend.device for output in raw_outputs),
                "MediaPipe detector did not execute on the configured device",
            )
            pixels, transforms, fallbacks = rotated_media_rois(
                self.detector, self.model.landmark, raw_outputs, crops, transforms,
            )
            self.roi_fallbacks += fallbacks
        pixels = self.backend.move_batch(pixels)
        synchronize(self.backend)
        start = perf_counter()
        outputs = self.model(pixels)
        synchronize(self.backend)
        elapsed = perf_counter() - start
        if self.detector is None:
            require(outputs.device == self.backend.device and outputs.shape[:2] == (len(images), 17),
                    "Unexpected LiteHRNet output")
            points, scores, instances = decode_lite(outputs, transforms)
        else:
            require(outputs[1].device == self.backend.device and outputs[1].shape == (len(images), 25, 4),
                    "Unexpected MediaPipe output")
            points, scores, instances = decode_media(outputs, transforms)
        poses = [
            ([float(v) for point, score in zip(joints, confidence, strict=True)
              for v in (*point, score)], float(instance_score))
            for joints, confidence, instance_score in zip(points, scores, instances, strict=True)
        ]
        return poses, elapsed

    def protocol_fields(self):
        if self.detector is None:
            return {
                "benchmark": "COCO17_GT_boxes",
                "instance_score": "mean of native joint peaks",
                "roi": {"method": "GT affine crop"},
            }
        return {
            "benchmark": "COCO_upper_body13_GT_boxes",
            "instance_score": "native pose flag repeated as exchange joint scores",
            "detector_forward_verified": self.detector_seconds > 0,
            "roi": {
                "method": "detector alignment ROI inside GT-person crop",
                "detector_threshold": 0.75,
                "fallback_to_gt_crop_count": self.roi_fallbacks,
            },
        }

    def timing_fields(self, landmark_seconds):
        if self.detector is None:
            return {}
        return {
            "scope": "detector plus landmark accelerator forward; CPU ROI and decoding excluded",
            "landmark_forward_seconds": landmark_seconds,
            "detector_forward_seconds": self.detector_seconds,
            "forward_seconds": landmark_seconds + self.detector_seconds,
        }
