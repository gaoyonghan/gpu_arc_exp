"""ViTPose model loading and batch prediction."""

from time import perf_counter

import torch
from transformers import VitPoseForPoseEstimation, VitPoseImageProcessor

from src.data.keypoint_detection.io import read, require
from src.lineages.keypoint_detection.runtime_utils import synchronize


class VitPoseLineage:
    """Load ViTPose once and predict keypoints for supplied RGB images and boxes."""

    def __init__(self, model_dir, backend, joint_count, expert_index):
        self.backend = backend
        self.device = backend.device
        self.joint_count = joint_count
        self.source_hashes = {}
        model, loading = VitPoseForPoseEstimation.from_pretrained(
            model_dir, local_files_only=True, output_loading_info=True)
        require(
            not any(
                loading.get(k) for k in (
                    "missing_keys",
                    "unexpected_keys",
                    "mismatched_keys",
                    "error_msgs",
                )),
            f"Checkpoint mismatch: {loading}",
        )
        model = backend.prepare_model(model.eval())
        processor = VitPoseImageProcessor.from_pretrained(
            model_dir, local_files_only=True)
        num_experts = getattr(model.config.backbone_config, "num_experts", 1)
        self.expert_index = expert_index if num_experts > 1 else None
        self.model = model
        self.processor = processor
        self.input_size = processor.size

    @classmethod
    def from_record(cls, record, model_path, backend):
        components = record["components"]
        joint_order = components["network"]["joint_order"]
        config = read(model_path / "config.json")
        require(
            [config["id2label"][str(i)] for i in range(len(joint_order))] == joint_order,
            "Unexpected model joint order",
        )
        require(components["preprocess"]["processor"] == "checkpoint",
                "ViTPose requires its checkpoint processor")
        return cls(
            model_path,
            backend,
            len(components["network"]["joint_order"]),
            components["forward"]["expert_index"],
        )

    def predict_batch(self, images, boxes):
        """Return per-image poses and synchronized forward seconds for XYWH boxes."""
        inputs = self.backend.move_batch(
            self.processor(images=images, boxes=boxes, return_tensors="pt")
        )
        if self.expert_index is not None:
            inputs["dataset_index"] = torch.full((len(images), ),
                                                 self.expert_index,
                                                 dtype=torch.long,
                                                 device=self.device)
        synchronize(self.backend)
        started = perf_counter()
        outputs = self.model(**inputs)
        synchronize(self.backend)
        seconds = perf_counter() - started
        expected_shape = (len(images), self.joint_count)
        require(
            outputs.heatmaps.device == self.device
            and outputs.heatmaps.shape[:2] == expected_shape,
            "Unexpected heatmap device or shape",
        )
        poses = self.processor.post_process_pose_estimation(outputs,
                                                            boxes=boxes,
                                                            threshold=None)
        predictions = []
        for image_poses in poses:
            require(len(image_poses) == 1, "Expected one result per GT box")
            pose = image_poses[0]
            require(pose["labels"].tolist() == list(range(self.joint_count)), "Missing joint output")
            keypoints = torch.cat((pose["keypoints"], pose["scores"][:, None]), dim=1)
            predictions.append((keypoints.flatten().tolist(), float(pose["scores"].mean())))
        return predictions, seconds

    def protocol_fields(self):
        return {"instance_score": "mean of all 17 native heatmap peak scores; GT box score=1"}

    def timing_fields(self, forward_seconds):
        return {}
