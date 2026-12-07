"""ViTPose inference and COCO prediction export."""

from pathlib import Path
from time import perf_counter

import torch
import transformers
from src.data.coco import selected_instances
from src.io import file_hash, read, require, write
from src.runtime.device import (
    device_name,
    execution_info,
    select_device,
)
from src.runtime.device import (
    synchronize as device_synchronize, )
from PIL import Image
from transformers import VitPoseForPoseEstimation, VitPoseImageProcessor

class VitPosePredictor:
    """Load ViTPose once and predict keypoints for supplied RGB images and boxes."""

    def __init__(self, model_dir, device, joint_count, expert_index):
        self.device = device
        self.joint_count = joint_count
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
        model = model.eval().to(device)
        processor = VitPoseImageProcessor.from_pretrained(
            model_dir, local_files_only=True)
        num_experts = getattr(model.config.backbone_config, "num_experts", 1)
        self.expert_index = expert_index if num_experts > 1 else None
        self.model = model
        self.processor = processor

    @torch.inference_mode()
    def predict(self, images, boxes):
        """Return per-image poses and synchronized forward seconds for XYWH boxes."""
        inputs = self.processor(images=images,
                                boxes=boxes,
                                return_tensors="pt").to(self.device)
        if self.expert_index is not None:
            inputs["dataset_index"] = torch.full((len(images), ),
                                                 self.expert_index,
                                                 dtype=torch.long,
                                                 device=self.device)
        device_synchronize(self.device)
        started = perf_counter()
        outputs = self.model(**inputs)
        device_synchronize(self.device)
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
        return poses, seconds


def run(request):
    """Export a COCO prediction bundle for the configured image selection."""
    require(
        request.batch_size > 0 and request.limit >= 0,
        "Invalid batch size or image limit",
    )

    components = request.components
    require(components["preprocess"]["processor"] == "checkpoint",
            "ViTPose requires its checkpoint processor")
    require(components["postprocess"]["format"] == "coco_keypoints",
            "ViTPose requires COCO keypoint output")
    joint_order = components["network"]["joint_order"]
    require(len(joint_order) == 17, "COCO pose requires 17 ordered joints")
    request.output.mkdir(parents=True, exist_ok=False)
    config = read(request.weights / "config.json")
    require(
        [config["id2label"][str(i)] for i in range(len(joint_order))] == joint_order,
        "Unexpected model joint order",
    )
    annotation_path = request.dataset / "annotations/person_keypoints_val2017.json"
    annotation = read(annotation_path)
    category = next(c for c in annotation["categories"] if c["id"] == 1)
    require(
        category["keypoints"] == [
            "nose",
            "left_eye",
            "right_eye",
            "left_ear",
            "right_ear",
            "left_shoulder",
            "right_shoulder",
            "left_elbow",
            "right_elbow",
            "left_wrist",
            "right_wrist",
            "left_hip",
            "right_hip",
            "left_knee",
            "right_knee",
            "left_ankle",
            "right_ankle",
        ],
        "Unexpected annotation joint order",
    )
    image_lookup = {image["id"]: image for image in annotation["images"]}
    require(len(image_lookup) == 5000, "Expected COCO val2017")
    image_ids = sorted(image_lookup)
    if request.limit:
        eligible = {
            a["image_id"]
            for a in selected_instances(annotation, image_ids)
        }
        image_ids = [i for i in image_ids if i in eligible][:request.limit]
    instances = selected_instances(annotation, image_ids)
    require(instances, "Empty evaluation selection")
    if not request.limit:
        require(len(instances) == 6352, "Unexpected full evaluation scope")
    for image_id in image_ids:
        require(
            (request.dataset / "val2017" /
             image_lookup[image_id]["file_name"]).is_file(),
            f"Missing COCO image {image_id}",
        )
    for instance in instances:
        require(instance["bbox"][2] > 0 and instance["bbox"][3] > 0,
                "Invalid GT box")

    device = select_device(request.device)
    predictor = VitPosePredictor(
        request.weights, device, len(joint_order), components["forward"]["expert_index"]
    )
    processor = predictor.processor
    expert_index = predictor.expert_index
    model_files = {
        name: file_hash(request.weights / name)
        for name in (components["checkpoint"]["file"], *components["checkpoint"]["required_files"])
    }
    model_id = request.model_id
    protocol = dict(
        task="coco_pose_gt_boxes",
        state="running",
        model=dict(id=model_id, expert_index=expert_index,
                   weights=model_files),
        annotation=dict(path=str(annotation_path),
                        sha256=file_hash(annotation_path)),
        image_ids=image_ids,
        selected_annotation_ids=[a["id"] for a in instances],
        joint_order=category["keypoints"],
        input_size=processor.size,
        instance_score=
        "mean of all 17 native heatmap peak scores; GT box score=1",
        protocol=dict(
            boxes="GT noncrowd persons with num_keypoints>0",
            flip_test=False,
            pose_nms=False,
            multi_scale=False,
        ),
        execution=dict(
            device=device_name(device),
            dtype="float32",
            torch=torch.__version__,
            **execution_info(device),
            transformers=transformers.__version__,
        ),
        runner_sha256=file_hash(Path(__file__)),
    )
    write(request.output / "protocol.json", protocol)
    predictions = []
    forward_seconds = 0.0
    batch_count = 0
    with torch.inference_mode():
        for start in range(0, len(instances), request.batch_size):
            batch = instances[start:start + request.batch_size]
            images = []
            boxes = []
            for instance in batch:
                path = (request.dataset / "val2017" /
                        image_lookup[instance["image_id"]]["file_name"])
                with Image.open(path) as image:
                    images.append(image.convert("RGB"))
                boxes.append([instance["bbox"]])
            try:
                poses, seconds = predictor.predict(images, boxes)
            finally:
                for image in images:
                    image.close()
            forward_seconds += seconds
            batch_count += 1
            require(len(poses) == len(batch), "Unexpected pose batch size")
            for instance, image_poses in zip(batch, poses, strict=True):
                require(
                    len(image_poses) == 1, "Expected one result per GT box")
                pose = image_poses[0]
                require(pose["labels"].tolist() == list(range(17)),
                        "Missing joint output")
                keypoints = torch.cat(
                    (pose["keypoints"], pose["scores"][:, None]), dim=1)
                predictions.append(
                    dict(
                        annotation_id=instance["id"],
                        image_id=instance["image_id"],
                        category_id=1,
                        keypoints=keypoints.flatten().tolist(),
                        score=float(pose["scores"].mean()),
                    ))
            if (start == 0 or len(predictions) == len(instances)
                    or batch_count % 50 == 0):
                print(
                    f"{model_id}: {len(predictions)}/{len(instances)} persons",
                    flush=True,
                )
    require(
        len(predictions) == len(instances), "Incomplete prediction coverage")
    require(
        file_hash(annotation_path) == protocol["annotation"]["sha256"],
        "Annotations changed during run",
    )
    write(request.output / "predictions.json", predictions)
    timing = dict(
        scope=
        "pose network forward including first batch and device synchronization",
        forward_seconds=forward_seconds,
        timed_instances=len(predictions),
        mean_forward_ms_per_person=forward_seconds / len(predictions) * 1000,
        batch_size=request.batch_size,
        batches=batch_count,
        source_images=len(image_ids),
        device=device_name(device),
        dtype="float32",
    )
    write(request.output / "forward_timing.json", timing)
    protocol.update(
        state="completed",
        predictions_sha256=file_hash(request.output / "predictions.json"),
        timing=timing,
    )
    write(request.output / "protocol.json", protocol)
    print(timing, flush=True)
