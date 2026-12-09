"""Publish a completed keypoint prediction bundle from a registered lineage."""

from __future__ import annotations

import json
import platform
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import TYPE_CHECKING

from src.data.keypoint_detection.io import canonical_hash, file_hash, read, require, write
from src.lineages.keypoint_detection.runtime_utils import device_name, execution_info
from src.registry import build_lineage

if TYPE_CHECKING:
    from src.runtime.torch_backend import TorchBackend

PREDICTION_FILES = {"pose": "predictions.json", "match": "predictions.jsonl"}


@dataclass(frozen=True)
class InferenceRequest:
    model_id: str
    weights: Path
    dataset: Path
    output: Path
    backend: TorchBackend
    batch_size: int
    limit: int
    components: dict


def run(config, model_record, output_path, max_images=None):
    """Run the selected lineage and commit all output files together."""
    from src.runtime import create_backend

    components = model_record["components"]
    task = components["subtask"]
    checkpoint = components["checkpoint"]
    weights = Path(config.get("model_path") or checkpoint["path"])
    dataset = Path(config["input"]["image_dir"])
    runtime_config = config["runtime"]
    batch_size = runtime_config["batch_size"]
    require(type(batch_size) is int and batch_size > 0, "Batch size must be a positive integer")
    require(task != "match" or batch_size == 1, "Matching requires batch size 1")
    require(max_images is None or max_images > 0, "--max-images must be positive")
    require(checkpoint["type"] in {"safetensors", "torch"}, "Unsupported checkpoint type")
    for filename in (checkpoint["file"], *checkpoint["required_files"]):
        require(Path(filename).name == filename and (weights / filename).is_file(),
                f"Missing or invalid model file: {weights / filename}")
    prediction_file = PREDICTION_FILES[task]
    path = Path(output_path)
    output = path.parent
    require(path.name == prediction_file, f"Output must be a new run directory plus {prediction_file}")
    require(dataset.is_dir(), f"Dataset directory missing: {dataset}")
    require(not output.exists(), f"Choose a new run directory: {output}")
    backend = create_backend(runtime_config)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".keypoint-", dir=output.parent) as workspace:
        staging = Path(workspace) / "run"
        request = InferenceRequest(
            model_record["model_id"], weights, dataset, staging, backend,
            runtime_config["batch_size"], max_images or 0, model_record["components"],
        )
        count = PIPELINES[task](request, model_record)
        require((staging / prediction_file).is_file(), "Missing prediction file")
        write(staging / "inference_output.json", {
            "state": "completed",
            "task": "keypoint_detection",
            "subtask": task,
            "bundles": ["."],
        })
        staging.rename(output)
    return count


def _run_pose(request, record):
    """Export a COCO prediction bundle for the configured image selection."""
    import torch
    import transformers
    from PIL import Image

    from src.data.keypoint_detection.coco import selected_instances

    require(
        request.batch_size > 0 and request.limit >= 0,
        "Invalid batch size or image limit",
    )

    components = request.components
    require(components["postprocess"]["format"] == "coco_keypoints",
            "Pose inference requires COCO keypoint output")
    request.output.mkdir(parents=True, exist_ok=False)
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

    backend = request.backend
    predictor = build_lineage(record, request.weights, backend)
    joint_indices = list(range(predictor.joint_count))
    require(joint_indices in (list(range(17)), list(range(13))), "Unsupported joint subset")
    model_files = {
        name: file_hash(request.weights / name)
        for name in (components["checkpoint"]["file"], *components["checkpoint"]["required_files"])
    }
    model_files.update(predictor.source_hashes)
    model_id = request.model_id
    protocol = dict(
        task="coco_pose_gt_boxes",
        state="running",
        model=dict(id=model_id, expert_index=predictor.expert_index,
                   weights=model_files),
        annotation=dict(path=str(annotation_path),
                        sha256=file_hash(annotation_path)),
        image_ids=image_ids,
        selected_annotation_ids=[a["id"] for a in instances],
        joint_order=[category["keypoints"][i] for i in joint_indices],
        joint_indices=joint_indices,
        input_size=predictor.input_size,
        **predictor.protocol_fields(),
        protocol=dict(
            boxes="GT noncrowd persons with num_keypoints>0",
            flip_test=False,
            pose_nms=False,
            multi_scale=False,
        ),
        execution=dict(
            device=device_name(backend),
            dtype="float32",
            torch=torch.__version__,
            **execution_info(backend),
            transformers=transformers.__version__,
        ),
        runner_sha256=file_hash(Path(__file__)),
    )
    write(request.output / "protocol.json", protocol)
    predictions = []
    forward_seconds = 0.0
    batch_count = 0
    with backend.inference_context():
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
                poses, seconds = predictor.predict_batch(images, boxes)
            finally:
                for image in images:
                    image.close()
            forward_seconds += seconds
            batch_count += 1
            require(len(poses) == len(batch), "Unexpected pose batch size")
            for instance, (keypoints, score) in zip(batch, poses, strict=True):
                require(len(keypoints) == len(joint_indices) * 3, "Unexpected pose joint count")
                predictions.append(dict(
                    annotation_id=instance["id"],
                    image_id=instance["image_id"],
                    category_id=1,
                    keypoints=keypoints,
                    score=score,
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
        device=device_name(backend),
        dtype="float32",
    )
    timing.update(predictor.timing_fields(forward_seconds))
    timing["mean_forward_ms_per_person"] = timing["forward_seconds"] * 1000 / len(predictions)
    protocol.update(predictor.protocol_fields())
    write(request.output / "forward_timing.json", timing)
    protocol.update(
        state="completed",
        predictions_sha256=file_hash(request.output / "predictions.json"),
        timing=timing,
    )
    write(request.output / "protocol.json", protocol)
    print(timing, flush=True)
    return len(image_ids)


def _matching_protocol(request, predictor, pairs, warmup):
    """Describe the fixed matching and coordinate conventions for the scorer."""
    import kornia
    import torch
    import transformers

    from src.data.keypoint_detection.hpatches import EXCLUDED, SCHEMA

    runtime = execution_info(predictor.backend)
    return {
        "schema":
        SCHEMA,
        "model":
        request.model_id,
        "device":
        str(predictor.device),
        "dtype":
        "float32",
        "matmul_tf32":
        runtime.get("matmul_tf32"),
        "convolution_tf32":
        next(
            (runtime[name]
             for name in ("mudnn_tf32", "cnnl_tf32", "cudnn_tf32")
             if name in runtime),
            None,
        ),
        "batch_size_pairs":
        1,
        "max_keypoints_per_image":
        predictor.max_keypoints,
        "resize_long_edge_max":
        predictor.resize,
        "upsample":
        False,
        "resize_interpolation":
        "PIL bilinear",
        "resize_coordinate_mapping":
        "(resized_xy+0.5)/actual_scale-0.5",
        **predictor.protocol_settings(),
        "warmup_pairs":
        warmup,
        "all_sequences":
        False,
        "excluded_sequences":
        EXCLUDED,
        "limit_pairs":
        request.limit,
        "num_sequences":
        len({pair["sequence"]
             for pair in pairs}),
        "num_pairs":
        len(pairs),
        "feature_caching":
        False,
        "weights_sha256":
        file_hash(request.weights / "model.safetensors"),
        "config_sha256":
        file_hash(request.weights / "config.json"),
        "preprocessor_config_sha256":
        file_hash(request.weights / "preprocessor_config.json"),
        "weight_loading":
        predictor.loading_info,
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "device_runtime": runtime,
            "transformers": transformers.__version__,
            "kornia": kornia.__version__,
        },
        "runner_sha256":
        file_hash(Path(__file__)),
    }


def _run_matching(request, model_record):
    """Run the existing 108-sequence HPatches selection and publish artifacts."""
    import torch

    from src.data.keypoint_detection.hpatches import SCHEMA, manifest

    torch.set_num_threads(8)
    torch.manual_seed(2026)
    backend = request.backend
    components = request.components
    require(components["postprocess"]["coordinates"] == "original_image_pixels",
            "HPatches requires original image coordinates")
    max_keypoints = components["forward"]["max_keypoints"]
    resize = components["preprocess"]["resize_long_edge_max"]
    warmup = components["forward"]["warmup_pairs"]
    require(type(max_keypoints) is int and max_keypoints > 0, "Invalid keypoint limit")
    require(type(resize) is int and resize > 0, "Invalid image resize limit")
    require(type(warmup) is int and warmup >= 0, "Invalid matching warmup count")
    predictor = build_lineage(model_record, request.weights, backend)
    pairs = manifest(request.dataset, limit=request.limit)
    settings = _matching_protocol(request, predictor, pairs, warmup)
    output = request.output
    output.mkdir()
    write(output / "protocol.json", settings)
    write(
        output / "manifest.json", {
            "schema": SCHEMA,
            "protocol_sha256": canonical_hash(settings),
            "pairs": pairs,
        })

    wall_start = perf_counter()
    first, _ = predictor.prepare(request.dataset / pairs[0]["image0"]["path"])
    second, _ = predictor.prepare(request.dataset / pairs[0]["image1"]["path"])
    with backend.inference_context():
        for _ in range(warmup):
            predictor.forward(first, second)
    extraction_total = matching_total = 0.0
    prediction_path = output / "predictions.jsonl"
    with prediction_path.open("w", encoding="utf-8") as stream, backend.inference_context():
        for pair in pairs:
            result, extraction, matching = predictor.predict(
                request.dataset / pair["image0"]["path"],
                request.dataset / pair["image1"]["path"])
            extraction_total += extraction
            matching_total += matching
            record = {"pair_id": pair["pair_id"], **result}
            stream.write(
                json.dumps(record, separators=(",", ":"), allow_nan=False) +
                "\n")
    seconds = extraction_total + matching_total
    timing = {
        "timed_pairs": len(pairs),
        "timed_images": 2 * len(pairs),
        "feature_extraction_total_seconds": extraction_total,
        "matching_total_seconds": matching_total,
        "forward_total_seconds": seconds,
        "mean_forward_ms_per_pair": seconds * 1000 / len(pairs),
        "mean_forward_ms_per_image_equivalent":
        seconds * 1000 / (2 * len(pairs)),
        "run_wall_seconds_including_warmup_and_io":
        perf_counter() - wall_start,
    }
    write(
        output / "completion.json", {
            "num_pairs": len(pairs),
            "predictions_sha256": file_hash(prediction_path),
            "manifest_sha256": file_hash(output / "manifest.json"),
            "timing": timing,
        })
    return 2 * len(pairs)



PIPELINES = {"pose": _run_pose, "match": _run_matching}
