"""DISK feature extraction, LightGlue matching and HPatches bundle export."""

import json
import platform
from pathlib import Path
from time import perf_counter

import kornia
import numpy as np
from PIL import Image
import torch
import transformers

from src.data.hpatches import EXCLUDED, SCHEMA, manifest
from src.io import canonical_hash, file_hash, require, write
from src.lineages.disk import extract, load_model, match
from src.runtime.device import execution_info, select_device, synchronize


class MatchingPredictor:
    """Return keypoints in original image pixels and matched index pairs."""

    def __init__(self, weights, device, network, max_keypoints, resize):
        self.device = device
        self.model, self.loading_info = load_model(weights, device, network)
        self.max_keypoints = max_keypoints
        self.resize = resize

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
        array = np.asarray(rgb).copy()
        tensor = torch.from_numpy(array).permute(2, 0, 1).float()[None].to(
            self.device) / 255
        return tensor, np.array(
            [resized_width / width, resized_height / height])

    @torch.inference_mode()
    def forward(self, first, second):
        """Time extraction and matching with device synchronization."""
        synchronize(self.device)
        start = perf_counter()
        first_features = extract(self.model, first, self.max_keypoints)
        second_features = extract(self.model, second, self.max_keypoints)
        synchronize(self.device)
        middle = perf_counter()
        indices, scores = match(self.model, first_features, second_features,
                                first.shape[-2:], second.shape[-2:])
        synchronize(self.device)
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


def protocol(request, predictor, pairs, warmup):
    """Describe the fixed matching and coordinate conventions for the scorer."""
    runtime = execution_info(predictor.device)
    model = predictor.model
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
        "color":
        "RGB; float32 [0,1]",
        "nms_window_size":
        5,
        "detection_threshold":
        0.0,
        "filter_threshold":
        model.filter_threshold,
        "depth_confidence":
        model.depth_confidence,
        "width_confidence":
        model.width_confidence,
        "attention":
        "eager",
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
        "timing_definition":
        "Synchronized DISK and LightGlue forward; excludes preprocessing, transfers and scoring",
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


def run(request):
    """Run the existing 108-sequence HPatches selection and publish artifacts."""
    torch.set_num_threads(8)
    torch.manual_seed(2026)
    device = select_device(request.device)
    components = request.components
    require(components["postprocess"]["coordinates"] == "original_image_pixels",
            "HPatches requires original image coordinates")
    max_keypoints = components["forward"]["max_keypoints"]
    resize = components["preprocess"]["resize_long_edge_max"]
    warmup = components["forward"]["warmup_pairs"]
    require(type(max_keypoints) is int and max_keypoints > 0, "Invalid keypoint limit")
    require(type(resize) is int and resize > 0, "Invalid image resize limit")
    require(type(warmup) is int and warmup >= 0, "Invalid matching warmup count")
    predictor = MatchingPredictor(
        request.weights, device, components["network"], max_keypoints, resize
    )
    pairs = manifest(request.dataset, limit=request.limit)
    settings = protocol(request, predictor, pairs, warmup)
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
    for _ in range(warmup):
        predictor.forward(first, second)
    extraction_total = matching_total = 0.0
    prediction_path = output / "predictions.jsonl"
    with prediction_path.open("w", encoding="utf-8") as stream:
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
