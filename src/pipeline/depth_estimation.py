"""各推理谱系共用读图、预热和批处理。每张图的浮点预测单独保存，JSONL 保留样本 ID 和数组路径。"""

import json
from itertools import islice
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from src.config import ROOT, write_json
from src.data.image_folder import list_images, load_rgb_images, sample_id
from src.registry import build_lineage
from src.runtime.torch_backend import TorchBackend


@torch.inference_mode()
def run(config, record, output_path, max_images=None):
    """Run RGB inference and publish one floating-point map per input image."""
    runtime = config["runtime"]
    size = runtime["batch_size"]
    warmup_batches = runtime.get("warmup_batches", 0)
    if size < 1 or warmup_batches < 0 or (max_images is not None and max_images < 1):
        raise ValueError("Expected positive batch/sample counts and nonnegative warmup")
    root = ROOT / config["input"]["image_dir"]
    manifest = config["input"].get("image_list")
    paths = list_images(
        root,
        config["input"].get("recursive", False),
        ROOT / manifest if manifest else None,
    )
    paths = paths[:max_images]
    if not paths:
        raise ValueError(f"No RGB images found in {root}")
    backend = TorchBackend(runtime)
    lineage = build_lineage(record, ROOT / config["model_path"], backend)
    for _ in range(warmup_batches):
        lineage.predict_batch(load_rgb_images(paths[:size]))
    # Warmup uses the same predictor; only formal batches contribute to the summary.
    backend.elapsed_ms = 0.0
    lineage.max_images_per_call = 0
    output_path.parent.mkdir(parents=True, exist_ok=False)
    iterator = iter(paths)
    start = perf_counter()
    pending = output_path.with_suffix(".partial")
    with pending.open("x", encoding="utf-8") as stream:
        while batch := list(islice(iterator, size)):
            maps = lineage.predict_batch(load_rgb_images(batch))
            for path, depth in zip(batch, maps, strict=True):
                identifier = sample_id(path, root)
                relative = Path("maps") / (identifier + ".npy")
                dest = output_path.parent / relative
                dest.parent.mkdir(parents=True, exist_ok=True)
                np.save(dest, depth.astype(np.float32, copy=False))
                row = dict(
                    sample_id=identifier,
                    model_id=config["model_id"],
                    prediction_path=relative.as_posix(),
                    prediction_type=record["components"]["prediction_type"],
                )
                stream.write(json.dumps(row) + "\n")
    # Publish the index after every referenced depth map has been written.
    pending.rename(output_path)
    seconds = perf_counter() - start
    write_json(
        output_path.parent / "inference_summary.json",
        {
            "model_id": config["model_id"],
            "device": torch.cuda.get_device_name(backend.device),
            "runtime": runtime,
            "samples": len(paths),
            "output_dtype": "float32",
            "precision_policy": lineage.precision_policy,
            "max_images_per_call": lineage.max_images_per_call,
            "timing_scope": lineage.timing_scope,
            "scope_ms_per_image": backend.elapsed_ms / len(paths),
            "end_to_end_images_per_second": len(paths) / seconds,
        },
    )
    return len(paths)
