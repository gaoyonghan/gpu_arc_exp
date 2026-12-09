"""Shared CLI task runner for RGB-to-depth inference."""

import json
from itertools import islice
from pathlib import Path
from time import perf_counter

import numpy as np

from src.data.image_folder import list_images, load_rgb_images
from src.registry import build_lineage
from src.runtime import create_backend

PROJECT = Path(__file__).resolve().parents[2]


def predict(lineage, paths):
    images = load_rgb_images(paths)
    try:
        return lineage.predict_batch(images)
    finally:
        for image in images:
            image.close()


def run(config, model_record, output_path, max_images=None):
    runtime = config["runtime"]
    batch_size = int(runtime["batch_size"])
    warmup = int(runtime.get("warmup_batches", 0))
    if batch_size < 1 or warmup < 0 or (max_images is not None and max_images < 1):
        raise ValueError(
            "Expected positive image and batch counts and nonnegative warmup"
        )
    inputs = config["input"]
    root = PROJECT / inputs["image_dir"]
    manifest = inputs.get("image_list")
    if manifest:
        paths = [
            root / line.strip()
            for line in (PROJECT / manifest).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    else:
        paths = list_images(root, inputs.get("recursive", False))
    paths = paths[:max_images]
    if not paths:
        raise ValueError(f"No supported images found in {root}")

    backend = create_backend(runtime)
    lineage = build_lineage(model_record, PROJECT / config["model_path"], backend)
    output_path = Path(output_path)
    with backend.inference_context():
        for _ in range(warmup):
            predict(lineage, paths[:batch_size])
        lineage.elapsed_ms = 0.0
        lineage.max_images_per_call = 0
        output_path.parent.mkdir(parents=True, exist_ok=False)
        pending = output_path.with_name(output_path.name + ".partial")
        iterator = iter(paths)
        start = perf_counter()
        with pending.open("x", encoding="utf-8") as stream:
            while batch := list(islice(iterator, batch_size)):
                for path, depth in zip(batch, predict(lineage, batch), strict=True):
                    # Preserve the reference benchmark IDs, including the RGB suffix.
                    sample_id = path.relative_to(root).as_posix()
                    relative = Path("maps") / (sample_id + ".npy")
                    destination = output_path.parent / relative
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    np.save(destination, depth, allow_pickle=False)
                    stream.write(
                        json.dumps(
                            {
                                "sample_id": sample_id,
                                "model_id": config["model_id"],
                                "prediction_path": relative.as_posix(),
                                "prediction_type": model_record["components"][
                                    "prediction_type"
                                ],
                            }
                        )
                        + "\n"
                    )
        pending.rename(output_path)
        seconds = perf_counter() - start
    summary = {
        "model_id": config["model_id"],
        "device": str(backend.device),
        "runtime": runtime,
        "samples": len(paths),
        "max_images_per_call": lineage.max_images_per_call,
        "timing_scope": "synchronized_model_forward_wall_time",
        "scope_ms_per_image": lineage.elapsed_ms / len(paths),
        "end_to_end_images_per_second": len(paths) / seconds,
    }
    (output_path.parent / "inference_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return len(paths)
