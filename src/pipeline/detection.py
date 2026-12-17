"""Task-level image batching and prediction writing for detection."""
import json
from itertools import islice
from pathlib import Path

from src.data.image_folder import list_images, load_rgb_images
from src.registry import build_lineage
from src.runtime import create_backend
from src.lineages.detection.contracts import DetectionSample


def _batches(items, size):
    iterator = iter(items)
    while batch := list(islice(iterator, size)):
        yield batch


def _load_metadata(path):
    if not path:
        return {}
    if Path(path).suffix == ".jsonl":
        samples = {}
        with Path(path).open(encoding="utf-8") as source:
            for line in source:
                row = json.loads(line)
                key = row["image"]
                if key in samples:
                    raise ValueError(f"Duplicate input metadata: {key}")
                samples[key] = row
        return samples
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    return value.get("samples", value)


def run(config, model_record, output_path, max_images=None):
    runtime_config = config["runtime"]
    batch_size = int(runtime_config["batch_size"])
    max_batch = int(model_record["components"].get("batch_policy", {}).get("max_size", batch_size))
    batch_size = min(batch_size, max_batch)
    if batch_size < 1:
        raise ValueError("runtime.batch_size and model batch_policy.max_size must be positive")
    if max_images is not None and max_images < 1:
        raise ValueError("max_images must be positive")

    backend = create_backend(runtime_config)
    lineage = build_lineage(model_record, config["model_path"], backend)
    image_root = Path(config["input"]["image_dir"])
    paths = list_images(image_root, config["input"].get("recursive", False))
    if max_images is not None:
        paths = paths[:max_images]
    if not paths:
        raise ValueError(f"No supported images found in {image_root}")
    metadata = _load_metadata(config["input"].get("metadata_json"))
    request = config.get("request", {})

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as output, backend.inference_context():
        for path_batch in _batches(paths, batch_size):
            images = load_rgb_images(path_batch)
            try:
                samples = [
                    DetectionSample(
                        path=path,
                        sample_id=path.relative_to(image_root).as_posix(),
                        image=image,
                        metadata=metadata.get(path.relative_to(image_root).as_posix(), {}),
                    )
                    for path, image in zip(path_batch, images, strict=True)
                ]
                predictions = lineage.predict_batch(samples, request)
                for sample, prediction in zip(samples, predictions, strict=True):
                    output.write(json.dumps({
                        "sample_id": sample.sample_id,
                        "model_id": model_record["model_id"],
                        "predictions": prediction,
                    }, ensure_ascii=False, allow_nan=False) + "\n")
            finally:
                for image in images:
                    image.close()
    return len(paths)
