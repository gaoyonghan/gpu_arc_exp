import json
from itertools import islice
from pathlib import Path

from src.data.image_folder import list_images, load_rgb_images, sample_id
from src.registry import build_lineage
from src.runtime import create_backend


def _batches(items, size):
    iterator = iter(items)
    while batch := list(islice(iterator, size)):
        yield batch


def run(config, model_record, output_path, max_images=None):
    runtime_config = config["runtime"]
    batch_size = int(runtime_config["batch_size"])
    top_k = int(runtime_config.get("top_k", 5))
    if batch_size < 1 or top_k < 1:
        raise ValueError("runtime.batch_size and runtime.top_k must be positive")
    if max_images is not None and max_images < 1:
        raise ValueError("max_images must be positive")

    if "postprocess" in config:
        # Benchmark-specific ranking keeps the registered model and its forward pass intact.
        components = dict(model_record["components"], postprocess=config["postprocess"])
        model_record = dict(model_record, components=components)

    backend = create_backend(runtime_config)
    lineage = build_lineage(model_record, config["model_path"], backend)

    image_root = Path(config["input"]["image_dir"])
    if "sample_manifest" in config["input"]:
        with Path(config["input"]["sample_manifest"]).open(encoding="utf-8") as manifest:
            samples = [(row["sample_id"], row["relative_path"]) for row in map(json.loads, manifest)]
        if len({sid for sid, _ in samples}) != len(samples):
            raise ValueError("Duplicate sample IDs in the evaluation manifest")
        if any(Path(name).is_absolute() or ".." in Path(name).parts for _, name in samples):
            raise ValueError("Sample manifest requires paths relative to input.image_dir")
        samples = [(sid, image_root / name) for sid, name in samples]
    else:
        paths = list_images(image_root, config["input"].get("recursive", False))
        samples = [(sample_id(path, image_root), path) for path in paths]
    if max_images is not None:
        samples = samples[:max_images]
    if not samples:
        raise ValueError(f"No supported images found in {image_root}")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as output, backend.inference_context():
        for batch in _batches(samples, batch_size):
            images = load_rgb_images([path for _, path in batch])
            try:
                predictions = lineage.predict_batch(images, top_k)
                for (sid, _), ranked in zip(batch, predictions, strict=True):
                    record = {
                        "sample_id": sid,
                        "model_id": config["model_id"],
                        "predictions": ranked,
                    }
                    output.write(json.dumps(record, ensure_ascii=False) + "\n")
            finally:
                for image in images:
                    image.close()
    return len(samples)
