import json
from contextlib import ExitStack
from pathlib import Path

from src.data.image_folder import list_images, load_rgb_images
from src.registry import build_lineage
from src.runtime import create_backend


def run(config, model_record, output_path, max_images=None):
    runtime = config["runtime"]
    batch_size = runtime["batch_size"]
    threshold = runtime.get("score_threshold", 0.0)
    if batch_size < 1 or (max_images is not None and max_images < 1):
        raise ValueError("batch_size and max_images must be positive")
    if not 0 <= threshold <= 1:
        raise ValueError("score_threshold must be between 0 and 1")
    root = Path(config["input"]["image_dir"])
    paths = list_images(root, config["input"].get("recursive", False))[:max_images]
    if not paths:
        raise ValueError(f"No supported images in {root}")

    backend = create_backend(runtime)
    lineage = build_lineage(model_record, config["model_path"], backend)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as output, backend.inference_context():
        for start in range(0, len(paths), batch_size):
            batch = paths[start:start + batch_size]
            with ExitStack() as stack:
                images = [stack.enter_context(image) for image in load_rgb_images(batch)]
                predictions = lineage.predict_batch(images, threshold)
            for path, boxes in zip(batch, predictions, strict=True):
                row = {"file_name": path.relative_to(root).as_posix(), "model_id": model_record["model_id"],
                       "detections": boxes}
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(paths)
