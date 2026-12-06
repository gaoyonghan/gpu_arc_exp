import json
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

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

    image_root = Path(config["input"]["image_dir"])
    paths = list_images(image_root, config["input"].get("recursive", False))
    if max_images is not None:
        paths = list(islice(paths, max_images))
    if not paths:
        raise ValueError(f"No supported images found in {image_root}")

    output_path = Path(output_path).resolve()
    output_dir = output_path.parent
    masks_dir = output_dir / "masks"
    if output_path.exists() or masks_dir.exists():
        raise FileExistsError(f"Prediction files already exist in {output_dir}")
    backend = create_backend(runtime_config)
    lineage = build_lineage(model_record, config["model_path"], backend)
    output_dir.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(dir=output_dir) as temporary:
        staging = Path(temporary)
        staged_predictions = staging / output_path.name
        with (
            staged_predictions.open("w", encoding="utf-8") as output,
            backend.inference_context(),
        ):
            for batch in _batches(paths, batch_size):
                images = load_rgb_images(batch)
                try:
                    masks = lineage.predict_batch(images)
                    for path, mask in zip(batch, masks, strict=True):
                        identifier = sample_id(path, image_root)
                        mask_path = Path("masks") / f"{identifier}.png"
                        destination = staging / mask_path
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        with destination.open("xb") as mask_stream:
                            Image.fromarray(mask).save(mask_stream, format="PNG")
                        record = {
                            "sample_id": identifier,
                            "model_id": config["model_id"],
                            "predictions": {"mask": mask_path.as_posix()},
                        }
                        output.write(json.dumps(record, ensure_ascii=False) + "\n")
                finally:
                    for image in images:
                        image.close()
        (staging / "masks").rename(masks_dir)
        try:
            # Publish the manifest last, after all the referenced masks exist.
            output_path.hardlink_to(staged_predictions)
        except OSError:
            masks_dir.rename(staging / "masks")
            raise
    return len(paths)
