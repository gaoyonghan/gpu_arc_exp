from itertools import islice
from pathlib import Path

from PIL import Image

from src.config import project_path
from src.data.image_folder import list_images, load_rgb_images
from src.lineages.segmentation.components.dataset import (
    ManifestDataset,
    Sample,
    list_archive_images,
    load_archive_images,
    sample_id,
)
from src.lineages.segmentation.components.masks import (
    encode_array,
    encode_instances,
    write_mask_manifest,
)
from src.registry import build_lineage
from src.runtime import create_backend


def _batches(items, size):
    iterator = iter(items)
    while batch := list(islice(iterator, size)):
        yield batch


def _prediction_mask(prediction, sample):
    axes = "TYX" if sample.metadata.get("axis_order") == "time_y_x" else None
    if isinstance(prediction, list):
        return encode_instances(prediction, (sample.image.height, sample.image.width))
    if isinstance(prediction, dict):
        payload = encode_array(prediction["mask"], axes)
        for name in ("alpha", "segment_ids"):
            if name in prediction:
                payload[name] = encode_array(prediction[name])
        for name in ("instances", "segments_info", "scores"):
            if name in prediction:
                payload[name] = prediction[name]
        return payload
    return encode_array(prediction, axes)


def _predict(lineage, batches):
    for samples in batches:
        try:
            if hasattr(lineage, "predict_samples"):
                predictions = lineage.predict_samples(samples)
            else:
                predictions = lineage.predict_batch(
                    [sample.image for sample in samples]
                )
            for sample, prediction in zip(samples, predictions, strict=True):
                yield sample.sample_id, _prediction_mask(prediction, sample)
        finally:
            for sample in samples:
                if isinstance(sample.image, Image.Image):
                    sample.image.close()


def _inputs(config, batch_size, max_images):
    archive = None
    if "image_dir" in config:
        root = project_path(config["image_dir"])
        paths = list_images(root, config.get("recursive", False))
    elif "image_archive" in config:
        root = Path(".")
        archive = project_path(config["image_archive"])
        paths = list_archive_images(archive)
    else:
        dataset = ManifestDataset.from_config(config)
        indices = islice(range(len(dataset)), max_images)
        for batch in _batches(indices, batch_size):
            yield [dataset.load(index) for index in batch]
        return
    for batch in _batches(islice(paths, max_images), batch_size):
        images = (
            load_archive_images(batch, archive) if archive else load_rgb_images(batch)
        )
        yield [
            Sample(sample_id(path, root), image)
            for path, image in zip(batch, images, strict=True)
        ]


def run(config, model_record, output_path, max_images=None):
    runtime_config = config["runtime"]
    batch_size = int(runtime_config["batch_size"])

    backend = create_backend(runtime_config)
    lineage = build_lineage(model_record, project_path(config["model_path"]), backend)
    input_config = config["input"]
    if max_images is None:
        max_images = input_config.get("max_images")
    batches = _inputs(input_config, batch_size, max_images)
    output_stem = Path(output_path).stem
    mask_dir = "masks" if output_stem == "predictions" else f"{output_stem}_masks"
    with backend.inference_context():
        rows = _predict(lineage, batches)
        return write_mask_manifest(
            rows, output_path, "predictions", mask_dir, model_id=config["model_id"]
        )
