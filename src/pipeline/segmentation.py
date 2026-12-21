"""Task-level batching and prediction dispatch for segmentation."""

from contextlib import closing
from itertools import islice

from PIL import Image

from src.lineages.segmentation.components.postprocessors import write_mask_manifest
from src.lineages.segmentation.components.preprocessors import (
    load_samples,
    project_path,
)
from src.registry import build_lineage
from src.runtime import create_backend


def _batches(items, size):
    iterator = iter(items)
    while batch := list(islice(iterator, size)):
        yield batch


def _predict(lineage, batches):
    for samples in batches:
        try:
            predictions = lineage.predict_batch(samples)
            for sample, result in zip(samples, predictions, strict=True):
                yield (
                    sample.sample_id,
                    dict(mask=result.mask, axes=result.axes, **result.extras),
                )
        finally:
            for sample in samples:
                if isinstance(sample.image, Image.Image):
                    sample.image.close()


def run(config, model_record, output_path, max_images=None):
    runtime = config["runtime"]
    batch_size = int(runtime["batch_size"])
    if batch_size < 1:
        raise ValueError("runtime.batch_size must be positive")
    if max_images is None:
        max_images = config["input"].get("max_images")
    if max_images is not None and max_images < 1:
        raise ValueError("max_images must be positive")

    required = model_record["components"]["forward"]["backend"]
    actual = runtime.get("backend", "auto")
    if actual == "onnxruntime":
        actual = "onnx"
    if actual not in ("auto", required):
        raise ValueError(f"Recipe requires {required}, received {actual}")
    backend = create_backend(dict(runtime, backend=required))
    lineage = build_lineage(model_record, project_path(config["model_path"]), backend)

    with closing(load_samples(config["input"])) as samples:
        batches = _batches(islice(samples, max_images), batch_size)
        with closing(_predict(lineage, batches)) as rows:
            return write_mask_manifest(
                rows, output_path, model_id=model_record["model_id"]
            )
