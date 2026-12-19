"""Task entry point and shared prediction/ground-truth mask persistence."""

import json
import os
from contextlib import ExitStack, contextmanager
from fcntl import LOCK_EX, LOCK_SH, flock
from itertools import islice
from pathlib import Path
from shutil import rmtree
from zipfile import ZipFile

import numpy as np
from PIL import Image

from src.data.image_folder import (
    IMAGE_SUFFIXES,
    list_images,
    load_rgb_images,
    sample_id,
)
from src.evaluation.segmentation.benchmarks import manifest
from src.lineages.segmentation.contracts import Sample
from src.registry import build_lineage
from src.runtime import create_backend


def list_archive_images(archive_path):
    with ZipFile(archive_path) as archive:
        return sorted(
            member.filename
            for member in archive.infolist()
            if not member.is_dir()
            and Path(member.filename).suffix.lower() in IMAGE_SUFFIXES
        )


def load_archive_images(paths, archive_path):
    images = []
    with ZipFile(archive_path) as archive:
        for path in paths:
            with archive.open(path) as stream, Image.open(stream) as image:
                images.append(image.convert("RGB"))
    return images


def project_path(path):
    return Path(__file__).resolve().parents[2] / Path(path).expanduser()


def save_mask(array, path):
    """Use a lossless grayscale PNG when possible. Never truncate IDs or quantize floats."""
    data = np.asarray(array)
    if (
        data.ndim < 2
        or not data.size
        or data.dtype.kind not in "biuf"
        or not np.isfinite(data).all()
    ):
        raise ValueError(
            "Mask must be a finite, nonempty numeric array with at least two axes"
        )
    png = (
        data.ndim == 2
        and data.dtype.kind in "biu"
        and data.min() >= 0
        and data.max() <= 65535
    )
    target = Path(str(path) + (".png" if png else ".npy"))
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("xb") as stream:
        if png:
            dtype = np.uint8 if data.max() <= 255 else np.uint16
            Image.fromarray(data.astype(dtype, copy=False)).save(stream, format="PNG")
        else:
            np.save(stream, data, allow_pickle=False)
    return target


@contextmanager
def lock_mask_directories(*manifests, exclusive=False):
    """Keep mask paths stable while indexes are being read or replaced."""
    parents = {Path(manifest).parent.resolve() for manifest in manifests}
    with ExitStack() as stack:
        for parent in sorted(parents):
            descriptor = os.open(parent, os.O_RDONLY | os.O_DIRECTORY)
            stack.callback(os.close, descriptor)
            flock(descriptor, LOCK_EX if exclusive else LOCK_SH)
        yield


@contextmanager
def _stage_masks(output, mask_root):
    staging = output.with_name(f".{output.name}.staging")
    index = staging / "index.jsonl"
    staged_masks = staging / mask_root
    published = output.parent / mask_root
    previous = staging / "previous"

    def clear_staging():
        # The staged index disappears once it has been published.
        if index.exists():
            if not staged_masks.exists() and published.exists():
                published.rename(staged_masks)
            if previous.exists():
                previous.rename(published)
        rmtree(staging)

    with lock_mask_directories(output, exclusive=True):
        if staging.exists():
            clear_staging()
        staged_masks.mkdir(parents=True)
        try:
            yield staging, index
            if published.exists():
                published.rename(previous)
            staged_masks.rename(published)
            index.replace(output)
        finally:
            clear_staging()


def write_mask_manifest(rows, output, field, mask_dir, **metadata):
    """Write masks first and publish their JSONL index last."""
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    mask_root = Path(mask_dir)
    with _stage_masks(output, mask_root) as (staging, index):
        count = 0
        seen = set()
        with index.open("w", encoding="utf-8") as stream:
            for identifier, payload in rows:
                sample_path = Path(identifier)
                if (
                    not sample_path.parts
                    or sample_path.is_absolute()
                    or ".." in sample_path.parts
                ):
                    raise ValueError(f"Invalid sample ID: {identifier!r}")

                if sample_path in seen:
                    raise ValueError(f"Duplicate sample ID {identifier!r}")
                seen.add(sample_path)
                info = dict(payload)
                for key in ("mask", "alpha", "segment_ids"):
                    if key not in info:
                        continue
                    base = staging / mask_root
                    if key != "mask":
                        base = base / ("_" + key)
                    target = save_mask(info[key], base / sample_path)
                    info[key] = target.relative_to(staging).as_posix()
                record = {"sample_id": identifier, **metadata, field: info}
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                count += 1
        if not count:
            raise ValueError(f"No samples to write to {output}")
    return count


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


def _manifest_samples(path):
    def read(name, mode):
        file = path.parent / name
        if file.suffix.lower() == ".npy":
            return np.load(file, allow_pickle=False)
        with Image.open(file) as image:
            return image.convert(mode) if mode else np.asarray(image.copy())

    with path.open(encoding="utf-8") as rows:
        for line in rows:
            if not line.strip():
                continue
            row = json.loads(line)
            metadata = row.get("metadata", {})
            for field in (
                "text_prompt",
                "boxes_xyxy",
                "axis_order",
                "affine",
                "spacing_zyx",
            ):
                if field in row:
                    metadata[field] = row[field]
            if "prompt_mask" in row:
                metadata["prompt_masks"] = read(row["prompt_mask"], None)
            yield Sample(row["sample_id"], read(row["image"], "RGB"), metadata)


def _inputs(config, batch_size, max_images):
    archive = None
    if "image_dir" in config:
        root = project_path(config["image_dir"])
        paths = list_images(root, config.get("recursive", False))
    elif "image_archive" in config:
        root = Path(".")
        archive = project_path(config["image_archive"])
        paths = list_archive_images(archive)
    elif "manifest" in config:
        yield from _batches(
            islice(_manifest_samples(project_path(config["manifest"])), max_images),
            batch_size,
        )
        return
    else:
        dataset = manifest.ManifestDataset.from_config(config)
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
    runtime_config = dict(config["runtime"])
    required = model_record["components"]["forward"]["backend"]
    actual = runtime_config.get("backend", "auto")
    if actual == "onnx":
        actual = "onnxruntime"
    if actual not in ("auto", required):
        raise ValueError(f"Recipe requires {required}, received {actual}")
    runtime_config["backend"] = required
    batch_size = int(runtime_config["batch_size"])

    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    backend = create_backend(runtime_config)
    lineage = build_lineage(model_record, project_path(config["model_path"]), backend)
    input_config = config["input"]
    if max_images is None:
        max_images = input_config.get("max_images")
    batches = _inputs(input_config, batch_size, max_images)
    output_stem = Path(output_path).stem
    mask_dir = "masks" if output_stem == "predictions" else f"{output_stem}_masks"
    rows = _predict(lineage, batches)
    return write_mask_manifest(
        rows, output_path, "predictions", mask_dir, model_id=config["model_id"]
    )
