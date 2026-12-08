import base64
import json
import os
import zlib
from contextlib import ExitStack, contextmanager
from fcntl import LOCK_EX, LOCK_SH, flock
from pathlib import Path
from shutil import rmtree

import numpy as np


def encode_array(mask, axes=None):
    axes = axes or {2: "YX", 3: "ZYX"}[mask.ndim]
    data = base64.b64encode(zlib.compress(mask.tobytes(order="C"))).decode("ascii")
    return {
        "encoding": "zlib+base64",
        "shape": list(mask.shape),
        "axes": axes,
        "dtype": mask.dtype.str if mask.dtype.itemsize > 1 else mask.dtype.name,
        "order": "C",
        "data": data,
    }


def decode_array(payload):
    if payload["encoding"] != "zlib+base64":
        raise ValueError(f"Expected a compressed array, got {payload['encoding']}")
    data = zlib.decompress(base64.b64decode(payload["data"]))
    return np.frombuffer(data, dtype=payload["dtype"]).reshape(
        payload["shape"], order=payload["order"]
    )


def encode_instances(instances, shape):
    return {"encoding": "coco_rle", "shape": list(shape), "instances": instances}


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
    """Write JSON masks first and publish their JSONL index last."""
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    mask_root = Path(mask_dir)
    with _stage_masks(output, mask_root) as (staging, index):
        count = 0
        with index.open("w", encoding="utf-8") as stream:
            for identifier, payload in rows:
                sample_path = Path(identifier)
                if (
                    not sample_path.parts
                    or sample_path.is_absolute()
                    or ".." in sample_path.parts
                ):
                    raise ValueError(f"Invalid sample ID: {identifier!r}")
                relative = mask_root / f"{identifier}.json"
                destination = staging / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                with destination.open("x", encoding="utf-8") as mask:
                    json.dump(payload, mask, separators=(",", ":"))
                record = {
                    "sample_id": identifier,
                    **metadata,
                    field: {"mask": relative.as_posix()},
                }
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                count += 1
        if not count:
            raise ValueError(f"No samples to write to {output}")
    return count
