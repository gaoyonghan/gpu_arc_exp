"""Shared prompt and sample handling for mask benchmarks."""
import io
import os
import shutil
from importlib import import_module

from PIL import Image

encode_mask = import_module("src.lineages.mask-generation.components.postprocessors").encode_mask


def point_sample(key, image, point, mask):
    request = {"sample_id": key, "kind": "image-point", "image": str(image), "point": point}
    return request, {"sample_id": key, "target": encode_mask(mask)}


def parquet_images(data, output, pattern):
    """Export RGB images in the original shard and row order."""
    import pyarrow.parquet as pq

    images = output / "images"
    images.mkdir(exist_ok=True)
    index = 0
    for path in sorted((data / "data").glob(pattern)):
        for batch in pq.ParquetFile(path).iter_batches(batch_size=8):
            for row in batch.to_pylist():
                key = str(index)
                image_path = images / (key + ".png")
                with Image.open(io.BytesIO(row["image"]["bytes"])) as image:
                    image.convert("RGB").save(image_path)
                    size = image.size
                yield {"sample_id": key, "image": str(image_path)}, row, size
                index += 1


def video_request(output, frames_dir, video, limit):
    """Expose selected frames and an empty folder for initialization masks."""
    if video in (".", "..") or "/" in video:
        raise ValueError(f"Invalid video name: {video}")
    frames = sorted((frames_dir / video).glob("*.jpg"))[:limit or None]
    if len(frames) < 3:
        raise ValueError(f"Video evaluation needs at least three frames: {video}")
    links = output / "frames" / video
    initial = output / "initial_masks" / video
    for folder in (links, initial):
        if folder.exists():
            if not (output / "preparation.json").is_file():
                raise FileExistsError(f"Use a fresh output directory: {folder}")
            shutil.rmtree(folder)
        folder.mkdir(parents=True)
    for frame in frames:
        (links / frame.name).symlink_to(os.path.relpath(frame, links))
    names = [p.stem for p in frames]
    request = {
        "sample_id": video, "kind": "video-mask", "video": video,
        "frames_dir": str(links.parent), "initial_masks_dir": str(initial.parent),
        "score_frames": names[1:-1],
    }
    return request, names, initial


def video_target(video, obj, frame, mask):
    group = f"{video}/{obj}"
    return {"sample_id": f"{group}/{frame}.png", "group": group, "target": encode_mask(mask)}
