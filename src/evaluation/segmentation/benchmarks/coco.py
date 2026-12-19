"""COCO instance annotations in a directory, ZIP archive or prepared dataset."""

import json
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

from src.pipeline.segmentation import sample_id

from ..ground_truth import instance_target, write_gt
from .manifest import main, write_manifest_ground_truth

__all__ = ["write_ground_truth", "write_manifest_ground_truth"]


def write_ground_truth(
    output,
    labels_dir=None,
    archive_path=None,
    annotations_file="_annotations.coco.json",
):
    if (labels_dir is None) == (archive_path is None):
        raise ValueError("Set labels_dir or archive_path for COCO annotations")
    if archive_path:
        with ZipFile(archive_path) as archive:
            document = json.loads(archive.read(annotations_file))
    else:
        document = json.loads(
            (Path(labels_dir) / annotations_file).read_text(encoding="utf-8-sig")
        )
    classes = {entry["id"]: entry["name"] for entry in document["categories"]}
    annotations = defaultdict(list)
    for item in document["annotations"]:
        annotations[item["image_id"]].append(item)

    def rows():
        for image in document["images"]:
            shape = (image["height"], image["width"])
            yield (
                sample_id(image["file_name"], "."),
                instance_target(annotations[image["id"]], shape, classes),
            )

    return write_gt(rows(), output)


if __name__ == "__main__":
    main("coco")
