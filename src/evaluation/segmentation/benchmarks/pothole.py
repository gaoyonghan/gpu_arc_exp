import argparse
import json
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

from pycocotools import mask as mask_api

from src.lineages.segmentation.components.dataset import sample_id
from src.lineages.segmentation.components.masks import encode_instances

from ..ground_truth import write_gt


def _encode_annotation(annotation, height, width):
    segmentation = annotation["segmentation"]
    if isinstance(segmentation, list):
        segmentation = mask_api.merge(mask_api.frPyObjects(segmentation, height, width))
    elif isinstance(segmentation["counts"], list):
        segmentation = mask_api.frPyObjects(segmentation, height, width)
    if isinstance(segmentation["counts"], bytes):
        segmentation = dict(segmentation, counts=segmentation["counts"].decode("ascii"))
    return {
        "category_id": annotation["category_id"],
        "segmentation": segmentation,
        "area": annotation["area"],
        "iscrowd": annotation["iscrowd"],
    }


def _labels(images, annotations):
    for image in images:
        height, width = image["height"], image["width"]
        converted = [
            _encode_annotation(annotation, height, width)
            for annotation in annotations[image["id"]]
        ]
        identifier = sample_id(image["file_name"], ".")
        yield identifier, encode_instances(converted, (height, width))


def write_ground_truth(archive_path, output):
    with ZipFile(archive_path) as archive:
        dataset = json.loads(archive.read("_annotations.coco.json"))
    annotations = defaultdict(list)
    for annotation in dataset["annotations"]:
        annotations[annotation["image_id"]].append(annotation)
    return write_gt(_labels(dataset["images"], annotations), output)


def write_manifest_ground_truth(dataset, output, max_images=None):
    from .manifest import write_manifest_ground_truth as write_dataset

    return write_dataset(dataset, output, max_images)


def main():
    parser = argparse.ArgumentParser(
        description="Convert Pothole validation labels to JSON RLE"
    )
    parser.add_argument(
        "--archive", type=Path, default=Path("../../dataset/Pothole/data/valid.zip")
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    count = write_ground_truth(args.archive, args.output)
    print(f"Ground truth written for {count} images: {args.output}")


if __name__ == "__main__":
    main()
