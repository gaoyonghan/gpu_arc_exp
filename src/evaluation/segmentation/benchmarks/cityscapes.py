import argparse
from pathlib import Path

import numpy as np
from cityscapesscripts.helpers.labels import labels
from PIL import Image

from src.evaluation.segmentation.ground_truth import write_gt
from src.lineages.segmentation.components.dataset import sample_id
from src.lineages.segmentation.components.masks import encode_array

LABEL_SUFFIX = "_gtFine_labelIds.png"
CLASS_NAMES = {label.trainId: label.name for label in labels if not label.ignoreInEval}
TRAIN_IDS = np.full(256, 255, dtype=np.uint8)
for label in labels:
    if not label.ignoreInEval:
        TRAIN_IDS[label.id] = label.trainId


def decode_target(mask):
    """Map official label IDs to the checkpoint's Cityscapes train IDs."""
    indices = np.ravel_multi_index((mask,), TRAIN_IDS.shape)
    return TRAIN_IDS[indices]


def _labels(labels_dir):
    for path in sorted(labels_dir.rglob(f"*{LABEL_SUFFIX}")):
        image_name = path.name.removesuffix(LABEL_SUFFIX) + "_leftImg8bit.png"
        with Image.open(path) as image:
            mask = decode_target(np.asarray(image))
        yield sample_id(path.with_name(image_name), labels_dir), encode_array(mask)


def write_ground_truth(labels_dir, output):
    """Convert official Cityscapes labels to evaluation train IDs."""
    return write_gt(_labels(Path(labels_dir)), output)


def write_manifest_ground_truth(dataset, output, max_images=None):
    from .manifest import write_manifest_ground_truth as write_dataset

    return write_dataset(dataset, output, max_images)


def main():
    parser = argparse.ArgumentParser(
        description="Convert Cityscapes gtFine labelIds to JSON masks"
    )
    parser.add_argument(
        "--labels-dir",
        type=Path,
        default=Path("../../dataset/Cityscapes/gtFine_trainvaltest/gtFine/val"),
        help="The gtFine split (default from the project root: %(default)s)",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    count = write_ground_truth(args.labels_dir, args.output)
    print(f"Ground truth written for {count} images: {args.output}")


if __name__ == "__main__":
    main()
