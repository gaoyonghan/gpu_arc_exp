import argparse
from os.path import relpath
from pathlib import Path

import numpy as np
from cityscapesscripts.helpers.labels import labels

from src.evaluation.segmentation.ground_truth import write_gt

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


def write_ground_truth(labels_dir, output):
    """Index one Cityscapes split using the paths of its corresponding images."""
    labels_dir = Path(labels_dir).resolve()
    output = Path(output).resolve()
    rows = (
        (
            path.relative_to(labels_dir).as_posix().removesuffix(LABEL_SUFFIX)
            + "_leftImg8bit",
            Path(relpath(path, output.parent)).as_posix(),
        )
        for path in sorted(labels_dir.rglob(f"*{LABEL_SUFFIX}"))
    )
    return write_gt(rows, output)


def main():
    parser = argparse.ArgumentParser(
        description="Index Cityscapes gtFine labelIds PNGs"
    )
    parser.add_argument(
        "--labels-dir", type=Path, required=True, help="The gtFine split"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    count = write_ground_truth(args.labels_dir, args.output)
    print(f"Ground truth written for {count} images: {args.output}")


if __name__ == "__main__":
    main()
