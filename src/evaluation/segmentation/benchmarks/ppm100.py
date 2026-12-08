import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from src.lineages.segmentation.components.dataset import sample_id
from src.lineages.segmentation.components.masks import encode_array

from ..ground_truth import write_gt


def _labels(labels_dir, threshold):
    for path in sorted(labels_dir.glob("*.jpg")):
        with Image.open(path) as image:
            mask = (np.asarray(image.convert("L")) / 255.0 >= threshold).astype(
                np.uint8
            )
        yield sample_id(path, labels_dir), encode_array(mask)


def write_ground_truth(labels_dir, output, threshold):
    return write_gt(_labels(Path(labels_dir), threshold), output)


def write_manifest_ground_truth(dataset, output, max_images=None):
    from .manifest import write_manifest_ground_truth as write_dataset

    return write_dataset(dataset, output, max_images)


def main():
    parser = argparse.ArgumentParser(description="Convert PPM-100 alpha to JSON masks")
    parser.add_argument(
        "--labels-dir",
        type=Path,
        default=Path("../../dataset/PPM-100/PPM-100/val/alpha"),
    )
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    count = write_ground_truth(args.labels_dir, args.output, args.threshold)
    print(f"Ground truth written for {count} images: {args.output}")


if __name__ == "__main__":
    main()
