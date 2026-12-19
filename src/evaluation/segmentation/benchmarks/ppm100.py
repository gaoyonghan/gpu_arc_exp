import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from src.pipeline import segmentation

from ..ground_truth import write_gt
from . import manifest


def _labels(labels_dir, threshold):
    for path in sorted(labels_dir.glob("*.jpg")):
        with Image.open(path) as image:
            mask = (np.asarray(image.convert("L")) / 255.0 >= threshold).astype(
                np.uint8
            )
        yield (
            segmentation.sample_id(path, labels_dir),
            {
                "mask": mask,
                "categories": {0: "background", 1: "foreground"},
                "foreground_id": 1,
            },
        )


def write_ground_truth(labels_dir, output, threshold):
    return write_gt(_labels(Path(labels_dir), threshold), output)


def write_manifest_ground_truth(dataset, output, max_images=None):
    return manifest.write_manifest_ground_truth(dataset, output, max_images)


def main():
    parser = argparse.ArgumentParser(description="Convert PPM-100 alpha to masks")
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
