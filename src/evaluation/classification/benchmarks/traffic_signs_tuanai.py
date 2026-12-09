"""Read the category number from traffic_signs_tuanai image folders."""

import argparse
from pathlib import Path

from src.data.image_folder import list_images, sample_id

from ..ground_truth import write_gt


def targets(root):
    for image in list_images(root, recursive=True):
        yield sample_id(image, root), int(image.parent.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write_gt(targets(args.image_dir), args.output)


if __name__ == "__main__":
    main()
