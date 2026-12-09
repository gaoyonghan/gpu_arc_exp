"""Convert labelled Dogs vs Cats Redux training images (cat.123.jpg or dog.123.jpg)."""

import argparse
from pathlib import Path

from src.data.image_folder import list_images, sample_id

from ..ground_truth import write_gt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    classes = {"cat": 0, "dog": 1}
    write_gt(
        (
            (sample_id(p, args.image_dir), classes[p.name.split(".")[0]])
            for p in list_images(args.image_dir)
        ),
        args.output,
    )


if __name__ == "__main__":
    main()
