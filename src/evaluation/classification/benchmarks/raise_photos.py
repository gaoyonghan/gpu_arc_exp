"""Generate authenticity GT for the RAISE camera photographs (real=0, synthetic=1)."""

import argparse
from pathlib import Path

from src.data.image_folder import list_images, sample_id

from ..ground_truth import write_gt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--image-dir", type=Path, required=True, help="Extracted RAISE photographs"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    images = list_images(args.image_dir, recursive=True)
    write_gt(((sample_id(image, args.image_dir), 0) for image in images), args.output)


if __name__ == "__main__":
    main()
