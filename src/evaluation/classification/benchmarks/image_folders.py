"""Read labels encoded in directory names, using the model's explicit class IDs."""

import argparse
import json
from pathlib import Path

from src.data.image_folder import list_images, sample_id
from ._records import write_gt


def folder_targets(root, class_ids, split_file=None):
    if split_file is None:
        images = list_images(root, recursive=True)
    else:
        images = (root / name for name in split_file.read_text().splitlines() if name)
    for image in images:
        relative = image.relative_to(root)
        if not image.is_file():
            raise FileNotFoundError(image)
        folder = next((name for name in reversed(relative.parts[:-1]) if name in class_ids), None)
        if folder is None:
            raise ValueError(f"No class directory in {relative}")
        yield sample_id(image, root), class_ids[folder]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--class-map", type=Path, required=True, help="JSON mapping directory names to output class IDs")
    parser.add_argument("--split-file", type=Path, help="One image path per line, relative to --image-dir")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write_gt(folder_targets(args.image_dir, json.loads(args.class_map.read_text()), args.split_file), args.output)


if __name__ == "__main__":
    main()
