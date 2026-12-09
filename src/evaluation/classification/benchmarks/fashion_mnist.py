"""Convert Fashion-MNIST IDX labels. Optionally export images with matching sample IDs."""

import argparse
import gzip
import struct
from pathlib import Path

from PIL import Image

from ..ground_truth import write_gt


def read_idx(path):
    if path.suffix == ".gz":
        with gzip.open(path, "rb") as stream:
            return stream.read()
    return path.read_bytes()


def targets(labels_path, images_path, image_dir):
    data = read_idx(labels_path)
    magic, count = struct.unpack(">II", data[:8])
    if magic != 2049 or len(data) != 8 + count:
        raise ValueError("Invalid IDX label file")
    split = labels_path.name.split("-labels")[0]
    if image_dir:
        images = read_idx(images_path)
        magic, size, height, width = struct.unpack(">IIII", images[:16])
        if magic != 2051 or size != count or len(images) != 16 + count * width * height:
            raise ValueError("IDX image and label counts do not match")
        (image_dir / split).mkdir(parents=True, exist_ok=True)
    for index, label in enumerate(data[8:]):
        image_id = f"{split}/{index:05d}"
        if image_dir:
            offset = 16 + index * width * height
            pixels = images[offset : offset + width * height]
            Image.frombytes("L", (width, height), pixels).save(
                image_dir / (image_id + ".png")
            )
        yield image_id, label


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--images", type=Path)
    parser.add_argument("--export-images", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.export_images and not args.images:
        parser.error("--export-images requires a matching --images IDX file")
    write_gt(targets(args.labels, args.images, args.export_images), args.output)


if __name__ == "__main__":
    main()
