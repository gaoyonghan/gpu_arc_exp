"""Convert StreetScapes city annotations by matching image UUIDs to the original metadata."""

import argparse
from pathlib import Path

import pyarrow.parquet as pq

from src.data.image_folder import list_images, sample_id

from ..ground_truth import write_gt


def targets(metadata, image_dir):
    images = {
        p.stem: sample_id(p, image_dir) for p in list_images(image_dir, recursive=True)
    }
    for batch in pq.ParquetFile(metadata).iter_batches(columns=["uuid", "city_id"]):
        for row in batch.to_pylist():
            if row["uuid"] in images:
                yield images.pop(row["uuid"]), row["city_id"]
    if images:
        raise ValueError(f"{len(images)} images have no city annotation")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write_gt(targets(args.metadata, args.image_dir), args.output)


if __name__ == "__main__":
    main()
