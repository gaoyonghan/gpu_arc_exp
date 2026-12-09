"""Convert SPIDER metadata for the same split and center tiles selected by src.data.spider_tiles."""

import argparse
import json
from pathlib import Path

from ..ground_truth import write_gt

CLASSES = (
    "Adenocarcinoma high grade",
    "Adenocarcinoma low grade",
    "Adenoma high grade",
    "Adenoma low grade",
    "Fat",
    "Hyperplastic polyp",
    "Inflammation",
    "Mucus",
    "Muscle",
    "Necrosis",
    "Sessile serrated lesion",
    "Stroma healthy",
    "Vessels",
)


def spider_targets(metadata, split):
    class_ids = {name: index for index, name in enumerate(CLASSES)}
    for tile in json.loads(metadata.read_text(encoding="utf-8")):
        if tile["split"] == split:
            yield (
                Path(tile["image_name"]).with_suffix("").as_posix(),
                class_ids[tile["class"]],
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write_gt(spider_targets(args.metadata, args.split), args.output)


if __name__ == "__main__":
    main()
