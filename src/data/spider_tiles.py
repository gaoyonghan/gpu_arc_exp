"""Prepare SPIDER's center and context tiles as lossless RGB inputs for inference."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

from PIL import Image


TILE_SIZE = 224
GRID_SIZE = 5


def stitch(record, archive):
    image = Image.new("RGB", (GRID_SIZE * TILE_SIZE,) * 2)
    for row in range(GRID_SIZE):
        for column in range(GRID_SIZE):
            center = row == column == GRID_SIZE // 2
            name = record["image_name"] if center else record["context_info"][f"{row}_{column}"]
            with archive.open(name) as source, Image.open(source) as tile:
                if tile.size != (TILE_SIZE, TILE_SIZE):
                    raise ValueError(f"Expected a {TILE_SIZE}×{TILE_SIZE} tile: {name}")
                image.paste(tile.convert("RGB"), (column * TILE_SIZE, row * TILE_SIZE))
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", required=True, type=Path)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--split", help="Select records from this metadata split")
    args = parser.parse_args()
    records = json.loads(args.metadata.read_text(encoding="utf-8"))
    with ZipFile(args.archive) as archive:
        for record in records:
            if args.split and record["split"] != args.split:
                continue
            name = Path(record["image_name"]).with_suffix(".png")
            if name.is_absolute() or ".." in name.parts:
                raise ValueError(f"Expected a relative image name: {name}")
            output = args.output_dir / name
            output.parent.mkdir(parents=True, exist_ok=True)
            with stitch(record, archive) as image:
                image.save(output)


if __name__ == "__main__":
    main()
