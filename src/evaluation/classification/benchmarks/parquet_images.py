"""Convert labelled Parquet image shards. Optionally materialize the matching inference inputs."""

import argparse
import json
from io import BytesIO
from pathlib import Path

from ._records import write_gt


def parquet_targets(shards, columns, class_maps, image_column, image_dir):
    import pyarrow.parquet as pq
    from PIL import Image

    fields = columns + ([image_column] if image_dir else [])
    for shard in shards:
        index = 0
        for batch in pq.ParquetFile(shard).iter_batches(columns=fields, batch_size=64):
            for row in batch.to_pylist():
                image_id = f"{shard.stem}/{index}"
                index += 1
                labels = {name: class_maps[name][str(row[name])] if name in class_maps else row[name] for name in columns}
                if image_dir:
                    entry = row[image_column]
                    source = BytesIO(entry["bytes"]) if entry.get("bytes") is not None else shard.parent / entry["path"]
                    target_path = image_dir / (image_id + ".png")
                    target_path.parent.mkdir(parents=True, exist_ok=True)
                    with Image.open(source) as image:
                        image.convert("RGB").save(target_path)
                yield image_id, labels[columns[0]] if len(columns) == 1 else labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shards", type=Path, nargs="+", required=True, help="Files of one evaluation split")
    parser.add_argument("--labels", nargs="+", default=["label"], help="One column per classification head")
    parser.add_argument("--class-map", type=Path, help='JSON e.g. {"label": {"cat": 0, "dog": 1}}')
    parser.add_argument("--image-column", default="image")
    parser.add_argument("--export-images", type=Path, help="Write inputs as <shard>/<row>.png for recursive inference")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    maps = json.loads(args.class_map.read_text()) if args.class_map else {}
    write_gt(parquet_targets(args.shards, args.labels, maps, args.image_column, args.export_images), args.output)


if __name__ == "__main__":
    main()
