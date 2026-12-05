import argparse
import json
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile

from src.data.image_folder import list_images, sample_id


def write_gt(rows, output):
    """Publish one complete JSONL; duplicate image IDs would lose labels in evaluate.py."""
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    seen = set()
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            for sample_id, target in rows:
                if not sample_id or sample_id in seen:
                    raise ValueError(f"Empty or duplicate image ID: {sample_id!r}")
                seen.add(sample_id)
                labels = target.values() if isinstance(target, dict) else [target]
                if not labels or any(type(label) is not int or label < 0 for label in labels):
                    raise ValueError(f"Invalid target for {sample_id}: {target!r}")
                stream.write(json.dumps({"sample_id": sample_id, "target": target}, ensure_ascii=False) + "\n")
            if not seen:
                raise ValueError("No labelled samples in this split")
            stream.close()
            temporary.replace(output)
        finally:
            temporary.unlink(missing_ok=True)
    return len(seen)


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
                labels = {name: class_maps[name][row[name]] if name in class_maps else row[name] for name in columns}
                if image_dir:
                    entry = row[image_column]
                    source = BytesIO(entry["bytes"]) if entry.get("bytes") is not None else shard.parent / entry["path"]
                    target_path = image_dir / (image_id + ".png")
                    target_path.parent.mkdir(parents=True, exist_ok=True)
                    with Image.open(source) as image:
                        image.convert("RGB").save(target_path)
                yield image_id, labels[columns[0]] if len(columns) == 1 else labels


def parquet_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--shards', type=Path, nargs='+', required=True, help='Parquet files of the selected split')
    parser.add_argument('--export-images', type=Path, help='Export matching images as <shard>/<row>.png')
    parser.add_argument('--output', type=Path, required=True)
    return parser


def convert_parquet(args, columns=('label',), class_maps=None, image_column='image'):
    rows = parquet_targets(args.shards, list(columns), class_maps or {}, image_column, args.export_images)
    write_gt(rows, args.output)


def folder_targets(root, class_ids):
    for image in list_images(root, recursive=True):
        relative = image.relative_to(root)
        folder = next((name for name in reversed(relative.parts[:-1]) if name in class_ids), None)
        if folder is None:
            raise ValueError(f"No class directory in {relative}")
        yield sample_id(image, root), class_ids[folder]
