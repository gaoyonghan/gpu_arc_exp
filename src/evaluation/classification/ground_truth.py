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
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=output.parent, delete=False
    ) as stream:
        temporary = Path(stream.name)
        try:
            for sample_id, target in rows:
                if not sample_id or sample_id in seen:
                    raise ValueError(f"Empty or duplicate image ID: {sample_id!r}")
                seen.add(sample_id)
                labels = target.values() if isinstance(target, dict) else [target]
                if not labels or any(
                    type(label) is not int or label < 0 for label in labels
                ):
                    raise ValueError(f"Invalid target for {sample_id}: {target!r}")
                stream.write(
                    json.dumps(
                        {"sample_id": sample_id, "target": target}, ensure_ascii=False
                    )
                    + "\n"
                )
            if not seen:
                raise ValueError("No labelled samples in this split")
            stream.close()
            temporary.replace(output)
        finally:
            temporary.unlink(missing_ok=True)
    return len(seen)


def _shard_batches(shard, fields):
    if shard.suffix.lower() in {".arrow", ".ipc"}:
        import pyarrow as pa
        from pyarrow import ipc

        with pa.memory_map(str(shard), "r") as source:
            if source.read_at(6, 0) == b"ARROW1":
                reader = ipc.open_file(source)
                batches = (
                    reader.get_batch(i) for i in range(reader.num_record_batches)
                )
            else:
                batches = ipc.open_stream(source)
            for batch in batches:
                batch = batch.select(fields)
                for offset in range(0, batch.num_rows, 64):
                    yield batch.slice(offset, 64)
        return

    import pyarrow.parquet as pq

    yield from pq.ParquetFile(shard).iter_batches(columns=fields, batch_size=64)


def parquet_targets(shards, columns, image_column, image_dir):
    from PIL import Image

    fields = columns + ([image_column] if image_dir else [])
    for shard in shards:
        index = 0
        for batch in _shard_batches(shard, fields):
            for row in batch.to_pylist():
                image_id = f"{shard.stem}/{index}"
                index += 1
                labels = {
                    name: int(row[name]) if isinstance(row[name], bool) else row[name]
                    for name in columns
                }
                if image_dir:
                    entry = row[image_column]
                    if isinstance(entry, bytes):
                        source = BytesIO(entry)
                    elif entry["bytes"] is not None:
                        source = BytesIO(entry["bytes"])
                    else:
                        source = shard.parent / entry["path"]
                    target_path = image_dir / (image_id + ".png")
                    target_path.parent.mkdir(parents=True, exist_ok=True)
                    with Image.open(source) as image:
                        image.convert("RGB").save(target_path)
                yield image_id, labels[columns[0]] if len(columns) == 1 else labels


def parquet_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--shards",
        type=Path,
        nargs="+",
        required=True,
        help="Parquet or Arrow IPC shards of the selected split",
    )
    parser.add_argument(
        "--export-images", type=Path, help="Export matching images as <shard>/<row>.png"
    )
    parser.add_argument("--output", type=Path, required=True)
    return parser


def convert_parquet(args, columns=("label",), image_column="image", label_ids=None):
    rows = parquet_targets(args.shards, list(columns), image_column, args.export_images)
    if label_ids is not None:
        rows = ((image_id, label_ids[label]) for image_id, label in rows)
    write_gt(rows, args.output)


def folder_targets(root, class_ids):
    for image in list_images(root, recursive=True):
        relative = image.relative_to(root)
        folder = next(
            (name for name in reversed(relative.parts[:-1]) if name in class_ids), None
        )
        if folder is None:
            raise ValueError(f"No class directory in {relative}")
        yield sample_id(image, root), class_ids[folder]


def convert_class_folders(description, class_names):
    """Use the same class order for the full release and any selection of its images."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--image-dir", type=Path, required=True, help="Root used for inference"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    class_ids = {name: index for index, name in enumerate(class_names)}
    write_gt(folder_targets(args.image_dir, class_ids), args.output)


def convert_synset_folders(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--image-dir",
        type=Path,
        required=True,
        help="Extracted image tree with WNID folders",
    )
    parser.add_argument(
        "--synsets",
        type=Path,
        required=True,
        help="Full ordered WNID list for this release, one WNID per line",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write_gt(synset_targets(args.image_dir, args.synsets), args.output)


def synset_targets(image_dir, synsets):
    names = [
        line.split()[0] for line in synsets.read_text().splitlines() if line.strip()
    ]
    if len(names) != len(set(names)):
        raise ValueError("Duplicate WNID in the class list")
    return folder_targets(image_dir, {name: i for i, name in enumerate(names)})
