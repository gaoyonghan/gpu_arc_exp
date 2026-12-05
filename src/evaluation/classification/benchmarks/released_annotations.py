"""Convert a released classification annotations.json, retaining its labelled evaluation split."""

import argparse
import csv
import json
from pathlib import Path, PurePosixPath

from src.data.image_folder import IMAGE_SUFFIXES, list_images, sample_id
from ._records import write_gt


def load_head(path):
    if path.suffix == ".jsonl":
        with path.open(encoding="utf-8") as stream:
            samples = [{"sample_id": row["id"], "label": row["target"]}
                       for row in map(json.loads, stream) if row["target"] is not None]
    else:
        samples = json.loads(path.read_text(encoding="utf-8"))["samples"]
    labels = {row["sample_id"]: row["label"] for row in samples}
    if len(labels) != len(samples):
        raise ValueError(f"Duplicate source IDs in {path}")
    return labels


def source_targets(path, heads):
    if path:
        return load_head(path).items()
    per_head = {name: load_head(Path(filename)) for name, filename in heads}
    first = next(iter(per_head.values()))
    if any(labels.keys() != first.keys() for labels in per_head.values()):
        raise ValueError("Attribute files contain different samples")
    return ((key, {name: labels[key] for name, labels in per_head.items()}) for key in first)


def canonical_id(source_id, prefix, filenames):
    if filenames is not None:
        filename = filenames[source_id]
    else:
        filename = source_id.replace("\\", "/")
        if prefix:
            filename = PurePosixPath(filename).relative_to(prefix).as_posix()
    path = PurePosixPath(filename)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Expected an ID relative to the inference image directory: {path}")
    if path.suffix.lower() in IMAGE_SUFFIXES or path.suffix.lower() == ".jfif":
        path = path.with_suffix("")
    return path.as_posix()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--annotations", type=Path)
    group.add_argument("--head", nargs=2, action="append", metavar=("NAME", "ANNOTATIONS"))
    ids = parser.add_mutually_exclusive_group()
    ids.add_argument("--strip-prefix", help="Original path prefix of the inference image directory")
    ids.add_argument("--id-map", type=Path, help="CSV: source_id,file_name (relative to the inference image directory)")
    parser.add_argument("--image-dir", type=Path, help="Check every output ID against the actual inference image directory")
    parser.add_argument("--class-map", type=Path, help="JSON mapping archived single-head class IDs to model IDs")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    filenames = None
    if args.id_map:
        with args.id_map.open(newline="", encoding="utf-8") as stream:
            filenames = {}
            for row in csv.DictReader(stream):
                if row['source_id'] in filenames:
                    raise ValueError(f"Duplicate source_id in {args.id_map}: {row['source_id']}")
                filenames[row['source_id']] = row['file_name']
    if args.head and args.class_map:
        parser.error("--class-map applies only to single-head annotations")
    class_map = json.loads(args.class_map.read_text()) if args.class_map else None
    image_ids = None
    if args.image_dir:
        image_ids = {sample_id(path, args.image_dir) for path in list_images(args.image_dir, recursive=True)}

    def rows():
        for key, label in source_targets(args.annotations, args.head):
            image_id = canonical_id(key, args.strip_prefix, filenames)
            if image_ids is not None and image_id not in image_ids:
                raise ValueError(f"No inference image for {key!r}. Set --strip-prefix or supply --id-map.")
            yield image_id, class_map[str(label)] if class_map else label

    write_gt(rows(), args.output)


if __name__ == "__main__":
    main()
