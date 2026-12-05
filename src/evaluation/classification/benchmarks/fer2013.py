"""Read FER2013 or FER+ labels. Both CSV files use the original FER row order."""

import argparse
import csv
import json
from pathlib import Path

from PIL import Image

from ._records import write_gt


VOTE_COLUMNS = ('neutral', 'happiness', 'surprise', 'sadness', 'anger', 'disgust', 'fear', 'contempt', 'unknown', 'NF')


def majority(votes):
    counts = {name: int(votes[name]) for name in VOTE_COLUMNS if int(votes[name]) > 1}
    if counts:
        name = max(counts, key=counts.get)
        if name not in ('unknown', 'NF') and 2 * counts[name] > sum(counts.values()):
            return name
    return None


def fer_targets(csv_path, split, class_map, votes_path=None, image_dir=None):
    votes = []
    if votes_path:
        with votes_path.open(encoding="utf-8-sig", newline="") as stream:
            votes = list(csv.DictReader(stream))
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        for index, row in enumerate(csv.DictReader(stream)):
            if row['Usage'] != split:
                continue
            if votes_path and votes[index]['Usage'] != split:
                raise ValueError(f"FER2013 and FER+ split mismatch at row {index}")
            label = majority(votes[index]) if votes_path else row['emotion']
            if label is None:
                continue
            target = class_map[label] if class_map is not None else int(label)
            if target is None:  # An explicit null excludes that class from this benchmark.
                continue
            image_id = f"fer{index:07d}"
            if image_dir:
                pixels = bytes(map(int, row['pixels'].split()))
                image_dir.mkdir(parents=True, exist_ok=True)
                with Image.frombytes('L', (48, 48), pixels) as image:
                    image.save(image_dir / (image_id + '.png'))
            yield image_id, target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--csv', type=Path, required=True)
    parser.add_argument('--split', default='PrivateTest')
    parser.add_argument('--votes', type=Path, help='FER+ fer2013new.csv')
    parser.add_argument('--class-map', type=Path, help='FER labels or vote names to model IDs; null excludes a class')
    parser.add_argument('--export-images', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.votes and not args.class_map:
        parser.error('--votes needs a --class-map from vote names to model IDs')
    mapping = json.loads(args.class_map.read_text()) if args.class_map else None
    write_gt(fer_targets(args.csv, args.split, mapping, args.votes, args.export_images), args.output)


if __name__ == '__main__':
    main()
