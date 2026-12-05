"""Read FER2013 or FER+ labels. Both CSV files use the original FER row order."""

import argparse
import csv
from pathlib import Path

from PIL import Image

from ..ground_truth import write_gt


def fer_targets(csv_path, split, class_map, votes_path=None, image_dir=None, vote_label=None):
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
            label = vote_label(votes[index]) if votes_path else row['emotion']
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
    parser.add_argument('--happy-sad', action='store_true', help='Keep happiness (0) and sadness (1)')
    parser.add_argument('--export-images', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    labels = {"0": None, "1": None, "2": None, "3": 0, "4": 1, "5": None, "6": None} if args.happy_sad else None
    write_gt(fer_targets(args.csv, args.split, labels, image_dir=args.export_images), args.output)


if __name__ == '__main__':
    main()
