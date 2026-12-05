"""Convert the TrashNet published test manifest for an image root containing class folders."""

import argparse
from pathlib import Path

from ..ground_truth import write_gt


# Manifest order and model output order are different.
CLASSES = ('glass', 'paper', 'cardboard', 'plastic', 'metal', 'trash')
MODEL_IDS = (1, 3, 0, 4, 2, 5)


def trash_targets(manifest):
    for line in manifest.read_text().splitlines():
        if line.strip():
            filename, label = line.split()
            class_id = int(label) - 1
            if not 0 <= class_id < len(CLASSES):
                raise ValueError(f"Unexpected TrashNet label {label} for {filename}")
            yield (Path(CLASSES[class_id]) / filename).with_suffix('').as_posix(), MODEL_IDS[class_id]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    write_gt(trash_targets(args.manifest), args.output)


if __name__ == '__main__':
    main()
