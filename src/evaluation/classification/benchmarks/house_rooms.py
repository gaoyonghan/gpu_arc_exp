"""Convert House Room Dataset folder names to the room classifier label IDs."""

import argparse
from pathlib import Path

from ..ground_truth import folder_targets, write_gt


CLASS_IDS = {'Bathroom': 2, 'Bedroom': 3, 'Dinning': 4, 'Kitchen': 5, 'Livingroom': 6}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write_gt(folder_targets(args.image_dir, CLASS_IDS), args.output)


if __name__ == "__main__":
    main()
