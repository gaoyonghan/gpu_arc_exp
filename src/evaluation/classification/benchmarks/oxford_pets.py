"""Convert Oxford-IIIT Pet's annotations/test.txt (species or breed)."""

import argparse
from pathlib import Path

from ..ground_truth import write_gt


def pet_targets(split_file, task):
    with split_file.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip() or line.startswith("#"):
                continue
            image, breed, species, _ = line.split()
            yield image, int(species if task == "species" else breed) - 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-file", type=Path, required=True)
    parser.add_argument("--task", choices=["species", "breed"], default="species")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write_gt(pet_targets(args.split_file, args.task), args.output)


if __name__ == "__main__":
    main()
