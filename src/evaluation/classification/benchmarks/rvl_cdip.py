"""Convert an RVL-CDIP labels split file, relative to the images directory."""

import argparse
from pathlib import Path

from ..ground_truth import write_gt


def targets(split_file):
    for line in split_file.read_text().splitlines():
        filename, label = line.rsplit(maxsplit=1)
        yield Path(filename).with_suffix("").as_posix(), int(label)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write_gt(targets(args.split_file), args.output)


if __name__ == "__main__":
    main()
