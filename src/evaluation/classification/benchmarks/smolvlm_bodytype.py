"""Convert the body type labels in the dataset's metadata.csv."""

import argparse
import csv
from pathlib import Path

from ..ground_truth import write_gt

CLASS_IDS = {"muscular": 0, "oversize": 1, "slim": 2}


def targets(metadata):
    with metadata.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            yield (
                Path(row["file_name"]).with_suffix("").as_posix(),
                CLASS_IDS[row["label"]],
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write_gt(targets(args.metadata), args.output)


if __name__ == "__main__":
    main()
