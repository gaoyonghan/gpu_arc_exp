"""Convert FER+ majority votes matched to the original FER2013 image rows."""

import argparse
from pathlib import Path

from ..ground_truth import write_gt
from .fer2013 import fer_targets

VOTE_COLUMNS = (
    "neutral",
    "happiness",
    "surprise",
    "sadness",
    "anger",
    "disgust",
    "fear",
    "contempt",
    "unknown",
    "NF",
)


def majority(votes):
    counts = {name: int(votes[name]) for name in VOTE_COLUMNS if int(votes[name]) > 1}
    if counts:
        name = max(counts, key=counts.get)
        if name not in ("unknown", "NF") and 2 * counts[name] > sum(counts.values()):
            return name
    return None


CLASS_IDS = {name: index for index, name in enumerate(VOTE_COLUMNS[:8])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True, help="Original fer2013.csv")
    parser.add_argument("--votes", type=Path, required=True, help="FER+ fer2013new.csv")
    parser.add_argument("--split", default="PrivateTest")
    parser.add_argument("--export-images", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = fer_targets(
        args.csv, args.split, CLASS_IDS, args.votes, args.export_images, majority
    )
    write_gt(rows, args.output)


if __name__ == "__main__":
    main()
