import argparse
import csv
from pathlib import Path

from ..ground_truth import synset_targets, write_gt


class ImageNet1KAdapter:
    """Converts ImageNet validation CSV/synsets to canonical sample-id/class-id targets."""

    def __init__(self, annotations):
        self.labels_csv = Path(annotations["labels_csv"])
        self.synset_mapping = Path(annotations["synset_mapping"])

    def load_targets(self):
        synsets = [
            line.split(maxsplit=1)[0]
            for line in self.synset_mapping.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        class_ids = {synset: index for index, synset in enumerate(synsets)}
        targets = {}
        with self.labels_csv.open(newline="", encoding="utf-8") as labels:
            for row in csv.DictReader(labels):
                sample_id = row["ImageId"]
                synset = row["PredictionString"].split()[0]
                targets[sample_id] = class_ids[synset]
        return targets


def main():
    parser = argparse.ArgumentParser(
        description="Convert ImageNet-1K validation labels to classification GT JSONL."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--labels-csv", type=Path)
    source.add_argument("--image-dir", type=Path, help="Image tree organised by WNID")
    parser.add_argument("--synset-mapping", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    if args.image_dir:
        rows = synset_targets(args.image_dir, args.synset_mapping)
    else:
        adapter = ImageNet1KAdapter(
            {"labels_csv": args.labels_csv, "synset_mapping": args.synset_mapping}
        )
        rows = adapter.load_targets().items()
    write_gt(rows, args.output)


if __name__ == "__main__":
    main()
