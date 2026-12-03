import argparse
import csv
import json
from pathlib import Path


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
    parser = argparse.ArgumentParser(description="Convert ImageNet-1K validation labels to classification GT JSONL.")
    parser.add_argument("--labels-csv", required=True, type=Path)
    parser.add_argument("--synset-mapping", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    adapter = ImageNet1KAdapter({"labels_csv": args.labels_csv, "synset_mapping": args.synset_mapping})
    targets = adapter.load_targets()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as output:
        for sample_id, target in targets.items():
            output.write(json.dumps({"sample_id": sample_id, "target": target}) + "\n")


if __name__ == "__main__":
    main()
