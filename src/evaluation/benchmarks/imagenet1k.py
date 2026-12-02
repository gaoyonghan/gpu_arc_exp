import csv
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
