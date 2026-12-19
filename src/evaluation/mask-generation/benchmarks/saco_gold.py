"""Group SACo-Gold queries by subset across all three annotators."""
import json
from collections import defaultdict

from ..ground_truth import GOLD_SUBSETS, gold_image_path, rle_on_image_grid
from .common import encode_mask


def samples(data, output, spec, frames):
    for subset, prefix in GOLD_SUBSETS.items():
        for annotator in ("a", "b", "c"):
            path = data / "gt-annotations" / f"gold_{prefix}_merged_{annotator}_release_test.json"
            gt = json.loads(path.read_text())
            annotations = defaultdict(list)
            for ann in gt["annotations"]:
                if not ann.get("iscrowd", False):
                    annotations[ann["image_id"]].append(ann["segmentation"])
            for info in gt["images"]:
                key = f"{subset}/{annotator}/{info['id']}"
                request = {
                    "sample_id": key, "kind": "image-text",
                    "image": str(gold_image_path(data, info["file_name"])),
                    "text": info["text_input"], "group": subset,
                }
                target = [
                    encode_mask(rle_on_image_grid(mask, info["height"], info["width"]))
                    for mask in annotations[info["id"]]
                ]
                yield request, {"sample_id": key, "group": subset, "target": target}


if __name__ == "__main__":
    from .mask_benchmarks import main
    main("SACo-Gold")
