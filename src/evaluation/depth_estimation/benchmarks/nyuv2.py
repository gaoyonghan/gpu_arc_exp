"""Prepare matching RGB and raw-depth manifests from the NYUv2 test split."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-images", type=int)
    args = parser.parse_args()
    if args.max_images is not None and args.max_images < 1:
        parser.error("--max-images must be positive")
    root = args.root.resolve()
    rows = [
        line.split()
        for line in (root / "filename_list_test.txt")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ][: args.max_images]
    images, targets = [], []
    for rgb, depth, _ in rows:
        if not (root / rgb).is_file() or not (root / depth).is_file():
            raise FileNotFoundError(f"Missing NYUv2 input or depth: {rgb}, {depth}")
        images.append(rgb)
        targets.append(json.dumps({"sample_id": rgb, "depth_path": str(root / depth)}))
    if not images:
        raise ValueError("No NYUv2 test samples found")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / "images.txt").write_text(
        "\n".join(images) + "\n", encoding="utf-8"
    )
    (args.output_dir / "ground_truth.jsonl").write_text(
        "\n".join(targets) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
