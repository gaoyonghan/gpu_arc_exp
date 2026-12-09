"""Convert Synthbuster generator folders for generator identification or synthetic-image detection."""

import argparse
from pathlib import Path

from ..ground_truth import folder_targets, write_gt

GENERATORS = (
    "dalle2",
    "dalle3",
    "firefly",
    "glide",
    "midjourney-v5",
    "stable-diffusion-1-3",
    "stable-diffusion-1-4",
    "stable-diffusion-2",
    "stable-diffusion-xl",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--image-dir", type=Path, required=True, help="Extracted Synthbuster image tree"
    )
    parser.add_argument("--task", choices=("generator", "authenticity"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    labels = {
        name: index if args.task == "generator" else 1
        for index, name in enumerate(GENERATORS)
    }
    write_gt(folder_targets(args.image_dir, labels), args.output)


if __name__ == "__main__":
    main()
