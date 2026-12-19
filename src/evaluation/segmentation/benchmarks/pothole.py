import argparse
from pathlib import Path

from .coco import write_ground_truth, write_manifest_ground_truth

__all__ = ["write_ground_truth", "write_manifest_ground_truth"]


def main():
    parser = argparse.ArgumentParser(
        description="Convert Pothole validation labels to masks"
    )
    parser.add_argument(
        "--archive", type=Path, default=Path("../../dataset/Pothole/data/valid.zip")
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    count = write_ground_truth(output=args.output, archive_path=args.archive)
    print(f"Ground truth written for {count} images: {args.output}")


if __name__ == "__main__":
    main()
