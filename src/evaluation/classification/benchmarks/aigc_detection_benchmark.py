"""Convert AIGCDetectionBenchmark real/fake folders to classification GT."""

import argparse
from pathlib import Path

from ..ground_truth import folder_targets, write_gt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--real-class-id", choices=(0, 1), type=int, required=True)
    args = parser.parse_args()
    classes = {"0_real": args.real_class_id, "1_fake": 1 - args.real_class_id}
    write_gt(folder_targets(args.image_dir, classes), args.output)


if __name__ == "__main__":
    main()
