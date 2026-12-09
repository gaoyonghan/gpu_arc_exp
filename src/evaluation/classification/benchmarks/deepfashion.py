"""Convert the DeepFashion Category and Attribute Prediction Benchmark category annotations."""

import argparse
from pathlib import Path

from ..ground_truth import write_gt


def read_annotation(path):
    with path.open(encoding="utf-8") as stream:
        next(stream)  # record count
        next(stream)  # column names
        for line in stream:
            yield line.split()


def targets(root, split):
    partitions = dict(read_annotation(root / "Eval/list_eval_partition.txt"))
    for filename, category in read_annotation(root / "Anno/list_category_img.txt"):
        if partitions[filename] == split:
            yield (
                Path(filename).relative_to("img").with_suffix("").as_posix(),
                int(category) - 1,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write_gt(targets(args.root, args.split), args.output)


if __name__ == "__main__":
    main()
