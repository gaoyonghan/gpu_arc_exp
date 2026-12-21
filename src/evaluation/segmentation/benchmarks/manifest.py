"""Generate labels for a prepared segmentation dataset split."""

import argparse
from pathlib import Path

from src.config import load_json
from src.evaluation.segmentation import benchmarks
from src.lineages.segmentation.components.preprocessors import project_path

from .. import ground_truth
from .protocol import Labels


def write_manifest_ground_truth(dataset, output, max_images=None):
    labels = Labels(dataset)
    size = len(dataset) if max_images is None else min(max_images, len(dataset))
    rows = ((dataset.identifiers[index], labels(index)) for index in range(size))
    return ground_truth.write_gt(rows, output)


def main(benchmark):
    parser = argparse.ArgumentParser(description=f"Generate {benchmark} masks")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--max-images", type=int)
    args = parser.parse_args()
    config = load_json(args.config)
    if config["benchmark"] != benchmark:
        parser.error(f"The evaluation config must use benchmark {benchmark!r}")

    path = args.output or project_path(config["ground_truth"])
    if args.max_images is not None:
        config["ground_truth_source"]["max_images"] = args.max_images
    count = benchmarks.prepare_ground_truth(config, path)
    print(f"Ground truth written for {count} samples: {path}")
