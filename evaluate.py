import argparse
from pathlib import Path

from src.config import ROOT, read_json, write_json
from src.evaluation.depth_estimation.evaluator import evaluate

EVALUATORS = {"depth_estimation": evaluate}


def main():
    parser = argparse.ArgumentParser(description="Score saved depth predictions")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--predictions")
    parser.add_argument("--output")
    args = parser.parse_args()
    config = read_json(args.config)
    if args.predictions:
        config["predictions"] = args.predictions
    if args.output:
        config["output"] = args.output
    write_json(ROOT / config["output"], EVALUATORS[config["task"]](config))


if __name__ == "__main__":
    main()
