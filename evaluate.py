import argparse
import json
from pathlib import Path

from src.config import load_json, project_path
from src.evaluation.registry import EVALUATORS


def main():
    parser = argparse.ArgumentParser(description="Evaluate normalized task predictions")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--predictions", type=Path, help="Override the prediction JSONL"
    )
    parser.add_argument(
        "--ground-truth", type=Path, help="Override the ground-truth JSONL"
    )
    parser.add_argument("--output", type=Path, help="Override the metrics JSON")
    parser.add_argument(
        "--allow-partial", action="store_true", help="Score only IDs in both manifests"
    )
    args = parser.parse_args()

    config = load_json(args.config)
    config["predictions"] = project_path(args.predictions or config["predictions"])
    config["ground_truth"] = project_path(args.ground_truth or config["ground_truth"])
    if args.allow_partial:
        config["allow_partial"] = True

    evaluate = EVALUATORS[config["task"]]
    output = project_path(args.output or config["output"])
    input_paths = {
        args.config.resolve(),
        config["predictions"].resolve(),
        config["ground_truth"].resolve(),
    }
    if output.resolve() in input_paths or (
        output.exists()
        and any(path.exists() and output.samefile(path) for path in input_paths)
    ):
        parser.error("Choose an output path distinct from the input files")
    rendered = json.dumps(evaluate(config), indent=2, ensure_ascii=False) + "\n"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()
