"""Run a registered keypoint model and publish a completed prediction bundle."""

import argparse
from pathlib import Path

from src.config import load_json
from src.io import require
from src.pipeline import keypoint
from src.registry import configured_model, project_path


def output_directory(config, override, model_id, phase, task):
    prediction_file = keypoint.PREDICTION_FILES[task]
    if override:
        path = Path(override)
        if path.suffix in {".json", ".jsonl"}:
            require(path.name == prediction_file, f"Expected {prediction_file}")
            return project_path(path.parent)
        return project_path(path)
    output = config.get("output", {})
    if "predictions" in output:
        path = Path(
            output["predictions"].format(
                model_id=model_id.replace("/", "--"), phase=phase
            )
        )
        require(path.name == prediction_file, f"Expected {prediction_file}")
        return project_path(path.parent)
    default_name = model_id.replace("/", "--") + "-" + phase
    return project_path(output.get("run_dir") or Path("outputs") / default_name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--model-id", help="Select a model from the registry")
    parser.add_argument("--model-path", type=Path, help="Override the weights directory")
    parser.add_argument("--dataset", type=Path, help="Override the dataset directory")
    parser.add_argument("--output", type=Path, help="Override the run directory or prediction path")
    parser.add_argument("--device")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--phase", choices=("smoke", "full"))
    parser.add_argument("--limit", type=int, help="Positive image or pair limit for smoke")
    args = parser.parse_args()

    config_path = args.config.resolve()
    config = load_json(config_path)
    model_id, record, weights = configured_model(config, args.model_id, args.model_path)
    runtime = config["runtime"]
    runtime_config = {"backend": "torch", **runtime}
    if args.device:
        runtime_config.pop("devices", None)
        runtime_config["device"] = args.device
    phase = args.phase or runtime.get("phase", "full")
    limit = args.limit if args.limit is not None else (10 if phase == "smoke" else 0)
    require(
        (phase == "smoke" and limit > 0) or (phase == "full" and limit == 0),
        "Use a positive limit for smoke or zero for full",
    )
    batch_size = (
        args.batch_size if args.batch_size is not None
        else runtime.get("batch_size", record["components"]["forward"]["batch_size"])
    )
    require(type(batch_size) is int and batch_size > 0, "Batch size must be a positive integer")
    task = record["task"]
    require(task != "matching" or batch_size == 1, "Matching requires batch size 1")
    dataset = project_path(args.dataset or config["input"]["dataset"])
    output = output_directory(config, args.output, model_id, phase, task)
    config["model_path"] = weights
    config["input"]["dataset"] = dataset
    runtime_config["batch_size"] = batch_size
    config["runtime"] = runtime_config
    prediction_path = keypoint.run(config, record, output, limit or None)
    print(f"Predictions saved to {prediction_path}")


if __name__ == "__main__":
    main()
