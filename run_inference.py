import argparse
from pathlib import Path

from src.config import load_json
from src.pipeline import classification
from src.registry import load_model_record


def run_depth_estimation(*args, **kwargs):
    from src.pipeline.depth_estimation import run

    return run(*args, **kwargs)


PIPELINES = {
    "classification": classification.run,
    "depth_estimation": run_depth_estimation,
}


def main():
    parser = argparse.ArgumentParser(description="Run inference for a registered model")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--model-id", help="Override the model_id from the user config")
    parser.add_argument(
        "--model-path", help="Override the local weights path from the user config"
    )
    parser.add_argument(
        "--image-dir", type=Path, help="Override input.image_dir from the user config"
    )
    parser.add_argument(
        "--recursive", action="store_true", help="Recursively enumerate images"
    )
    parser.add_argument(
        "--max-images", type=int, help="Limit inputs for an inference smoke run"
    )
    parser.add_argument(
        "--output", type=Path, help="Override the prediction output path"
    )
    args = parser.parse_args()

    config_path = args.config.resolve()
    config = load_json(config_path)
    if args.model_id and args.model_id != config["model_id"] and not args.model_path:
        parser.error(
            "Switching --model-id also requires --model-path for the new model"
        )
    if args.model_path:
        config["model_path"] = args.model_path
    if args.model_id:
        config["model_id"] = args.model_id
    if args.image_dir:
        config["input"].pop("image_list", None)
        config["input"]["image_dir"] = str(args.image_dir)
    if args.recursive:
        config["input"]["recursive"] = True
    project_dir = Path(__file__).resolve().parent
    model_record = load_model_record(config["model_id"], project_dir)
    run = PIPELINES[model_record["task"]]
    output = args.output or Path(config["output"]["predictions"])
    if not output.is_absolute():
        output = project_dir / output
    count = run(config, model_record, output, args.max_images)
    print(f"Predictions written for {count} images: {output}")


if __name__ == "__main__":
    main()
