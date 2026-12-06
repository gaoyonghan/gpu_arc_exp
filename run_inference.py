import argparse
from pathlib import Path

from src.config import PROJECT_DIR, load_json, project_path
from src.pipeline import segmentation
from src.registry import load_model_record

PIPELINES = {"segmentation": segmentation.run}


def main():
    parser = argparse.ArgumentParser(description="Run inference for a registered model")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--model-id", help="Override the registered model")
    parser.add_argument("--model-path", type=Path, help="Override the local checkpoint")
    parser.add_argument("--image-dir", type=Path, help="Override the input directory")
    parser.add_argument("--recursive", action="store_true")
    parser.add_argument("--device", help="Override runtime.device")
    parser.add_argument("--max-images", type=int, help="Limit images for a smoke run")
    parser.add_argument(
        "--output", type=Path, help="Destination for the prediction JSONL"
    )
    args = parser.parse_args()

    config = load_json(args.config)
    if args.model_id and args.model_id != config["model_id"] and not args.model_path:
        parser.error("Switching --model-id also requires --model-path")
    config["model_id"] = args.model_id or config["model_id"]
    config["model_path"] = project_path(args.model_path or config["model_path"])
    config["input"]["image_dir"] = project_path(
        args.image_dir or config["input"]["image_dir"]
    )
    if args.recursive:
        config["input"]["recursive"] = True
    if args.device:
        config["runtime"]["device"] = args.device
    model_record = load_model_record(config["model_id"], PROJECT_DIR)
    output = project_path(args.output or config["output"]["predictions"])
    count = PIPELINES[model_record["task"]](
        config, model_record, output, args.max_images
    )
    print(f"Predictions written for {count} images: {output}")


if __name__ == "__main__":
    main()
