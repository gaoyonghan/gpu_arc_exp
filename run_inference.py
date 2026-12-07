import argparse
from pathlib import Path

from src.config import ROOT, read_json
from src.pipeline.depth_estimation import run
from src.registry import load_model_record

PIPELINES = {"depth_estimation": run}


def main():
    parser = argparse.ArgumentParser(
        description="Predict floating-point depth maps on A100"
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--max-images", type=int)
    parser.add_argument("--model-id")
    parser.add_argument("--model-path")
    parser.add_argument("--image-dir")
    parser.add_argument("--recursive", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    config = read_json(args.config)
    if args.model_id and args.model_id != config["model_id"] and not args.model_path:
        parser.error("Switching --model-id also requires --model-path")
    if args.model_id:
        config["model_id"] = args.model_id
    if args.model_path:
        config["model_path"] = args.model_path
    if args.image_dir:
        config["input"] = {
            "image_dir": args.image_dir,
            "recursive": args.recursive or config["input"].get("recursive", False),
        }
    elif args.recursive:
        config["input"]["recursive"] = True
    record = load_model_record(config["model_id"])
    count = PIPELINES[record["task"]](
        config,
        record,
        ROOT / (args.output or config["output"]["predictions"]),
        args.max_images,
    )
    print(f"Predictions written for {count} images")


if __name__ == "__main__":
    main()
