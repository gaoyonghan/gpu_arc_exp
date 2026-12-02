import argparse
import json
from pathlib import Path

from src.config import load_json
from src.pipeline.classification import run


def main():
    parser = argparse.ArgumentParser(description="Run task-level image classification inference")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--max-images", type=int, help="Limit inputs for an inference smoke run")
    parser.add_argument("--output", type=Path, help="Override the prediction output path")
    args = parser.parse_args()

    config_path = args.config.resolve()
    config = load_json(config_path)
    project_dir = config_path.parent.parent
    output = args.output or Path(config["output"]["predictions"])
    if not output.is_absolute():
        output = project_dir / output
    count = run(config, project_dir, output, args.max_images)
    print(f"Predictions written for {count} images: {output}")


if __name__ == "__main__":
    main()
