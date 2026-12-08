import argparse
from pathlib import Path
from src.config import load_json
from src.registry import load_model_record
from src.pipeline.mask_generation import run

def main():
    parser = argparse.ArgumentParser(description="Unified inference for registered mask-generation models")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--model-id")
    parser.add_argument("--model-path")
    parser.add_argument("--input-manifest", type=Path)
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    project = Path(__file__).resolve().parent
    config = load_json(args.config)
    if args.model_id and args.model_id != config["model_id"] and not args.model_path:
        parser.error("Switching --model-id requires --model-path")
    if args.model_id: config["model_id"] = args.model_id
    if args.model_path: config["model_path"] = args.model_path
    if args.input_manifest: config["input"]["manifest"] = str(args.input_manifest)
    manifest = Path(config["input"]["manifest"])
    config["input"]["manifest"] = str(manifest if manifest.is_absolute() else project / manifest)
    output = args.output or Path(config["output"]["predictions"])
    if not output.is_absolute(): output = project / output
    model_path = Path(config["model_path"])
    config["model_path"] = str(
        model_path if model_path.is_absolute() else (project / model_path).resolve()
    )
    count = run(config, load_model_record(config["model_id"], project), output, args.max_samples)
    print(f"Predictions written for {count} evaluation units to {output}")

if __name__ == "__main__": main()
