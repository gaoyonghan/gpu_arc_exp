"""Convert one mask benchmark into reusable requests and ground truth."""
import argparse
import json
import os
from importlib import import_module
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

from src.config import load_json

requests_module = import_module("src.lineages.mask-generation.requests")
PROJECT = requests_module.PROJECT
CATALOG = load_json(Path(__file__).with_name("catalog.json"))


def prepare(benchmark, output, maximum=0, frames=0, *, dataset_path):
    """Convert an explicit dataset directory without reading model or run configs."""
    if maximum < 0 or frames < 0:
        raise ValueError("Limits must be nonnegative")
    if benchmark not in CATALOG:
        raise ValueError(f"Unknown mask benchmark: {benchmark}")
    spec = CATALOG[benchmark]
    data = PROJECT / dataset_path
    output = PROJECT / output
    if not data.is_dir():
        raise FileNotFoundError(f"Missing {benchmark} dataset: {data}")
    gt_name = "ground_truth.jsonl"
    output.mkdir(parents=True, exist_ok=True)
    metadata = output / "preparation.json"
    if metadata.exists() and load_json(metadata)["benchmark"] != benchmark:
        raise ValueError(f"Output directory already belongs to a different benchmark: {output}")
    adapter = import_module("." + spec["adapter"], __package__)
    source = adapter.samples(data, output, spec, frames)
    requests = units = 0
    with TemporaryDirectory(dir=output) as work:
        staging = Path(work)
        with (staging / "requests.jsonl").open("w", encoding="utf-8") as inputs, (
            staging / gt_name
        ).open("w", encoding="utf-8") as targets:
            for request, target in islice(source, maximum or None):
                for field in requests_module.PATH_FIELDS:
                    if field in request:
                        request[field] = Path(os.path.relpath(request[field], PROJECT)).as_posix()
                inputs.write(json.dumps(request, ensure_ascii=False) + "\n")
                requests += 1
                for row in target if isinstance(target, list) else [target]:
                    targets.write(json.dumps(row, ensure_ascii=False) + "\n")
                    units += 1
        if not requests or not units:
            raise ValueError(f"Prepared {benchmark} benchmark is empty")
        meta = {
            "benchmark": benchmark, "requests": requests, "evaluation_records": units,
            "max_samples": maximum, "max_frames": frames,
            "scope": "limited" if maximum or frames else "full",
        }
        if meta["scope"] == "full" and "count" in spec:
            field = spec.get("count_field", "requests")
            if meta[field] != spec["count"]:
                raise ValueError(f"Prepared {benchmark} has {meta[field]}/{spec['count']} expected {field}")
        (staging / metadata.name).write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        for filename in ("requests.jsonl", gt_name, metadata.name):
            (staging / filename).replace(output / filename)
    return meta


def main(benchmark=None):
    parser = argparse.ArgumentParser(description=__doc__)
    if benchmark is None:
        parser.add_argument("--benchmark", required=True, choices=sorted(CATALOG))
    else:
        parser.set_defaults(benchmark=benchmark)
    parser.add_argument("--dataset-path", type=Path, required=True,
                        help="Raw directory of the selected dataset")
    parser.add_argument("--output", type=Path, required=True,
                        help="Directory for requests.jsonl and ground_truth.jsonl")
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--max-frames", type=int, default=0)
    args = parser.parse_args()
    try:
        result = prepare(
            args.benchmark, args.output, args.max_samples, args.max_frames,
            dataset_path=args.dataset_path,
        )
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
