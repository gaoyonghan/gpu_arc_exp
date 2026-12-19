import json
import os
import time
from importlib import import_module
from itertools import islice
from pathlib import Path

from src.registry import build_lineage
from src.runtime import create_backend

requests_module = import_module("src.lineages.mask-generation.requests")
PROJECT = requests_module.PROJECT
read_requests = requests_module.read_requests


def run(config, record, output_path, max_images=None):
    """The framework limit counts prompt requests, including entire video requests."""
    maximum = max_images
    if "image_dir" in config["input"] or config["input"].get("recursive"):
        raise ValueError("Mask prompts require input.manifest. Image directory flags are unsupported.")
    manifest = PROJECT / config["input"]["manifest"]
    if not manifest.is_file():
        raise FileNotFoundError(f"Prepare the mask request manifest first: {manifest}")
    model_path = (PROJECT / config["model_path"]).resolve()
    runtime_config = dict(config["runtime"])
    if "work_dir" in runtime_config:
        runtime_config["work_dir"] = PROJECT / runtime_config["work_dir"]
    else:
        # Native runners keep model-specific links and intermediate predictions.
        model_key = record["model_id"].replace("/", "__")
        runtime_config["work_dir"] = Path(output_path).parent / "runtime" / model_key
    runtime_config.setdefault("batch_size", record["components"]["forward"].get("batch_size", 1))
    size = int(runtime_config["batch_size"])
    if size < 1 or maximum is not None and maximum < 1:
        raise ValueError("Batch size and explicit sample limit must be positive")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    backend = create_backend(runtime_config)
    if len(backend.devices) != 1:
        raise ValueError("Mask native predictors currently use one selected device per process")
    started = time.perf_counter()
    context = dict(record, runtime_config=runtime_config, output_dir=output_path.parent)
    lineage = build_lineage(context, model_path, backend)
    initialized = time.perf_counter()
    source = read_requests(manifest)
    if maximum is not None: source = islice(source, maximum)
    source = iter(source)
    count, requests, seen = 0, 0, set()
    try:
        with output_path.open("w", encoding="utf-8") as target, backend.inference_context():
            while batch := list(islice(source, size)):
                requests += len(batch)
                rows = lineage.predict_batch(batch)
                for row in rows:
                    key = str(row["sample_id"])
                    if key in seen: raise ValueError(f"Duplicate prediction ID: {key}")
                    seen.add(key)
                    row["model_id"] = config["model_id"]
                    target.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                    count += 1
                target.flush()
        if count == 0: raise ValueError("No mask predictions were produced")
        elapsed = time.perf_counter() - initialized
        details = lineage.execution_info()
        details.update(model_id=config["model_id"], input_requests=requests,
                       prediction_units=count, model_load_seconds=initialized-started,
                       inference_wall_seconds=elapsed, end_to_end_seconds=time.perf_counter()-started,
                       prediction_units_per_second=count/elapsed, process_id=os.getpid())
        metadata = manifest.with_name("preparation.json")
        if manifest.name == "requests.jsonl" and metadata.is_file():
            prepared = json.loads(metadata.read_text(encoding="utf-8"))
            details["benchmark"] = prepared["benchmark"]
        forward = details.get("forward_seconds", 0)
        details["average_forward_ms_per_unit"] = forward*1000/count if forward else None
        (output_path.parent / "execution.json").write_text(json.dumps(details, ensure_ascii=False, indent=2) + "\n")
        (output_path.parent / "inference_time.json").write_text(json.dumps({"model_id":config["model_id"],"forward_seconds":forward,
            "prediction_units":count,"average_forward_ms_per_unit":details["average_forward_ms_per_unit"],
            "inference_wall_seconds":elapsed,"prediction_units_per_second":count/elapsed},ensure_ascii=False,indent=2)+"\n")
        return count
    finally:
        lineage.close()
