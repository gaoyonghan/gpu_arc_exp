import json
import os
import time
from itertools import islice
from pathlib import Path
from src.data.requests import read_requests
from src.registry import build_lineage
from src.runtime import create_backend

def run(config, record, output_path, maximum=None):
    runtime_config = config["runtime"]
    size = int(runtime_config.get("batch_size", 1))
    if size < 1 or maximum is not None and maximum < 1:
        raise ValueError("Batch size and explicit sample limit must be positive")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    backend = create_backend(runtime_config)
    if len(backend.devices) != 1:
        raise ValueError("Mask native predictors currently use one selected device per process")
    started = time.perf_counter()
    lineage = build_lineage(record, config["model_path"], backend, runtime_config, output_path.parent)
    initialized = time.perf_counter()
    source = read_requests(config["input"]["manifest"])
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
        details.update(model_id=config["model_id"], benchmark=record["benchmark"], input_requests=requests,
                       prediction_units=count, model_load_seconds=initialized-started,
                       inference_wall_seconds=elapsed, end_to_end_seconds=time.perf_counter()-started,
                       prediction_units_per_second=count/elapsed, process_id=os.getpid())
        forward = details.get("forward_seconds", 0)
        details["average_forward_ms_per_unit"] = forward*1000/count if forward else None
        (output_path.parent / "execution.json").write_text(json.dumps(details, ensure_ascii=False, indent=2) + "\n")
        (output_path.parent / "inference_time.json").write_text(json.dumps({"model_id":config["model_id"],"forward_seconds":forward,
            "prediction_units":count,"average_forward_ms_per_unit":details["average_forward_ms_per_unit"],
            "inference_wall_seconds":elapsed,"prediction_units_per_second":count/elapsed},ensure_ascii=False,indent=2)+"\n")
        return count
    finally:
        lineage.close()
