import json
from contextlib import ExitStack
from pathlib import Path

from src.data.detection_inputs import DetectionInputs
from src.lineages.detection.forward_timing import ForwardTiming
from src.lineages.detection.progress import InferenceProgress
from src.registry import build_lineage
from src.runtime import create_backend


def run(config, model_record, output_path, max_images=None):
    runtime = config["runtime"]
    batch_size = runtime["batch_size"]
    threshold = runtime.get("score_threshold", 0.0)
    if batch_size < 1 or (max_images is not None and max_images < 1):
        raise ValueError("batch_size and max_images must be positive")
    if not 0 <= threshold <= 1:
        raise ValueError("score_threshold must be between 0 and 1")
    backend = create_backend(runtime)
    model_record = {**model_record, "request": config.get("request", {})}
    lineage = build_lineage(model_record, config["model_path"], backend)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    timing = ForwardTiming(backend)
    with ExitStack() as resources:
        inputs = DetectionInputs(config['input'], resources)
        selected = inputs.records[:max_images]
        if not selected:
            raise ValueError('No images in input')
        if hasattr(lineage, 'order_inputs'):
            selected = lineage.order_inputs(selected, inputs)
        resources.enter_context(backend.inference_context())
        resources.enter_context(timing.collect())
        output = resources.enter_context(output_path.open('w', encoding='utf-8'))
        progress = InferenceProgress(model_record["model_id"], len(selected))
        for start in range(0, len(selected), batch_size):
            batch = selected[start:start + batch_size]
            with ExitStack() as stack:
                images = [stack.enter_context(inputs.load(record)) for record in batch]
                predictions = lineage.predict_batch(images, threshold)
            for record, boxes in zip(batch, predictions, strict=True):
                row = {'file_name': record['file_name'], 'model_id': model_record['model_id'], 'detections': boxes}
                output.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
            progress.update(start + len(batch))
    timing.report(len(selected))
    if timing.calls and output_path.name == "predictions.jsonl":
        details = {
            "devices": [str(device) for device in getattr(backend, "devices", ())],
            "forward_seconds": timing.seconds,
            "timed_images": len(selected),
            "calls": timing.calls,
            "mean_forward_ms_per_image": 1000 * timing.seconds / len(selected),
        }
        output_path.with_name("forward_timing.json").write_text(
            json.dumps(details, indent=2) + "\n", encoding="utf-8"
        )
    return len(selected)
