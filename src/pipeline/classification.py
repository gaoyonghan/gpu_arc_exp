import json
from itertools import islice
from pathlib import Path

from src.config import load_json
from src.data.image_folder import list_images, load_rgb_images, sample_id
from src.registry import build_lineage
from src.runtime import create_backend


def _batches(items, size):
    iterator = iter(items)
    while batch := list(islice(iterator, size)):
        yield batch


def read_samples(manifest, root, path_field, limit):
    """A sample can be a region of an image or a volume with a compound extension."""
    samples = []
    seen = set()
    with Path(manifest).open(encoding='utf-8') as stream:
        for row in islice((json.loads(line) for line in stream if line.strip()), limit):
            key, path = row['sample_id'], Path(row[path_field])
            if key in seen:
                raise ValueError(f'Duplicate sample ID: {key}')
            if path.is_absolute() or '..' in path.parts:
                raise ValueError(f'Expected a relative input path: {path}')
            samples.append((key, root / path, row.get('bbox')))
            seen.add(key)
    return samples


def run(config, model_record, output_path, max_images=None):
    runtime_config = config["runtime"]
    batch_size = int(runtime_config["batch_size"])
    if batch_size < 1:
        raise ValueError("runtime.batch_size must be positive")
    if max_images is not None and max_images < 1:
        raise ValueError("max_images must be positive")

    backend = create_backend(runtime_config)
    # Candidate texts are request inputs, never class labels read from evaluation GT.
    request = dict(model_record, input=config["input"], runtime=runtime_config)
    lineage = build_lineage(request, config["model_path"], backend)

    decode = dict(model_record["components"].get("decode", {}))
    use_paths = decode.pop('type', 'rgb') == 'paths'
    inputs = config['input']
    image_root = Path(inputs['image_dir'])
    if 'sample_manifest' in inputs:
        samples = read_samples(inputs['sample_manifest'], image_root, inputs.get('path_field', 'image'), max_images)
    else:
        files = list_images(image_root, inputs.get('recursive', False))
        samples = [(sample_id(path, image_root), path, None) for path in files[:max_images]]
    if not samples:
        raise ValueError(f"No supported images found in {image_root}")

    candidates = config['input'].get('candidate_indices')
    if isinstance(candidates, str):
        candidates = load_json(candidates)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as output, backend.inference_context():
        for path_batch in _batches(samples, batch_size):
            ids, filenames, regions = zip(*path_batch, strict=True)
            images = list(filenames) if use_paths else load_rgb_images(filenames, **decode)
            try:
                options = {} if candidates is None else {'candidate_indices': [candidates[key] for key in ids]}
                if any(box is not None for box in regions):
                    options['regions'] = regions
                predictions = lineage.predict_batch(images, **options)
                for key, ranked in zip(ids, predictions, strict=True):
                    record = {
                        "sample_id": key,
                        "model_id": config["model_id"],
                        "predictions": ranked,
                    }
                    output.write(json.dumps(record, ensure_ascii=False) + "\n")
            finally:
                if not use_paths:
                    for image in images:
                        image.close()
    return len(samples)
