from importlib import import_module
from pathlib import Path
from src.config import load_json

LINEAGES = {
    "prompted_image_segmentation": ("src.lineages.mask_generation.prompted_image_segmentation.pipeline", "PromptedImageSegmentationLineage"),
    "text_guided_segmentation": ("src.lineages.mask_generation.text_guided_segmentation.pipeline", "TextGuidedSegmentationLineage"),
    "video_object_segmentation": ("src.lineages.mask_generation.video_object_segmentation.pipeline", "VideoObjectSegmentationLineage"),
}

def load_model_record(model_id, project_dir):
    project_root = Path(project_dir).resolve()
    records = load_json(project_root / "registry/model_registry.json")
    if model_id not in records:
        raise KeyError(f"Model id is not registered: {model_id}")
    record = {**records[model_id], "model_id": model_id}
    recipe = load_json(project_root / "registry" / record.pop("recipe"))
    record.update(recipe)
    for key in ("model_path", "source_path", "dataset_path"):
        path = Path(record[key])
        record[key] = str(path if path.is_absolute() else (project_root / path).resolve())
    return record

def build_lineage(record, model_path, backend, runtime_config, output_dir):
    module, name = LINEAGES[record["lineage"]]
    return getattr(import_module(module), name).from_record(record, model_path, backend, runtime_config, output_dir)
