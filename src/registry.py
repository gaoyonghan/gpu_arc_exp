from importlib import import_module
from pathlib import Path

from src.config import load_json


LINEAGES = {
    "multiscale_detection": "MultiscaleDetection",
    "query_box_detection": "QueryBoxDetectionLineage",
    "prompt_conditioned_detection": "PromptConditionedDetection",
    "shared_image_template_boxes": "SharedImageTemplateBoxes",
    "geometry_detection": "WildDet3DBoxes",
}


def load_model_record(model_id, project_dir):
    records = load_json(Path(project_dir) / "registry" / "models.json")
    try:
        record = records[model_id]
    except KeyError as error:
        raise KeyError(f"Model id is not registered: {model_id}") from error
    recipe = load_json(Path(project_dir) / "registry" / record["model_config"])
    return {**recipe, "model_id": model_id, "task": record["task"]}


def build_lineage(record, model_path, backend):
    name = record["lineage"]
    if name not in LINEAGES:
        raise ValueError(f"Unsupported detection lineage: {name}")
    pipeline = import_module(f"src.lineages.detection.{name}.pipeline")
    return getattr(pipeline, LINEAGES[name]).from_record(record, model_path, backend)
