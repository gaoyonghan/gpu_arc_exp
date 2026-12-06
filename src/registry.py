from importlib import import_module
from pathlib import Path

from src.config import load_json


LINEAGES = {
    "shared_image_template_boxes": ("src.lineages.detection.shared_image_template_boxes.pipeline", "SharedImageTemplateBoxes"),
    "wilddet3d_2d": ("src.lineages.detection.wilddet3d_2d.pipeline", "WildDet3DBoxes"),

    "native_box_detection": (
        "src.lineages.detection.native_box_detection.pipeline",
        "NativeBoxDetectionLineage",
    ),
    "query_box_detection": (
        "src.lineages.detection.query_box_detection.pipeline",
        "QueryBoxDetectionLineage",
    ),
}


def load_model_record(model_id, project_dir):
    records = load_json(Path(project_dir) / "registry" / "models.json")
    try:
        record = records[model_id]
    except KeyError as error:
        raise KeyError(f"Model id is not registered: {model_id}") from error
    if "model_config" in record:
        recipe = load_json(Path(project_dir) / "registry" / record["model_config"])
        record = {**recipe, **record}
    record["model_id"] = model_id
    return record


def build_lineage(record, model_path, backend):
    try:
        module_name, class_name = LINEAGES[record["lineage"]]
    except KeyError as error:
        raise KeyError(f"No lineage registered for: {record['lineage']}") from error
    lineage_type = getattr(import_module(module_name), class_name)
    return lineage_type.from_record(record, model_path, backend)
