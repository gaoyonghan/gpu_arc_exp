from importlib import import_module
from pathlib import Path

from src.config import load_json

LINEAGES = {
    "image_2d": ("src.lineages.segmentation.image_2d.pipeline", "Image2DLineage"),
    "volume_3d": ("src.lineages.segmentation.volume_3d.pipeline", "Volume3DLineage"),
    "video": ("src.lineages.segmentation.video.pipeline", "VideoLineage"),
}


def load_model_record(model_id, project_dir):
    records = load_json(Path(project_dir) / "registry" / "model_registry.json")
    try:
        record = records[model_id]
    except KeyError as error:
        raise KeyError(f"Model id is not registered: {model_id}") from error
    if "recipe" in record:
        record["components"] = load_json(
            Path(project_dir) / "registry" / record["recipe"]
        )
    record["model_id"] = model_id
    return record


def build_lineage(record, model_path, backend):
    try:
        module_name, class_name = LINEAGES[record["lineage"]]
    except KeyError as error:
        raise KeyError(f"No lineage registered for: {record['lineage']}") from error
    lineage_type = getattr(import_module(module_name), class_name)
    return lineage_type.from_record(record, model_path, backend)
