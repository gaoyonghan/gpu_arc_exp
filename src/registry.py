from importlib import import_module
from pathlib import Path

from src.config import load_json

LINEAGES = {
    "semantic_segmentation": (
        "src.lineages.segmentation.semantic_segmentation.pipeline",
        "SemanticSegmentationLineage",
    ),
}


def load_model_record(model_id, project_dir):
    records = load_json(Path(project_dir) / "registry" / "models.json")
    return dict(records[model_id], model_id=model_id)


def build_lineage(record, model_path, backend):
    module_name, class_name = LINEAGES[record["lineage"]]
    lineage_type = getattr(import_module(module_name), class_name)
    return lineage_type.from_record(record, model_path, backend)
