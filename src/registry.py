from importlib import import_module
from pathlib import Path

from src.config import load_json


LINEAGES = {
    "direct_score_classification": (
        "src.lineages.classification.direct_score_classification.pipeline",
        "DirectScoreClassificationLineage",
    ),
}


def load_model_record(model_id, project_dir):
    records = load_json(Path(project_dir) / "registry" / "models.json")
    try:
        record = records[model_id]
    except KeyError as error:
        raise KeyError(f"Model id is not registered: {model_id}") from error
    record["model_id"] = model_id
    return record


def build_lineage(record, model_path, backend):
    try:
        module_name, class_name = LINEAGES[record["lineage"]]
    except KeyError as error:
        raise KeyError(f"No lineage registered for: {record['lineage']}") from error
    lineage_type = getattr(import_module(module_name), class_name)
    return lineage_type.from_record(record, model_path, backend)
