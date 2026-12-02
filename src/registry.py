from importlib import import_module
from pathlib import Path

from src.config import load_json


LINEAGES = {
    "single_image_classifier": (
        "src.lineages.single_image_classifier.pipeline",
        "SingleImageClassifierLineage",
    ),
}


def load_model_record(model_id, project_dir):
    records = load_json(Path(project_dir) / "registry" / "models.json")
    try:
        record = records[model_id]
    except KeyError as error:
        raise KeyError(f"Model id is not registered: {model_id}") from error
    if record["task"] != "classification":
        raise ValueError(f"Model {model_id} is registered for unsupported task: {record['task']}")
    lineage = record.get("lineage")
    if lineage not in LINEAGES:
        raise ValueError(f"Model {model_id} is registered in unsupported lineage: {lineage}")
    if "components" not in record:
        raise ValueError(f"Model {model_id} does not declare lineage components")
    record["model_id"] = model_id
    return record


def build_lineage(record, backend):
    try:
        module_name, class_name = LINEAGES[record["lineage"]]
    except KeyError as error:
        raise KeyError(f"No lineage registered for: {record['lineage']}") from error
    lineage_type = getattr(import_module(module_name), class_name)
    return lineage_type.from_record(record, backend)
