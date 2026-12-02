from importlib import import_module
from pathlib import Path

from src.config import load_json


ADAPTERS = {
    "huggingface_image_classification": (
        "src.families.huggingface_image_classification",
        "HuggingFaceImageClassifier",
    ),
    "ultralytics_image_classification": (
        "src.families.ultralytics_image_classification",
        "UltralyticsImageClassifier",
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
    if record.get("lineage") != "single_image_classifier":
        raise ValueError(f"Model {model_id} is not registered in the supported classification lineage")
    record["model_id"] = model_id
    return record


def build_classifier(record, backend):
    try:
        module_name, class_name = ADAPTERS[record["adapter"]]
    except KeyError as error:
        raise KeyError(f"No classification adapter registered for: {record['adapter']}") from error
    adapter_type = getattr(import_module(module_name), class_name)
    return adapter_type.load(record, backend)
