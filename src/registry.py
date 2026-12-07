"""Resolve model declarations and load the selected implementation on demand."""

from importlib import import_module
from pathlib import Path

from src.config import load_json
from src.io import require

PROJECT = Path(__file__).resolve().parents[1]
PIPELINES = {
    "vitpose": "src.lineages.pose",
    "disk_lightglue": "src.lineages.matching",
}


def model_record(model_id):
    """Return the registry record for a supported model."""
    registry = PROJECT / "registry"
    records = load_json(registry / "model_registry.json")
    if model_id not in records:
        raise ValueError(f"Unregistered model: {model_id}")
    record = records[model_id]
    recipe = (registry / record["recipe"]).resolve()
    require(recipe.is_relative_to(registry), "Model recipe must be inside registry/")
    components = load_json(recipe)
    require(components["network"]["type"] == record["lineage"],
            "Model network type differs from the registered lineage")
    return {**record, "components": components}


def pipeline(record):
    """Import the model lineage without loading other accelerator modules."""
    return import_module(PIPELINES[record["lineage"]])


def project_path(value):
    """Resolve a path relative to the repository root."""
    return (PROJECT / value).resolve()


def configured_model(config, model_id=None, model_path=None):
    """Resolve the selected model and enforce the task's input contract."""
    model_id = model_id or config.get("model_id")
    require(model_id, "Select a registered model using --model-id")
    record = model_record(model_id)
    expected_task = config.get("task", record["task"])
    require(
        record["task"] == expected_task,
        f"Model {model_id} belongs to {record['task']}, expected {expected_task}"
    )
    legacy_path = config.get("model_path") if config.get(
        "model_id") == model_id else None
    checkpoint = record["components"]["checkpoint"]
    require(
        checkpoint["type"] == "safetensors"
        and checkpoint["file"] == "model.safetensors",
        "Expected the checkpoint directory to contain model.safetensors",
    )
    weights = project_path(model_path or legacy_path or checkpoint["path"])
    for filename in (checkpoint["file"], *checkpoint["required_files"]):
        require((weights / filename).is_file(),
                f"Missing model file: {weights / filename}")
    return model_id, record, weights
