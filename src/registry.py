from importlib import import_module
from pathlib import Path

from src.config import load_json


LINEAGES = {
    "direct_score_classification": (
        "src.lineages.classification.direct_score_classification.pipeline",
        "DirectScoreClassificationLineage",
    ),
    "shared_encoder_multi_head": ("src.lineages.classification.shared_encoder_multi_head.pipeline", "SharedEncoderMultiHeadLineage"),
    "dual_branch_feature_fusion": ("src.lineages.classification.dual_branch_feature_fusion.pipeline", "DualBranchFeatureFusionLineage"),
    "multiscale_detection": (
        "src.lineages.detection.multiscale_detection.pipeline",
        "MultiscaleDetection",
    ),
    "query_box_detection": (
        "src.lineages.detection.query_box_detection.pipeline",
        "QueryBoxDetectionLineage",
    ),
    "prompt_conditioned_detection": (
        "src.lineages.detection.prompt_conditioned_detection.pipeline",
        "PromptConditionedDetection",
    ),
    "shared_image_template_boxes": (
        "src.lineages.detection.shared_image_template_boxes.pipeline",
        "SharedImageTemplateBoxes",
    ),
    "geometry_detection": (
        "src.lineages.detection.geometry_detection.pipeline",
        "WildDet3DBoxes",
    ),
}


def load_model_record(model_id, project_dir):
    project_dir = Path(project_dir)
    records = load_json(project_dir / "registry" / "model_registry.json")
    try:
        record = dict(records[model_id])
    except KeyError as error:
        raise KeyError(f"Model id is not registered: {model_id}") from error
    task = record.get("task")
    if task not in {"classification", "detection"}:
        raise ValueError(f"Unsupported model task for {model_id}: {task!r}")
    if "recipe" in record:
        recipe = load_json(project_dir / "registry" / record["recipe"])
        if task == "classification":
            record["components"] = recipe
        else:
            record.update(recipe)
    record["model_id"] = model_id
    return record


def build_lineage(record, model_path, backend):
    try:
        module_name, class_name = LINEAGES[record["lineage"]]
    except KeyError as error:
        raise KeyError(f"No lineage registered for: {record['lineage']}") from error
    lineage_type = getattr(import_module(module_name), class_name)
    return lineage_type.from_record(record, model_path, backend)
